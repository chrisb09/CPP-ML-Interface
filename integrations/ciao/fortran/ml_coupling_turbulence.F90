#ifdef SCOREP
#include "scorep/SCOREP_User.inc"
#endif

module ml_coupling_turbulence

    use ml_coupling
    use ml_coupling_strategy
    use ml_coupling_strategy_cmi
    use mpi

    !use h5fortran

    implicit none

    type, extends(ml_coupling_t) :: ml_coupling_turbulence_t

        integer :: irank
        integer :: upsampling

        ! variables for post processing
        real(kind=8), dimension(:,:,:), allocatable :: field_cpy
        real(kind=8), dimension(:), allocatable :: filter_kernel
        integer :: filter_size

        ! tau_ij computation
        real(kind=8), dimension(:,:,:), allocatable :: uij_sr
        real(kind=8), dimension(:,:,:), allocatable :: uij_filt
        real(kind=8), dimension(:,:,:), allocatable :: ui_filt
        real(kind=8), dimension(:,:,:), allocatable :: uj_filt
        real(kind=8), dimension(:,:,:), allocatable :: tmp_filt
        real(kind=8), dimension(:,:,:), allocatable :: residual_kinetic_energy

        real(kind=8), dimension(:,:,:), allocatable :: u_ds, v_ds, w_ds
        real(kind=8), dimension(:,:,:), allocatable :: prod_ds

        ! ---- experimental: halo + chunk repack (opt-in via env) ----
        ! CMI_TURB_HALO>0    exchange/repack halo of that many LR cells
        !                    (neighbor data via MPI Cartesian exchange; the
        !                    interior model then sees true neighbor data)
        ! CMI_TURB_CHUNKS=k  split the per-rank brick into k^3 chunks
        !                    (batch dim becomes k^3)
        ! Both are read once in init; 0/1 = bare-brick behavior (today).
        integer :: halo_lr = 0
        integer :: chunks_per_dim = 1
        integer :: kept_lr = 0
        integer :: pg_npx=1, pg_npy=1, pg_npz=1
        integer :: pg_iproc=1, pg_jproc=1, pg_kproc=1, pg_rank=0

        contains

            procedure :: init
            procedure :: parallel_init
            procedure :: preprocess_input
            procedure :: inference
            procedure :: postprocess_output
            procedure :: parallel_finalize
            procedure :: finalize

            ! utility functions
            procedure :: uniform_filtering
            procedure :: downsampling
            procedure :: compute_tau_ij
            procedure :: compute_tau
            procedure :: halo_exchange_and_repack
            procedure :: halo_neighbour
            procedure :: reassemble_chunks

    end type ml_coupling_turbulence_t

    contains

        subroutine init(self, input_fields, output_fields, model_path, batch_size, input_shape, output_shape, &
            ghost_cells, input_min, input_max, norm_min, norm_max, output_min, &
            output_max, coupling_strategy_id, app_comm)
            !import
            class(ml_coupling_turbulence_t), intent(inout) :: self

            !type(field_ptr), dimension(:), intent(in), target  :: input_fields
            !type(field_ptr), dimension(:), intent(in), target :: output_fields
            real(kind=8), dimension(:,:,:,:), intent(in), target :: input_fields
            real(kind=8), dimension(:,:,:,:), intent(in), target :: output_fields

            character(len=256),             intent(in)  :: model_path
            integer,                        intent(in)  :: batch_size
            integer, dimension(:),          intent(in)  :: input_shape
            integer, dimension(:),          intent(in)  :: output_shape
            integer, dimension(:),          intent(in)  :: ghost_cells

            real(kind=8),                   intent(in)  :: input_min, input_max
            real(kind=8),                   intent(in)  :: norm_min, norm_max
            real(kind=8),                   intent(in)  :: output_min, output_max

            integer,                        intent(in)  :: coupling_strategy_id
            integer,                        intent(in)  :: app_comm

            ! local variables
            integer                                     :: error
            integer :: nx, ny, nz
            integer, dimension(5) :: eff_shape


            self%input_fields => input_fields   
            self%output_fields => output_fields 
            self%model_path = model_path
            self%batch_size = batch_size
            self%input_min = input_min
            self%input_max = input_max
            self%norm_min = norm_min
            self%norm_max = norm_max
            self%output_min = output_min
            self%output_max = output_max

            self%coupling_strategy_id = coupling_strategy_id
            self%app_comm = app_comm

            ! ---- experimental halo+chunk mode (opt-in) ----
            block
                character(len=32) :: env
                integer :: ios
                self%halo_lr = 0
                self%chunks_per_dim = 1
                call get_environment_variable("CMI_TURB_HALO", env, status=ios)
                if (ios == 0) read(env, *, iostat=ios) self%halo_lr
                call get_environment_variable("CMI_TURB_CHUNKS", env, status=ios)
                if (ios == 0) read(env, *, iostat=ios) self%chunks_per_dim
                if (self%halo_lr < 0 .or. self%chunks_per_dim < 1) then
                    write(*,*) "ERROR: CMI_TURB_HALO/CMI_TURB_CHUNKS out of range"
                    self%halo_lr = 0; self%chunks_per_dim = 1
                endif
                ! neighbour ranks + sd Cartesian comm exported by arts_hooks:
                ! xm xp ym yp zm zp comm
                self%pg_npx=MPI_PROC_NULL; self%pg_npy=MPI_PROC_NULL; self%pg_npz=MPI_PROC_NULL
                self%pg_iproc=MPI_PROC_NULL; self%pg_jproc=MPI_PROC_NULL; self%pg_kproc=MPI_PROC_NULL
                self%pg_rank=MPI_COMM_NULL
                call get_environment_variable("CMI_TURB_PGRID", env, status=ios)
                if (ios == 0) read(env, *, iostat=ios) self%pg_npx, self%pg_npy, self%pg_npz, &
                    self%pg_iproc, self%pg_jproc, self%pg_kproc, self%pg_rank
            end block

            call MPI_Comm_rank(self%app_comm, self%irank, error)

            ! Resolve the halo/chunk geometry up front:
            !   kept_lr: chunk size (per dim) after splitting the brick
            !   eff_shape: per-sample input shape handed to the strategy
            ! In halo mode the model must be an "interior" variant baked for
            ! exactly this geometry (it crops the halo output ring itself).
            if (self%halo_lr > 0) then
                if (mod(input_shape(2), self%chunks_per_dim) /= 0) then
                    write(*,*) "ERROR: brick dim ", input_shape(2), &
                        " not divisible by CMI_TURB_CHUNKS=", self%chunks_per_dim
                    stop 1
                endif
                self%kept_lr = input_shape(2) / self%chunks_per_dim
                eff_shape = input_shape
                eff_shape(1) = self%chunks_per_dim**3
                eff_shape(2) = self%kept_lr + 2*self%halo_lr
                eff_shape(3) = self%kept_lr + 2*self%halo_lr
                eff_shape(4) = self%kept_lr + 2*self%halo_lr
            else
                self%kept_lr = input_shape(2)
                eff_shape = input_shape
            endif
            self%upsampling = 4

            ! allocate space for preprocessed input (before inference)
            allocate(self%input_fields_pre( eff_shape(1), eff_shape(2), &
            eff_shape(3), eff_shape(4), eff_shape(5) ), stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: Could not allocate input_fields_pre!"
            endif

            ! allocate space for output (after inference) to be post-processed.
            ! In halo/chunk mode the strategy returns chunked output
            ! [k^3, kept*4, kept*4, kept*4, 3]; the postprocess repacks it
            ! back into the brick layout [1, nx*4, ny*4, nz*4, 3].
            if (self%halo_lr > 0) then
                allocate(self%output_fields_post( self%chunks_per_dim**3, self%kept_lr*self%upsampling, &
                self%kept_lr*self%upsampling, self%kept_lr*self%upsampling, output_shape(5) ), stat=error)
            else
                allocate(self%output_fields_post( output_shape(1), output_shape(2), &
                output_shape(3), output_shape(4), output_shape(5) ), stat=error)
            end if
            if (error /= 0) then
                write(*,*) "ERROR: Could not allocate output_fields_post!"
            endif

            ! allocate space for ghost_cells array
            allocate(self%ghost_cells(3), stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: Could not allocate ghost_cells!"
            endif
            self%ghost_cells(1) = ghost_cells(1)
            self%ghost_cells(2) = ghost_cells(2)
            self%ghost_cells(3) = ghost_cells(3)

            ! choose concrete coupling strategy: CMI for every backend
            ! (id 1/3 = AIx, 2/5 = PhyDLL, 4 = SmartSim)
            allocate(ml_coupling_strategy_cmi_t :: self%coupling_strategy)

            if (self%halo_lr > 0 .and. self%irank == 0) then
                write(*,'(A,I0,A,I0,A,I0,A,I0,A)') " ml-halo: h=", self%halo_lr, &
                    " k=", self%chunks_per_dim, " -> input [", eff_shape(1), ",", &
                    eff_shape(2), "...]^3, batch dim = chunk count"
            endif

            call self%coupling_strategy%ml_coupling_strategy_init(self%model_path, eff_shape, output_shape, self%batch_size, self%app_comm)

            ! TODO: find a way to generalize this nicely
            !self%upsampling = 2
            

            ! setup for postprocessing of tau_ij
            nx = input_shape(2)
            ny = input_shape(3)
            nz = input_shape(4)
            
            self%filter_size = self%upsampling + 1 ! taken from mllib.py

            allocate(self%field_cpy(nx*self%upsampling, ny*self%upsampling, nz*self%upsampling), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for field copy!"
            endif

            allocate(self%filter_kernel(self%filter_size), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for filter kernel!"
            endif

            allocate(self%uij_sr(nx*self%upsampling, ny*self%upsampling, nz*self%upsampling), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for uij_sr!"
            endif
            
            allocate(self%uij_filt(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for uij_filt!"
            endif

            allocate(self%ui_filt(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for ui_filt!"
            endif

            allocate(self%uj_filt(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for uj_filt!"
            endif

            allocate(self%tmp_filt(nx*self%upsampling, ny*self%upsampling, nz*self%upsampling), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for tmp_filt!"
            endif

            allocate(self%residual_kinetic_energy(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for residual kinetic energy!"
            endif

            allocate(self%u_ds(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for U downsampled!"
            endif

            allocate(self%v_ds(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for V downsampled!"
            endif

            allocate(self%w_ds(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for W downsampled!"
            endif

            allocate(self%prod_ds(nx, ny, nz), source=-13.37_8, stat=error)
            if (error /= 0) then
                write(*,*) "ERROR: could not allocate memory for tmp product downsampled!"
            endif

        end subroutine

        subroutine parallel_init(self, comm)
            !import 
            class(ml_coupling_turbulence_t), intent(inout) :: self

            integer :: comm  ! MPI communicator of the host simulation code
        end subroutine

        subroutine preprocess_input(self, input_fields, &
            input_fields_pre)
            !import
            class(ml_coupling_turbulence_t), intent(inout) :: self

            !type(field_ptr), dimension(:), intent(in)  :: input_fields
            real(kind=8), dimension(:,:,:,:), intent(in)  :: input_fields
            real(kind=8), dimension(:,:,:,:,:), intent(out), target :: input_fields_pre

            integer :: i, j, k, c
            real(8), pointer :: val_ptr
            real(8) :: clip_max
            real(8), dimension(:,:,:), pointer :: field

            integer :: gx, gy, gz


            gx = self%ghost_cells(1)
            gy = self%ghost_cells(2)
            gz = self%ghost_cells(3)

            if (self%halo_lr > 0) then
                ! ---- experimental halo+chunk mode ----
                ! 1) build the halo-padded local brick [nx+2h, ny+2h, nz+2h]
                !    from the raw field (incl. its solver ghost cells), then
                !    exchange the h-cell halo with the Cartesian neighbours
                !    on app_comm (periodic/non-periodic via MPI_PROC_NULL).
                ! 2) repack into chunks_per_dim^3 chunks of
                !    [kept+2h, kept+2h, kept+2h] as the batch dimension.
                call self%halo_exchange_and_repack(input_fields, input_fields_pre)
            else
                do c = 1, size(input_fields, 4)
                    input_fields_pre(1,:,:,:,c) = &
                            input_fields(  &
                                1 + gx : size(input_fields_pre, 2) + gx, &
                                1 + gy : size(input_fields_pre, 3) + gy, &
                                1 + gz : size(input_fields_pre, 4) + gz, &
                                c                                        &
                            )
                end do
            end if

            write(*,'(A,G0)') "input_fields_pre(1,7,7,7,1) = ", input_fields_pre(1,7,7,7,1) 

            ! debug
            !call h5write("tau_debug.h5", "/flow/u", input_fields_pre(1,:,:,:,1))

            ! MLLIB (id = 0) will normalize in Python!
            if (self%coupling_strategy_id /= 0) then
                call self%normalize_fields(input_fields_pre)
            endif

            write(*,'(A,G0)') "input_fields_norm(1,7,7,7,1) = ", input_fields_pre(1,7,7,7,1)

            ! debug
            !call h5write("tau_debug.h5", "/flow/u_norm", input_fields_pre(1,:,:,:,1))

        end subroutine

        subroutine inference(self, input_fields_pre, output_fields_post)
            !import
            class(ml_coupling_turbulence_t), intent(inout) :: self

            real(kind=8), dimension(:,:,:,:,:), intent(in) :: input_fields_pre
            real(kind=8), dimension(:,:,:,:,:), intent(out) :: output_fields_post

            
            ! NOTE: the FMI working tree added a set_strategy_debug_tag call
            ! here that never compiled (no debug_tag component exists on
            ! ml_coupling_t; the last reference build predates it). It is
            ! intentionally omitted to match the reference behavior.
            call self%coupling_strategy%ml_coupling_strategy_inference(input_fields_pre, output_fields_post)
        end subroutine

        subroutine postprocess_output(self, output_fields_post, output_fields)

            class(ml_coupling_turbulence_t), intent(inout) :: self

            real(kind=8), dimension(:,:,:,:,:), target, intent(in)  :: output_fields_post
            !type(field_ptr), dimension(:), intent(out) :: output_fields
            real(kind=8), dimension(:,:,:,:), target, intent(out) :: output_fields

            real(kind=8), dimension(:,:,:,:), allocatable :: output_fields_denorm
            integer, dimension(3) :: npad
            integer :: c, f
            integer :: i,j,k

            real(kind=8), dimension(:,:,:), pointer :: field
            real(kind=8), dimension(:,:,:), pointer :: u_sr, v_sr, w_sr
            real(kind=8), dimension(:,:,:), pointer :: tau_11, tau_22, tau_33

            integer :: gx, gy, gz
            integer :: nx, ny, nz

            real(kind=8), dimension(:,:,:), allocatable :: tmp, tmp_f
            integer :: err


            gx = self%ghost_cells(1)
            gy = self%ghost_cells(2)
            gz = self%ghost_cells(3)

            if (self%halo_lr > 0) then
                ! Reassemble chunked output [k^3, kept*4,...,3] into the
                ! brick layout [1, nx*4, ny*4, nz*4, 3] in place, then fall
                ! through to the stock postprocessing (which reads
                ! self%output_fields_post).
                call self%reassemble_chunks(self%output_fields_post)
                nx = size(output_fields_post, 2) / self%upsampling
                ny = size(output_fields_post, 3) / self%upsampling
                nz = size(output_fields_post, 4) / self%upsampling
            else if (self%coupling_strategy_id /= 0) then
                nx = size(output_fields_post, 2) / self%upsampling
                ny = size(output_fields_post, 3) / self%upsampling
                nz = size(output_fields_post, 4) / self%upsampling
                write(*,*) "nx = ", nx, " ny = ", ny, " nz = ", nz
            else
                nx = size(output_fields_post, 2)
                ny = size(output_fields_post, 3)
                nz = size(output_fields_post, 4)
            endif

            ! debug
            !call h5write("tau_debug.h5", "/flow/u_sr_norm", output_fields_post(1,:,:,:,1))

            ! 1) denormalization
            ! MLLIB (id = 0) will denormalize and compute tau tensors in Python!
            if (self%coupling_strategy_id /= 0) then
                call self%denormalize_fields(self%output_fields_post)
                call self%compute_tau(output_fields_post, output_fields)
            else
                ! just copy individual tau_ij tensors from output_field_post to output_field 
                ! tau_11
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                1 &
                             ) = output_fields_post(1,:,:,:,1)
                             
                ! tau_12
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                2 &
                             ) = output_fields_post(1,:,:,:,2)

                ! tau_13
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                3 &
                             ) = output_fields_post(1,:,:,:,3)

                ! tau_22
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                4 &
                             ) = output_fields_post(1,:,:,:,4)

                ! tau_23
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                5 &
                             ) = output_fields_post(1,:,:,:,5)

                ! tau_33
                output_fields(  1 + gx : nx + gx, &
                                1 + gy : ny + gy, &
                                1 + gz : nz + gz, &
                                6 &
                             ) = output_fields_post(1,:,:,:,6)
                             
            endif

        end subroutine

        subroutine parallel_finalize(self)
            !import 
            class(ml_coupling_turbulence_t), intent(inout) :: self

        end subroutine

        subroutine finalize(self)
            !import 
            class(ml_coupling_turbulence_t), intent(inout) :: self
    
            call self%coupling_strategy%ml_coupling_strategy_finalize()
            deallocate(self%coupling_strategy)
            deallocate(self%input_fields_pre)
            deallocate(self%output_fields_post)

            deallocate(self%field_cpy)
            deallocate(self%filter_kernel)

            deallocate(self%uij_sr)
            deallocate(self%uij_filt)
            deallocate(self%ui_filt)
            deallocate(self%uj_filt)
        end subroutine

        subroutine uniform_filtering(self, field, filtered_field)
            class(ml_coupling_turbulence_t), intent(inout) :: self

            real(kind=8), dimension(:,:,:), intent(in) :: field 
            real(kind=8), dimension(:,:,:), intent(out) :: filtered_field
            
            integer :: i, j, k, l, idx, start
            integer :: npad
            integer :: err
            integer :: nx, ny, nz

            ! implement the filter similar to scipy.ndimage.uniform_filter
            ! scipy implements multi-dimensional filter as a sequence of 1D filters

            nx = size(field, 1)
            ny = size(field, 2)
            nz = size(field, 3)

            if (modulo(self%filter_size, 2) .eq. 0) then
                write(*,*) "WARNING: filter size is an even number! We assume odd filter sizes for now!" // "(", self%filter_size, ")" 
            endif 
            npad = self%filter_size / 2

            self%field_cpy(:,:,:) = field(:,:,:)
            
            ! filter x-direction
            do i = 1, nx
                do j = 1, ny
                    do k = 1, nz
                        ! fill kernel values
                        start = j - npad - 1
                        do l = 1, self%filter_size
                            idx = start + l
                            if (idx < 1 .or. idx > ny) then
                                ! n % p returns {0, p-1}, so zero-based indexing
                                ! transform Fortran 1-based indicies to zero based and back
                                idx = modulo(idx - 1, ny) + 1
                            endif
                            self%filter_kernel(l) = self%field_cpy(i,idx,k)
                        end do
                        filtered_field(i,j,k) = sum(self%filter_kernel) / self%filter_size
                    end do
                end do
            end do

            self%field_cpy(:,:,:) = filtered_field(:,:,:)

            ! filter y-direction
            do i = 1, nx
                do j = 1, ny
                    do k = 1, nz
                        ! fill kernel values
                        start = i - npad - 1
                        do l = 1, self%filter_size
                            idx = start + l
                            if (idx < 1 .or. idx > nx) then
                                ! n % p returns {0, p-1}, so zero-based indexing
                                ! transform Fortran 1-based indicies to zero based and back
                                idx = modulo(idx - 1, nx) + 1
                            endif
                            self%filter_kernel(l) = self%field_cpy(idx,j,k)
                        end do
                        filtered_field(i,j,k) = sum(self%filter_kernel) / self%filter_size
                    end do
                end do
            end do

            self%field_cpy(:,:,:) = filtered_field(:,:,:)

            ! filter z-direction
            do i = 1, nx
                do j = 1, ny
                    do k = 1, nz
                        ! fill kernel values
                        start = k - npad - 1
                        do l = 1, self%filter_size
                            idx = start + l
                            ! n % p returns {0, p-1}, so zero-based indexing
                            ! transform Fortran 1-based indicies to zero based and back
                            if (idx < 1 .or. idx > nz) then
                                idx = modulo(idx - 1, nz) + 1
                            endif
                            self%filter_kernel(l) = self%field_cpy(i,j,idx)
                        end do
                        filtered_field(i,j,k) = sum(self%filter_kernel) / self%filter_size
                    end do
                end do
            end do   
            
        end subroutine

        subroutine downsampling(self, field, field_ds, factor)
            class(ml_coupling_turbulence_t), intent(inout) :: self

            real(kind=8), dimension(:,:,:), intent(in) :: field 
            real(kind=8), dimension(:,:,:), intent(out) :: field_ds
            integer, intent(in) :: factor

            field_ds(:,:,:) = field(::factor, ::factor, ::factor)

        end subroutine

        subroutine compute_tau(self, output_fields_post, output_fields)
            class(ml_coupling_turbulence_t), intent(inout) :: self

            real(kind=8), dimension(:,:,:,:,:), intent(in), contiguous, target  :: output_fields_post
            real(kind=8), dimension(:,:,:,:),   intent(out), contiguous, target :: output_fields

            real(kind=8), dimension(:,:,:), pointer :: u_sr, v_sr, w_sr
            real(kind=8), dimension(:,:,:), pointer :: tau_11, tau_12, tau_13
            real(kind=8), dimension(:,:,:), pointer :: tau_22, tau_23
            real(kind=8), dimension(:,:,:), pointer :: tau_33

            integer :: nx, ny, nz
            integer :: gx, gy, gz

#ifdef SCOREP
            SCOREP_USER_REGION_DEFINE( tauij_handle )
            SCOREP_USER_REGION_BEGIN( tauij_handle, "compute_tauij", SCOREP_USER_REGION_TYPE_COMMON)
#endif

            gx = self%ghost_cells(1)
            gy = self%ghost_cells(2)
            gz = self%ghost_cells(3)

            if (self%coupling_strategy_id /= 0) then
                nx = size(output_fields_post, 2) / self%upsampling
                ny = size(output_fields_post, 3) / self%upsampling
                nz = size(output_fields_post, 4) / self%upsampling
                write(*,*) "nx = ", nx, " ny = ", ny, " nz = ", nz
            else
                nx = size(output_fields_post, 2)
                ny = size(output_fields_post, 3)
                nz = size(output_fields_post, 4)
            endif

            u_sr => output_fields_post(1,:,:,:,1)
            v_sr => output_fields_post(1,:,:,:,2)
            w_sr => output_fields_post(1,:,:,:,3)

            call self%uniform_filtering(output_fields_post(1,:,:,:,1), self%tmp_filt)
            call self%downsampling(self%tmp_filt, self%u_ds, self%upsampling)

            call self%uniform_filtering(v_sr, self%tmp_filt)
            call self%downsampling(self%tmp_filt, self%v_ds, self%upsampling)

            call self%uniform_filtering(w_sr, self%tmp_filt)
            call self%downsampling(self%tmp_filt, self%w_ds, self%upsampling)


            ! tau_11
            tau_11 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        1 &
                                    )
            call self%compute_tau_ij(u_sr, u_sr, self%u_ds, self%u_ds, tau_11)

            ! tau_12
            tau_12 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        2 &
                                    )
            call self%compute_tau_ij(u_sr, v_sr, self%u_ds, self%v_ds, tau_12)

            ! tau_13
            tau_13 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        3 &
                                    )
            call self%compute_tau_ij(u_sr, w_sr, self%u_ds, self%w_ds, tau_13)

            ! tau_22
            tau_22 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        4 &
                                    )
            call self%compute_tau_ij(v_sr, v_sr, self%v_ds, self%v_ds, tau_22)

            ! tau_23
            tau_23 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        5 &
                                    )
            call self%compute_tau_ij(v_sr, w_sr, self%v_ds, self%w_ds, tau_23)

            ! tau_33
            tau_33 => output_fields(    1 + gx : nx + gx, &
                                        1 + gy : ny + gy, &
                                        1 + gz : nz + gz, &
                                        6 &
                                    )
            call self%compute_tau_ij(w_sr, w_sr, self%w_ds, self%w_ds, tau_33)

            ! note: for homogeneous isotropic flow sum of the diagonal elements needs to be 1 --> thus kinetic energy is substracted. So this is probably application specific!
            ! TODO: maybe refactor into a flag that the user can set if needed
            self%residual_kinetic_energy(:,:,:) = 0.5 * ((tau_11(:,:,:) + tau_22(:,:,:)) + tau_33(:,:,:))
            write(*,*) "Fortran: sum of residual kinetic energy = ", sum(self%residual_kinetic_energy)
            
            ! note(fabian): it is important to explicitly define 2.0 and 3.0 as real kind=8 to keep accuracy with the reference result from MLLIB !
            tau_11(:,:,:) = tau_11(:,:,:) - (2.0_8 / 3.0_8 * self%residual_kinetic_energy(:,:,:))
            tau_22(:,:,:) = tau_22(:,:,:) - (2.0_8 / 3.0_8 * self%residual_kinetic_energy(:,:,:))
            tau_33(:,:,:) = tau_33(:,:,:) - (2.0_8 / 3.0_8 * self%residual_kinetic_energy(:,:,:))

#ifdef SCOREP
            SCOREP_USER_REGION_END( tauij_handle )
#endif

        end subroutine

        subroutine compute_tau_ij(self, ui_sr, uj_sr, ui_ds, uj_ds, tau_ij)
            class(ml_coupling_turbulence_t), intent(inout) :: self
            
            real(kind=8), dimension(:,:,:), intent(in)  :: ui_sr, uj_sr
            real(kind=8), dimension(:,:,:), intent(in)  :: ui_ds, uj_ds
            real(kind=8), dimension(:,:,:), intent(out) :: tau_ij

            call self%uniform_filtering(ui_sr(:,:,:) * uj_sr(:,:,:), self%tmp_filt)
            call self%downsampling(self%tmp_filt, self%prod_ds, self%upsampling)
            tau_ij(:,:,:) = self%prod_ds(:,:,:) - (ui_ds(:,:,:) * uj_ds(:,:,:))

        end subroutine

        ! ------------------------------------------------------------------
        ! Experimental halo exchange + chunk repack.
        !
        ! input_fields: solver field incl. its own ghost cells, [nxo,nyo,nzo,3]
        ! result: input_fields_pre [k^3, kept+2h, kept+2h, kept+2h, 3] where
        ! each batch element is a halo-padded chunk of the local brick. The
        ! halo comes from the Cartesian neighbours on app_comm (sd%comm is a
        ! proper MPI Cartesian communicator; non-periodic directions report
        ! MPI_PROC_NULL and the halo stays zero - matching the stock model
        ! zero-padding there).
        ! ------------------------------------------------------------------
        subroutine halo_neighbour(self, dir, disp, isrc, idst)
            class(ml_coupling_turbulence_t), intent(in) :: self
            integer, intent(in) :: dir, disp
            integer, intent(out) :: isrc, idst
            ! ranks exported by arts_hooks in order: xm xp ym yp zm zp
            ! stored here as pg_npx=xm pg_npy=xp pg_npz=ym pg_iproc=yp
            ! pg_jproc=zm pg_kproc=zp ; pg_rank = sd Cartesian comm
            isrc = MPI_PROC_NULL; idst = MPI_PROC_NULL
            if (dir == 0) then
                if (disp < 0) then; idst = self%pg_npx; isrc = self%pg_npx
                else;              idst = self%pg_npy; isrc = self%pg_npy; endif
            else if (dir == 1) then
                if (disp < 0) then; idst = self%pg_npz; isrc = self%pg_npz
                else;              idst = self%pg_iproc; isrc = self%pg_iproc; endif
            else
                if (disp < 0) then; idst = self%pg_jproc; isrc = self%pg_jproc
                else;              idst = self%pg_kproc; isrc = self%pg_kproc; endif
            end if
        end subroutine halo_neighbour

        subroutine halo_exchange_and_repack(self, input_fields, input_fields_pre)
            class(ml_coupling_turbulence_t), intent(inout) :: self
            real(kind=8), dimension(:,:,:,:), intent(in)  :: input_fields
            real(kind=8), dimension(:,:,:,:,:), intent(out) :: input_fields_pre

            integer :: gx, gy, gz
            integer :: nx, ny, nz          ! kept cells of the local brick
            integer :: h, k, kept, nch
            integer :: c, i, j, kk, a, e, f, b, ierr
            integer :: isrc, idst
            real(kind=8), dimension(:,:,:,:), allocatable :: padded   ! [nx+2h, ny+2h, nz+2h, 3]
            real(kind=8), dimension(:,:,:,:), allocatable :: sbuf, rbuf

            gx = self%ghost_cells(1); gy = self%ghost_cells(2); gz = self%ghost_cells(3)
            h = self%halo_lr
            k = self%chunks_per_dim
            nx = size(input_fields, 1) - 2*gx
            ny = size(input_fields, 2) - 2*gy
            nz = size(input_fields, 3) - 2*gz
            kept = self%kept_lr
            nch = k**3

            ! Neighbour ranks come from the process grid exported by
            ! arts_hooks (CMI_TURB_PGRID); no Cartesian communicator needed.

            write(*,'(A,I0,A,I0,A,I0,A,I0,A)') " ml-halo: exchange nx=", nx, " ny=", ny, &
                " nz=", nz, " h=", h

            allocate(padded(nx+2*h, ny+2*h, nz+2*h, 3))
            padded = 0.0d0

            ! 1) local interior into the center
            do c = 1, 3
                padded(h+1:h+nx, h+1:h+ny, h+1:h+nz, c) = &
                    input_fields(1+gx:nx+gx, 1+gy:ny+gy, 1+gz:nz+gz, c)
            end do

            ! 2) exchange the halo, one direction at a time (x, y, z).
            !    Buffers are the full face slabs (all 3 channels packed).
            ! x-direction: send my left face (interior edge), receive right halo
            allocate(sbuf(h, ny, nz, 3), rbuf(h, ny, nz, 3))
            do c = 1, 3
                sbuf(:,:,:,c) = padded(h+1:2*h, h+1:h+ny, h+1:h+nz, c)
            end do
            call self%halo_neighbour(0, -1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1101, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1101, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(nx+h+1:nx+2*h, h+1:h+ny, h+1:h+nz, c) = rbuf(:,:,:,c)
                end do
            end if
            do c = 1, 3
                sbuf(:,:,:,c) = padded(nx+1:nx+h, h+1:h+ny, h+1:h+nz, c)
            end do
            call self%halo_neighbour(0, 1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1102, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1102, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(1:h, h+1:h+ny, h+1:h+nz, c) = rbuf(:,:,:,c)
                end do
            end if
            deallocate(sbuf, rbuf)

            ! y-direction
            allocate(sbuf(nx+2*h, h, nz, 3), rbuf(nx+2*h, h, nz, 3))
            do c = 1, 3
                sbuf(:,:,:,c) = padded(1:nx+2*h, h+1:2*h, h+1:h+nz, c)
            end do
            call self%halo_neighbour(1, -1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1201, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1201, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(1:nx+2*h, ny+h+1:ny+2*h, h+1:h+nz, c) = rbuf(:,:,:,c)
                end do
            end if
            do c = 1, 3
                sbuf(:,:,:,c) = padded(1:nx+2*h, ny+1:ny+h, h+1:h+nz, c)
            end do
            call self%halo_neighbour(1, 1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1202, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1202, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(1:nx+2*h, 1:h, h+1:h+nz, c) = rbuf(:,:,:,c)
                end do
            end if
            deallocate(sbuf, rbuf)

            ! z-direction
            allocate(sbuf(nx+2*h, ny+2*h, h, 3), rbuf(nx+2*h, ny+2*h, h, 3))
            do c = 1, 3
                sbuf(:,:,:,c) = padded(1:nx+2*h, 1:ny+2*h, h+1:2*h, c)
            end do
            call self%halo_neighbour(2, -1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1301, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1301, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(1:nx+2*h, 1:ny+2*h, nz+h+1:nz+2*h, c) = rbuf(:,:,:,c)
                end do
            end if
            do c = 1, 3
                sbuf(:,:,:,c) = padded(1:nx+2*h, 1:ny+2*h, nz+1:nz+h, c)
            end do
            call self%halo_neighbour(2, 1, isrc, idst)
            call MPI_Sendrecv(sbuf, size(sbuf), MPI_DOUBLE_PRECISION, idst, 1302, &
                              rbuf, size(rbuf), MPI_DOUBLE_PRECISION, isrc, 1302, &
                              self%pg_rank, MPI_STATUS_IGNORE, ierr)
            if (isrc /= MPI_PROC_NULL) then
                do c = 1, 3
                    padded(1:nx+2*h, 1:ny+2*h, 1:h, c) = rbuf(:,:,:,c)
                end do
            end if
            deallocate(sbuf, rbuf)

            ! 3) repack into chunks: batch elements are (a,e,f) blocks of the
            !    padded brick, each [kept+2h]^3.
            b = 0
            do a = 1, k
                do e = 1, k
                    do f = 1, k
                        b = b + 1
                        do c = 1, 3
                            input_fields_pre(b,:,:,:,c) = padded( &
                                (a-1)*kept+1 : a*kept+2*h, &
                                (e-1)*kept+1 : e*kept+2*h, &
                                (f-1)*kept+1 : f*kept+2*h, &
                                c )
                        end do
                    end do
                end do
            end do
            deallocate(padded)

        end subroutine halo_exchange_and_repack

        ! ------------------------------------------------------------------
        ! In halo/chunk mode the strategy returned
        ! [k^3, kept*4, kept*4, kept*4, 3] (batch = chunks). Reassemble the
        ! brick layout [1, nx*4, ny*4, nz*4, 3] in place: allocate a scratch
        ! copy, scatter the chunk interiors back, then overwrite the argument.
        ! (Called with the *allocatable* component self%output_fields_post
        ! via postprocess_output, so move_alloc back is safe there; here we
        ! write through a pointer-free copy to keep the interface intent(in).)
        ! ------------------------------------------------------------------
        subroutine reassemble_chunks(self, output_fields_post)
            class(ml_coupling_turbulence_t), intent(inout) :: self
            real(kind=8), dimension(:,:,:,:,:), allocatable, intent(inout) :: output_fields_post

            integer :: k, kept, k4, n4, c, a, e, f, b
            real(kind=8), dimension(:,:,:,:,:), allocatable :: brick

            k = self%chunks_per_dim
            kept = self%kept_lr
            k4 = kept * self%upsampling
            n4 = k * k4

            allocate(brick(1, n4, n4, n4, size(output_fields_post, 5)))

            b = 0
            do a = 1, k
                do e = 1, k
                    do f = 1, k
                        b = b + 1
                        do c = 1, size(output_fields_post, 5)
                            brick(1, (a-1)*k4+1:a*k4, (e-1)*k4+1:e*k4, (f-1)*k4+1:f*k4, c) = &
                                output_fields_post(b, :, :, :, c)
                        end do
                    end do
                end do
            end do

            ! Replace the argument array with the brick layout. The caller
            ! passed the allocatable component; swap via move_alloc when the
            ! shapes differ.
            if (all(shape(output_fields_post) /= shape(brick))) then
                deallocate(output_fields_post)
                allocate(output_fields_post(1, n4, n4, n4, size(brick, 5)))
            end if
            output_fields_post = brick
            deallocate(brick)
            if (self%irank == 0) then
                write(*,'(A,I0,A,I0,A)') " ml-halo: reassembled ", k**3, &
                    " chunks -> brick [1,", n4, "]^3"
            end if
        end subroutine reassemble_chunks

end module