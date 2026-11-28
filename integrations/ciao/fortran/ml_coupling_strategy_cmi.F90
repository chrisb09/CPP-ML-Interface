#ifdef SCOREP
#include "scorep/SCOREP_User.inc"
#endif

! CMI inference strategy for CIAO (drop-in backend of the FMI strategy
! layer). All backends route through the C shim (cmi_ciao_strategy.h):
!
!   strategy id 1 or 3 : AIxeleratorService
!   strategy id 2 or 5 : PhyDLL (MPMD; the world split happened in
!                                 ml_cmi_mpmd_init during parallel_init)
!   strategy id 4      : SmartSim
!
! The strategy id is read from CIAO_ML_COUPLING_STRATEGY, the same
! environment variable CIAO's parallel_init uses for the MPMD split, so the
! two can never disagree.

module ml_coupling_strategy_cmi

    use ml_coupling_strategy
    use iso_c_binding
    use mpi

    implicit none

    ! ------------------------------------------------------------------
    ! C ABI of the CMI CIAO shim (cmi_ciao_strategy.h)
    ! ------------------------------------------------------------------
    interface

        function c_cmi_ciao_create(strategy_id, model_path, input_shape, &
                                   output_shape, batch_size, app_comm) &
             bind(C, name="cmi_ciao_create") result(handle)
            import :: c_ptr, c_int, c_int64_t, c_char
            integer(c_int), value :: strategy_id
            character(kind=c_char), intent(in) :: model_path(*)
            integer(c_int64_t), intent(in) :: input_shape(*)
            integer(c_int64_t), intent(in) :: output_shape(*)
            integer(c_int), value :: batch_size
            integer(c_int), value :: app_comm
            type(c_ptr) :: handle
        end function c_cmi_ciao_create

        function c_cmi_ciao_inference(handle, input_fields, output_fields) &
             bind(C, name="cmi_ciao_inference") result(status)
            import :: c_ptr, c_int
            type(c_ptr), value :: handle
            type(c_ptr), value :: input_fields
            type(c_ptr), value :: output_fields
            integer(c_int) :: status
        end function c_cmi_ciao_inference

        subroutine c_cmi_ciao_destroy(handle) bind(C, name="cmi_ciao_destroy")
            import :: c_ptr
            type(c_ptr), value :: handle
        end subroutine c_cmi_ciao_destroy

        function c_cmi_ciao_mpmd_init(strategy_id, global_comm, local_comm) &
             bind(C, name="cmi_ciao_mpmd_init") result(status)
            import :: c_int
            integer(c_int), value :: strategy_id
            integer(c_int), value :: global_comm
            integer(c_int), intent(out) :: local_comm
            integer(c_int) :: status
        end function c_cmi_ciao_mpmd_init

        function c_cmi_ciao_mpmd_finalize(strategy_id) &
             bind(C, name="cmi_ciao_mpmd_finalize") result(status)
            import :: c_int
            integer(c_int), value :: strategy_id
            integer(c_int) :: status
        end function c_cmi_ciao_mpmd_finalize

        function c_cmi_ciao_last_error() bind(C, name="cmi_ciao_last_error") result(err)
            import :: c_ptr
            type(c_ptr) :: err
        end function c_cmi_ciao_last_error

    end interface

    type, extends(ml_coupling_strategy_t) :: ml_coupling_strategy_cmi_t

        type(c_ptr) :: handle = c_null_ptr
        integer :: strategy_id = 0
        character(len=512) :: timing_file = ''
        integer :: timing_step = 0
        real(8) :: timing_last_coupling = 0.0d0
        logical :: timing_first_row = .true.

        contains

        procedure :: ml_coupling_strategy_init
        procedure :: ml_coupling_strategy_inference
        procedure :: ml_coupling_strategy_finalize
        procedure :: write_timing_row

    end type ml_coupling_strategy_cmi_t

    contains

        ! ------------------------------------------------------------------
        ! MPMD lifecycle (called from CIAO's parallel_init / parallel_final
        ! through ml_coupling_mpmd_init / ml_coupling_mpmd_finalize)
        ! ------------------------------------------------------------------
        subroutine ml_cmi_mpmd_init(ml_coupling_strategy_id, gcomm, lcomm)
            integer, intent(in)  :: ml_coupling_strategy_id
            integer, intent(in)  :: gcomm ! global communicator (solver + DL)
            integer, intent(out) :: lcomm ! local communicator (solver only)

            integer(c_int) :: status
            integer(c_int) :: local_comm

            status = c_cmi_ciao_mpmd_init(int(ml_coupling_strategy_id, c_int), &
                                          int(gcomm, c_int), local_comm)
            if (status /= 0) then
                write(*,*) "ERROR in ml_cmi_mpmd_init: cmi_ciao_mpmd_init failed with status ", status
                lcomm = gcomm
                return
            endif
            lcomm = int(local_comm)
        end subroutine ml_cmi_mpmd_init

        subroutine ml_cmi_mpmd_finalize(ml_coupling_strategy_id)
            integer, intent(in) :: ml_coupling_strategy_id

            integer(c_int) :: status

            status = c_cmi_ciao_mpmd_finalize(int(ml_coupling_strategy_id, c_int))
            if (status /= 0) then
                write(*,*) "WARNING in ml_cmi_mpmd_finalize: cmi_ciao_mpmd_finalize returned ", status
            endif
        end subroutine ml_cmi_mpmd_finalize

        ! ------------------------------------------------------------------
        ! Strategy interface
        ! ------------------------------------------------------------------
        subroutine ml_coupling_strategy_init(self, model, input_shape, output_shape, batch_size, comm)
            class(ml_coupling_strategy_cmi_t), intent(inout) :: self

            character(len=256),    intent(in)    :: model
            integer, dimension(:), intent(in)    :: input_shape
            integer, dimension(:), intent(in)    :: output_shape
            integer,               intent(in)    :: batch_size
            integer,               intent(inout) :: comm

            character(len=257) :: model_c
            character(len=16) :: ciao_ml_strategy
            integer, dimension(:), allocatable :: in_shape_use, out_shape_use
            integer(c_int64_t), dimension(:), allocatable :: input_shape_c, output_shape_c
            integer :: i, n_in, n_out, err
            integer :: status

            ! The strategy id must match the one used for the MPMD split in
            ! CIAO's parallel_init; both come from the same environment
            ! variable, which CIAO requires to be set.
            call get_environment_variable("CIAO_ML_COUPLING_STRATEGY", ciao_ml_strategy, status=err)
            if (err /= 0) then
                write(*,*) "ERROR in ml_coupling_strategy_cmi: CIAO_ML_COUPLING_STRATEGY not set."
                write(*,*) "  Expected: 1/3 = CMI+AIx, 2/5 = CMI+PhyDLL, 4 = CMI+SmartSim"
                return
            endif
            read(ciao_ml_strategy, *) self%strategy_id

            ! FMI passes 5-D shapes; the shim always expects [b,x,y,z,c].
            ! The legacy AIx strategy squeezed a singleton z away (4-D
            ! shapes); the CMI providers take the full 5-D shape, so no
            ! squeezing is performed here.
            n_in = size(input_shape)
            n_out = size(output_shape)
            allocate(in_shape_use(5), out_shape_use(5))
            in_shape_use = 1
            out_shape_use = 1
            in_shape_use(1:n_in) = input_shape(1:n_in)
            out_shape_use(1:n_out) = output_shape(1:n_out)

            allocate(input_shape_c(5), output_shape_c(5))
            do i = 1, 5
                input_shape_c(i) = int(in_shape_use(i), c_int64_t)
                output_shape_c(i) = int(out_shape_use(i), c_int64_t)
            end do

            model_c = trim(model) // c_null_char

            write(*,'(A,I0,A,A,A)') "CIAO CMI strategy: id=", self%strategy_id, &
                " model=", trim(model), " (CMI)"
            write(*,'(A,5(I0,x),A,5(I0,x))') "  input_shape  = [", in_shape_use, "]"
            write(*,'(A,5(I0,x),A,5(I0,x))') "  output_shape = [", out_shape_use, "]"

            self%handle = c_cmi_ciao_create(int(self%strategy_id, c_int), model_c, &
                                            input_shape_c, output_shape_c, &
                                            int(batch_size, c_int), int(comm, c_int))
            if (.not. c_associated(self%handle)) then
                write(*,*) "ERROR in ml_coupling_strategy_cmi: cmi_ciao_create failed!"
            endif

            ! Optional per-step timing CSV (h2-compatible schema), one file
            ! per rank: <CMI_ML_TIMING_CSV>_rank<comm_rank>.csv
            block
                character(len=512) :: csv_base
                integer :: rank_in_comm, rc, dot
                call get_environment_variable("CMI_ML_TIMING_CSV", csv_base, status=err)
                if (err == 0 .and. len_trim(csv_base) > 0) then
                    call mpi_comm_rank(comm, rank_in_comm, rc)
                    if (rc == 0 .and. rank_in_comm >= 0) then
                        ! insert _rank<N> before .csv like the h2 path
                        dot = index(trim(csv_base), '.csv', back=.true.)
                        if (dot > 0) then
                            write(self%timing_file, '(a,i0,a)') csv_base(1:dot-1)//'_rank', &
                                rank_in_comm, '.csv'
                        else
                            write(self%timing_file, '(a,i0,a)') trim(csv_base)//'_rank', &
                                rank_in_comm, '.csv'
                        endif
                    endif
                endif
            end block
        end subroutine ml_coupling_strategy_init

        subroutine ml_coupling_strategy_inference(self, input_fields, output_fields)
            class(ml_coupling_strategy_cmi_t), intent(inout) :: self

            real(8), dimension(:,:,:,:,:), intent(in),  target, contiguous :: input_fields
            real(8), dimension(:,:,:,:,:), intent(out), target, contiguous :: output_fields

            integer :: status
            integer, save :: timing_clock_rate = 0, timing_clock_max
            real(8) :: t_coupling_start, t_coupling_end
            integer(8) :: c_coupling_start, c_coupling_end

            if (.not. c_associated(self%handle)) then
                write(*,*) "ERROR in ml_coupling_strategy_cmi: inference on invalid handle!"
                return
            endif

            if (len_trim(self%timing_file) > 0) then
                if (timing_clock_rate == 0) call system_clock(count_rate=timing_clock_rate, count_max=timing_clock_max)
                call system_clock(c_coupling_start)
            endif

            status = c_cmi_ciao_inference(self%handle, c_loc(input_fields), c_loc(output_fields))

            if (len_trim(self%timing_file) > 0) then
                call system_clock(c_coupling_end)
                t_coupling_start = real(c_coupling_start, 8) / real(timing_clock_rate, 8)
                t_coupling_end = real(c_coupling_end, 8) / real(timing_clock_rate, 8)
                self%timing_last_coupling = t_coupling_end - t_coupling_start
                call self%write_timing_row(size(input_fields), size(output_fields))
            endif

            if (status /= 0) then
                write(*,*) "ERROR in ml_coupling_strategy_cmi: cmi_ciao_inference failed with status ", status
            endif
        end subroutine ml_coupling_strategy_inference

        ! h2-compatible per-step timing CSV (CMI_ML_TIMING_CSV):
        ! step,pack_s,coupling_s,unpack_s,samples,fields_in,fields_out
        ! CIAO packs/unpacks inside the C shim (no separate pack/unpack
        ! phases here), so pack_s/unpack_s are 0 and coupling_s carries the
        ! full call duration. One file per MPI rank via the rank suffix.
        subroutine write_timing_row(self, n_in, n_out)
            class(ml_coupling_strategy_cmi_t), intent(inout) :: self
            integer, intent(in) :: n_in, n_out

            integer :: unit, ios
            logical :: exists

            if (len_trim(self%timing_file) == 0) return

            inquire(file=trim(self%timing_file), exist=exists)
            open(newunit=unit, file=trim(self%timing_file), status='unknown', &
                 action='write', position='append', iostat=ios)
            if (ios /= 0) return
            if (.not. exists .or. self%timing_first_row) then
                write(unit, '(a)') 'step,pack_s,coupling_s,unpack_s,samples,fields_in,fields_out'
                self%timing_first_row = .false.
            endif
            self%timing_step = self%timing_step + 1
            write(unit, '(i0,a,f0.9,a,f0.9,a,f0.9,a,i0,a,i0,a,i0)') &
                self%timing_step, ',', 0.0d0, ',', self%timing_last_coupling, ',', 0.0d0, ',', &
                n_in, ',', 0, ',', n_out
            close(unit)
        end subroutine write_timing_row

        subroutine ml_coupling_strategy_finalize(self)
            class(ml_coupling_strategy_cmi_t), intent(inout) :: self

            if (c_associated(self%handle)) then
                call c_cmi_ciao_destroy(self%handle)
                self%handle = c_null_ptr
            endif
        end subroutine ml_coupling_strategy_finalize

end module ml_coupling_strategy_cmi
