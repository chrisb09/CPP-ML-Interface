#ifdef SCOREP
#include "scorep/SCOREP_User.inc"
#endif

! CMI replacement of the FMI ml_coupling_strategy module.
!
! Keeps the abstract strategy interface of the Fortran-ML-Interface
! (provenance: /work/rwth0792/fortran-ml-interface, commit 9e0014e, read
! only; see cmi/integrations/ciao/README.md) so the turbulence and
! combustion couplers compile unchanged. The concrete backend is always the
! CMI strategy (ml_coupling_strategy_cmi_t); the MPMD hooks route through
! the CMI CIAO shim instead of FMI's mllib_connector/phydll_f bindings.
!
! Strategy ids (single digits, so CIAO's single-character env read of
! CIAO_ML_COUPLING_STRATEGY keeps working):
!   1 or 3 : CMI + AIxeleratorService
!   2 or 5 : CMI + PhyDLL        (MPMD)
!   4      : CMI + SmartSim

module ml_coupling_strategy

    use iso_c_binding

    implicit none

    type, abstract :: ml_coupling_strategy_t

        character(len=64) :: debug_tag

        contains

        procedure(abstract_ml_coupling_strategy_init), deferred :: ml_coupling_strategy_init
        procedure(abstract_ml_coupling_strategy_inference), deferred :: ml_coupling_strategy_inference
        procedure(abstract_ml_coupling_strategy_finalize), deferred :: ml_coupling_strategy_finalize

        procedure :: set_strategy_debug_tag

    end type ml_coupling_strategy_t

    interface

        subroutine abstract_ml_coupling_strategy_init(self, model, input_shape, output_shape, batch_size, comm)
            import
            class(ml_coupling_strategy_t), intent(inout) :: self

            character(len=256),                 intent(in)    :: model
            integer, dimension(:),              intent(in)    :: input_shape
            integer, dimension(:),              intent(in)    :: output_shape
            integer,                            intent(in)    :: batch_size
            integer,                            intent(inout) :: comm
        end subroutine

        subroutine abstract_ml_coupling_strategy_inference(self, input_fields, output_fields)
            import
            class(ml_coupling_strategy_t), intent(inout) :: self

            real(8), dimension(:,:,:,:,:), intent(in),  target, contiguous  &
              :: input_fields
            real(8), dimension(:,:,:,:,:), intent(out), target, contiguous  &
              :: output_fields
        end subroutine

        subroutine abstract_ml_coupling_strategy_finalize(self)
            import
            class(ml_coupling_strategy_t), intent(inout) :: self
        end subroutine

    end interface

    contains

        subroutine set_strategy_debug_tag(self, tag)
            class(ml_coupling_strategy_t) :: self
            character(len=*) :: tag

            self%debug_tag = tag
        end subroutine set_strategy_debug_tag

end module ml_coupling_strategy
