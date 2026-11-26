#ifndef CMI_CIAO_STRATEGY_H
#define CMI_CIAO_STRATEGY_H

/*
 * C ABI of the CPP-ML-Interface (CMI) strategy shim for the CIAO solver.
 *
 * This shim is the inference backend of the drop-in replacement for the
 * Fortran-ML-Interface (FMI) `ml_coupling` modules (cmi/integrations/ciao/
 * fortran). It owns exactly one 5-D input tensor and one 5-D output tensor,
 * both in CIAO's layout [batch][x][y][z][channels] with channels-last
 * storage, and runs them through one of the CMI providers:
 *
 *   strategy id 1 or 3 : AIxeleratorService (CMI AIx provider)
 *   strategy id 2 or 5 : PhyDLL             (CMI PhyDLL provider, MPMD)
 *   strategy id 4      : SmartSim           (CMI SmartSim provider)
 *
 * CIAO packs `real(8)` fields; the models are float32, so the shim converts
 * on both directions, matching the legacy FMI AIx path (r8 -> r4 -> r8).
 *
 * Memory layout note: a Fortran array declared (b, x, y, z, c) is stored
 * column-major with the last dimension contiguous, which is bit-identical
 * to a C row-major array indexed [b][x][y][z][c]. All pointers passed over
 * this ABI must point to contiguous storage with that shape order.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Create a coupling for one 5-D model. `input_shape`/`output_shape` are
 * 5-element arrays [b, x, y, z, c] in CIAO order. `model_path` is a
 * null-terminated path. `app_comm` is a Fortran MPI communicator handle
 * (MPI_Fint); it is only used by the AIx provider. `batch_size` is the
 * micro-batch ceiling forwarded to AIx (the legacy FMI value is nproc).
 *
 * Returns an opaque handle, or NULL on failure (diagnostics on stderr).
 */
void *cmi_ciao_create(int strategy_id,
                      const char *model_path,
                      const int64_t *input_shape,
                      const int64_t *output_shape,
                      int batch_size,
                      int app_comm);

/*
 * Run one inference. `input_fields_pre` and `output_fields_post` point to
 * contiguous arrays matching the shapes given at creation; the input is
 * converted to float32, the provider runs, the output is converted back to
 * double. Returns 0 on success, non-zero on failure.
 */
int cmi_ciao_inference(void *handle,
                       const double *input_fields_pre,
                       double *output_fields_post);

/*
 * Destroy the coupling and free all resources. Safe on NULL.
 */
void cmi_ciao_destroy(void *handle);

/*
 * MPMD initialization hook, called from CIAO's parallel_init before the
 * input file is parsed (mirrors FMI's ml_coupling_mpmd_init). For the
 * PhyDLL strategies this performs the world split and writes the solver-only
 * communicator to *local_comm (a Fortran MPI handle). For every other
 * strategy *local_comm is set to global_comm and nothing else happens.
 *
 * Must be called collectively by all solver ranks; the DL client ranks
 * perform their side of the split through PhyDLL itself.
 * Returns 0 on success.
 */
int cmi_ciao_mpmd_init(int strategy_id, int global_comm, int *local_comm);

/*
 * MPMD finalization hook, called from CIAO's parallel_final (replaces the
 * legacy `phydll_finalize_f()` call). No-op for non-PhyDLL strategies.
 * Returns 0 on success.
 */
int cmi_ciao_mpmd_finalize(int strategy_id);

/*
 * Human-readable description of the last error on this thread.
 */
const char *cmi_ciao_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* CMI_CIAO_STRATEGY_H */
