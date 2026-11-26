# CMI CIAO integration

Drop-in replacement for the [Fortran-ML-Interface](https://git-ce.rwth-aachen.de/hpc-research/hpc-ai/fortran-ml-interface)
(FMI) `ml_coupling` layer of the CIAO solver, backed by the CPP-ML-Interface
(CMI) providers. CIAO's source compiles unchanged against these modules: the
module names, derived types, and call signatures
(`ml_coupling_t`, `ml_coupling_turbulence_t`, `ml_coupling_combustion_t`,
`%init(...)`, `%ml_step()`, `ml_coupling_mpmd_init`) are identical to FMI.

## Provenance

The Fortran numerics (ghost-cell trimming, min-max normalization, the
tau_ij reconstruction from super-resolved velocities, omega denormalization)
are copied verbatim from FMI commit `9e0014e4cbe53e266859be4097c5068cbf25de8d`
(`/work/rwth0792/fortran-ml-interface`, read-only reference). Only the
strategy/inference layer is replaced. See
`provenance/ciao/patches/ciao-aimerge-uncommitted-state.patch` in the
workspace for the CIAO-side state this integrates with.

## Architecture

```
CIAO arts_hooks.f90 / combust_model_premixed.f90   (unmodified source)
        |  use ml_coupling_turbulence / ml_coupling_combustion
        v
fortran/ml_coupling.F90                (FMI base type, adapted MPMD hooks)
fortran/ml_coupling_turbulence.F90    (FMI numerics, CMI dispatch)
fortran/ml_coupling_combustion.F90    (FMI numerics, CMI dispatch)
fortran/ml_coupling_strategy.F90      (FMI abstract strategy, CMI version)
fortran/ml_coupling_strategy_cmi.F90 (CMI strategy: C bindings)
        |  C ABI (cmi_ciao_strategy.h)
        v
cmi_ciao_strategy.cpp                 (5-D tensor wrap, double<->float32)
        |  CMI providers
        +- AIxeleratorService   (strategy 1 / 3)
        +- SmartSim              (strategy 4)
        +- PhyDLL                (strategy 2 / 5, MPMD)
```

## Strategy ids

CIAO selects the backend with the input-file key `ML_Coupling_Strategy` and
the environment variable `CIAO_ML_COUPLING_STRATEGY` (both must agree; CIAO
requires the env var anyway for the MPMD split). Ids stay single-digit so
CIAO's one-character env read keeps working:

| id | backend | MPMD |
|---|---|---|
| 1 or 3 | CMI + AIxeleratorService | no |
| 2 or 5 | CMI + PhyDLL | yes (world split in `parallel_init`) |
| 4 | CMI + SmartSim | no |

Legacy FMI ids map onto the same meanings (1 = AIx, 2 = PhyDLL), so existing
CIAO input files work unchanged.

## Data contract

One 5-D input tensor and one 5-D output tensor per rank, both
`[batch, x, y, z, channels]` with channels-last storage. A Fortran
`(b,x,y,z,c)` column-major array has the same element order as a C
`[b][x][y][z][c]` row-major array, so the shim wraps the solver's buffers
without reordering. CIAO packs `real(8)`; the models are float32, and the
shim converts in both directions exactly like the legacy FMI AIx path.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `CIAO_ML_COUPLING_STRATEGY` | (required) | backend id (see table above) |
| `CMI_CIAO_AIX_COMMUNICATION_MODE` | `collective` | AIx mode (`collective`/`pipelined`) |
| `CMI_CIAO_SMARTSIM_DEVICE` | `GPU` | SmartSim device (`CPU`/`GPU`) |
| `CMI_CIAO_SMARTSIM_MODEL_BACKEND` | `TORCH` | RedisAI backend |
| `CMI_CIAO_SMARTSIM_MODEL_NAME` | `ciao_model` | DB model key |
| `CMI_CIAO_SMARTSIM_HOST` / `_PORT` | `""` / `-1` | explicit DB endpoint (or `SSDB`) |
| `CMI_CIAO_SMARTSIM_BATCH_SIZE` | `0` | RedisAI model batching |
| `CMI_CIAO_SMARTSIM_DB_LAYOUT` | `shared` | SmartSim DB layout |
| `CMI_CIAO_PHYDLL_BACKEND` | `TORCH` | DL client model backend |
| `CMI_CIAO_PHYDLL_DEVICE` | `GPU` | DL client device |
| `CMI_CIAO_PHYDLL_BATCH_SIZE` | `0` | client forward chunking |
| `CMI_CIAO_PHYDLL_TRANSPORT_LAYOUT` | `auto` | PhyDLL transport layout |
| `CMI_CIAO_PHYDLL_READINESS_WAIT` | `0` | solver readiness wait |

## MPMD (PhyDLL) lifecycle

`cmi_ciao_mpmd_init` performs the PhyDLL world split from CIAO's
`parallel_init` (before the input file is parsed) and hands CIAO the
solver-only communicator. The CMI PhyDLL provider constructed later must not
re-initialize PhyDLL; this is signalled through
`CMI_PHYDLL_ASSUME_INITIALIZED=1`, which the provider honors (the provider
neither initializes nor finalizes PhyDLL then). `cmi_ciao_mpmd_finalize`
(reached through `ml_coupling_mpmd_finalize`, which the CIAO build calls
from `parallel_final` instead of the legacy `phydll_finalize_f()`) tears
PhyDLL down.

## Building

The adapter is a standalone dual-mode CMake project. It links the prebuilt
CMI core and **inherits the provider selection** (WITH_AIX / WITH_SMARTSIM /
WITH_PHYDLL) from the core build's `CMakeCache.txt`, so it can never drift
from the core:

```bash
# standalone
cmake -S cmi/integrations/ciao -B <build> \
      -DCMI_BUILD_DIR=$(pwd)/cmi/BUILD-providers
cmake --build <build>
```

CIAO's build compiles the adapter itself (`add_subdirectory`, "CIAO includes
CMI"); only the CMI core is prebuilt by `scripts/build_cmi.sh`. The target
`cmi_ciao` (alias `mlCouplingLib`, the historical name used by CIAO's
per-source CMakeLists) produces `libcmi_ciao.so` plus the Fortran `.mod`
files.

## Known limitations (fidelity notes)

- `ml_coupling_turbulence` hardcodes `upsampling = 4` (inherited from FMI);
  the input file's `TSRGAN upfactor` is not consulted. Matches the TSRGAN
  4x model; do not use with other upfactors.
- The legacy MLLIB (id 0) strategy does not exist in this integration; ids
  0 and unknown ids fail with a clear error.
- Score-P: the Fortran sources keep the `#ifdef SCOREP` regions of FMI; a
  Score-P build requires the `scorep/SCOREP_User.inc` include path.
