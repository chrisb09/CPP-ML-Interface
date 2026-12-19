#!/bin/bash

if [ -n "${ZSH_VERSION:-}" ]; then
    eval '_cmi_env_script="${(%):-%x}"'
else
    _cmi_env_script="${BASH_SOURCE[0]:-$0}"
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${_cmi_env_script}")" && pwd -P)"
unset _cmi_env_script

if [ -n "${ZSH_VERSION:-}" ]; then
    if [ -f /opt/lmod/lmod/init/zsh ]; then
        . /opt/lmod/lmod/init/zsh
    fi
else
    if [ -f /opt/lmod/lmod/init/bash ]; then
        . /opt/lmod/lmod/init/bash
    fi
fi

# Disable Lmod pagination and interactive warning prompts
# export TERM=dumb
export LMOD_PAGER=cat
export PAGER=cat
export TMPDIR="${SMARTSIM_TMPDIR:-${SCRIPT_DIR}/tmp}"
mkdir -p "${TMPDIR}" 2>/dev/null || true

# SmartSim requirements:
# - Python 3.9-3.11, pip
# - CMake >= 3.13
# - C/C++ compilers, GNU Make > 4.0, git
# CUDA 12.3 path used here:
# - GCC < 13
# - CUDA 12.3
# - cuDNN 8.9-compatible family

# CUDA/12.4.0  GCCcore/11.3.0  Clang/15.0.5  GCC/11.3.0  OpenMPI/4.1.4  FFTW.MPI/3.3.10  HDF5/1.12.2  PnetCDF/1.12.3  cuDNN/8.9.7.29-CUDA-12.4.0  imkl/2024.2.0

module_names="OpenSSL/1.1
CUDA/12.4.0
GCCcore/11.3.0
Clang/15.0.5
GCC/11.3.0
OpenMPI/4.1.4
FFTW.MPI/3.3.10
HDF5/1.12.2
PnetCDF/1.12.3
cuDNN/8.9.7.29-CUDA-12.4.0
imkl/2024.2.0"

echo "Loading required modules..."
while IFS= read -r module; do
    [ -n "$module" ] || continue
    module load "$module" >/dev/null 2>&1 || true
done <<MODULES
$module_names
MODULES
unset module module_names

if [[ "${USE_SCOREP:-}" == "1" ]]; then
    if [ -f "${SCRIPT_DIR}/env_scorep.sh" ]; then
        . "${SCRIPT_DIR}/env_scorep.sh"
    else
        echo "Warning: local Score-P environment helper not found at ${SCRIPT_DIR}/env_scorep.sh"
    fi
fi

# Keep OpenSSL runtime path so Python SSL remains consistent.
export LD_LIBRARY_PATH="${EBROOTOPENSSL:-}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBCLANG_PATH="${EBROOTCLANG:-}/lib"
export CPPML_ENV_READY=1
