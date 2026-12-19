#!/usr/bin/env bash

if [ -n "${ZSH_VERSION:-}" ]; then
    eval '_CMI_INSTALL_PATH="${(%):-%x}"'
    case "${ZSH_EVAL_CONTEXT:-}" in
        *:file*) _CMI_SOURCED=1 ;;
        *) _CMI_SOURCED=0 ;;
    esac
else
    _CMI_INSTALL_PATH="${BASH_SOURCE[0]:-$0}"
    if [ "${BASH_SOURCE[0]:-}" != "${0:-}" ]; then
        _CMI_SOURCED=1
    else
        _CMI_SOURCED=0
    fi
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${_CMI_INSTALL_PATH}")" && pwd -P)"
_CMI_CALLER_PWD="${PWD}"

_cmi_runtime_site_packages() {
    local env_dir="$1"
    if [ -d "${env_dir}/lib/python3.9/site-packages" ]; then
        printf '%s\n' "${env_dir}/lib/python3.9/site-packages"
    elif [ -d "${env_dir}/lib64/python3.9/site-packages" ]; then
        printf '%s\n' "${env_dir}/lib64/python3.9/site-packages"
    else
        return 1
    fi
}

_cmi_runtime_ready() {
    local env_dir="$1"
    local device="${2:-}"
    local site_packages
    [ -x "${env_dir}/bin/python" ] || return 1
    [ -f "${env_dir}/bin/smart" ] || return 1
    [ -f "${env_dir}/runtime_libs/libstdc++.so.6" ] || return 1
    [ -f "${env_dir}/runtime_libs/libgcc_s.so.1" ] || return 1
    site_packages="$(_cmi_runtime_site_packages "${env_dir}")" || return 1
    [ -f "${site_packages}/smartsim/_core/bin/redis-server" ] || return 1
    [ -f "${site_packages}/smartsim/_core/lib/redisai.so" ] || return 1
    [ -f "${site_packages}/smartsim/_core/lib/backends/redisai_torch/redisai_torch.so" ] || return 1
    if [ "${device}" = "cuda-12" ]; then
        [ -d "${site_packages}/torch" ] || return 1
    fi
    return 0
}

_cmi_runtime_importable() {
    local env_dir="$1"
    timeout 30 "${env_dir}/bin/python" -c "import smartsim" >/dev/null 2>&1
}

_cmi_find_runtime_tar() {
    local device="$1"
    local candidate
    for candidate in "${RUNTIME_TAR_SOURCE_DIR}/smartsim_${device}.tar" "${RUNTIME_ROOT}/smartsim_${device}.tar"; do
        if [ -f "${candidate}" ]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

_cmi_sanitize_venv() {
    local env_dir="$1"
    local old_prefix target py_bin
    [ -d "${env_dir}" ] || return 1
    if [ -f "${env_dir}/pyvenv.cfg" ]; then
        if grep -q '^home = ' "${env_dir}/pyvenv.cfg"; then
            sed -i 's|^home = .*|home = /usr/bin|' "${env_dir}/pyvenv.cfg"
        else
            printf 'home = /usr/bin\n' >> "${env_dir}/pyvenv.cfg"
        fi
    fi
    py_bin="/usr/bin/python3.9"
    if [ ! -x "${py_bin}" ]; then
        py_bin="$(command -v python3 2>/dev/null || true)"
    fi
    [ -n "${py_bin}" ] || return 1
    if [ -d "${env_dir}/bin" ]; then
        for target in python python3 python3.9; do
            rm -f "${env_dir}/bin/${target}"
            ln -s "${py_bin}" "${env_dir}/bin/${target}"
        done
        for old_prefix in "/hpcwork/ro092286/smartsim/CPP-ML-Interface/extern/python" "/rwthfs/rz/cluster/hpcwork/ro092286/smartsim/CPP-ML-Interface/extern/python"; do
            find "${env_dir}/bin" -maxdepth 1 -type l -lname "${old_prefix}/*" 2>/dev/null | while IFS= read -r _link; do
                _target="$(readlink "$_link")"
                _new_target="${RUNTIME_ROOT}${_target#${old_prefix}}"
                rm -f "$_link"
                ln -s "${_new_target}" "$_link"
            done
            find "${env_dir}/bin" -maxdepth 1 -type f -print0 2>/dev/null | xargs -0 -r grep -IlZ "${old_prefix}" 2>/dev/null | xargs -0 -r sed -i "s|${old_prefix}|${RUNTIME_ROOT}|g"
            find "${env_dir}/lib" -maxdepth 4 -type f \( -name '*.pth' -o -name 'direct_url.json' \) -print0 2>/dev/null | xargs -0 -r grep -IlZ "${old_prefix}" 2>/dev/null | xargs -0 -r sed -i "s|${old_prefix}|${RUNTIME_ROOT}|g"
        done
    fi
    [ -x "${env_dir}/bin/python" ] || return 1
    return 0
}

_cmi_prepare_runtime_from_tar() {
    local device="$1"
    local python_env="$2"
    local tar_path
    local tmp_dir
    if [ -d "${python_env}" ] && _cmi_runtime_ready "${python_env}" "${device}"; then
        return 0
    fi
    tar_path="$(_cmi_find_runtime_tar "${device}")" || return 2
    echo "Extracting SmartSim runtime for '${device}' from ${tar_path}..."
    mkdir -p "${RUNTIME_ROOT}" || return 1
    tmp_dir="$(mktemp -d "${RUNTIME_ROOT}/.smartsim_${device}.XXXXXX")" || return 1
    if ! tar --no-same-owner -xf "${tar_path}" -C "${tmp_dir}"; then
        rm -rf "${tmp_dir}"
        return 1
    fi
    if [ ! -d "${tmp_dir}/smartsim_${device}" ]; then
        echo "Extracted runtime tar ${tar_path} does not contain smartsim_${device}/" >&2
        rm -rf "${tmp_dir}"
        return 1
    fi
    if [ -e "${python_env}" ] || [ -L "${python_env}" ]; then
        rm -rf "${python_env}" || { rm -rf "${tmp_dir}"; return 1; }
    fi
    if ! mv "${tmp_dir}/smartsim_${device}" "${python_env}"; then
        rm -rf "${tmp_dir}"
        return 1
    fi
    rm -rf "${tmp_dir}"
    _cmi_sanitize_venv "${python_env}" || return 1
    _cmi_runtime_ready "${python_env}" "${device}" || return 1
    _cmi_runtime_importable "${python_env}" || return 1
    return 0
}

_cmi_install_main() {
    if [ -n "${ZSH_VERSION:-}" ]; then
        setopt localoptions shwordsplit
    fi

    # Set temporary directory to writable location to avoid /tmp issues with CUDA.
    export TMPDIR="${SCRIPT_DIR}/tmp"
    mkdir -p "$TMPDIR" || return 1

    . "${SCRIPT_DIR}/set_env_claix23_cuda12.4.sh" || return 1

    if [ "${SMARTSIM_BUILD_SCOREP:-0}" = "1" ]; then
        echo "SMARTSIM_BUILD_SCOREP=1: bootstrapping local PAPI and Score-P..."
        "${SCRIPT_DIR}/build_scorep.sh" || return 1
    fi

    EXTERN_LIBTORCH_ROOT=""
    if [ -n "${SMARTSIM_EXTERN_LIBTORCH_ROOT:-}" ]; then
        EXTERN_LIBTORCH_ROOT="${SMARTSIM_EXTERN_LIBTORCH_ROOT}"
    elif [ -d "${SCRIPT_DIR}/extern/libtorch" ] && [ -f "${SCRIPT_DIR}/extern/libtorch/lib/libtorch.so" ]; then
        EXTERN_LIBTORCH_ROOT="${SCRIPT_DIR}/extern/libtorch"
    elif [ -d "${SCRIPT_DIR}/../env/extern/libtorch" ] && [ -f "${SCRIPT_DIR}/../env/extern/libtorch/lib/libtorch.so" ]; then
        EXTERN_LIBTORCH_ROOT="$(cd -- "${SCRIPT_DIR}/../env/extern/libtorch" && pwd -P)"
    fi
    CREATE_LIBTORCH_SYMLINK=1
    FORCE_LIBTORCH_SYMLINK="${SMARTSIM_FORCE_LIBTORCH_SYMLINK:-0}"

    SMARTREDIS_DIR="${SCRIPT_DIR}/extern/SmartRedis"

    LIBTORCH_DIR_DEFAULT="${SCRIPT_DIR}/extern/libtorch"
    LIBTORCH_DIR="${SMARTSIM_LIBTORCH_DIR:-$LIBTORCH_DIR_DEFAULT}"
    LIBTORCH_VERSION="${SMARTSIM_LIBTORCH_VERSION:-2.4.0}"
    LIBTORCH_ARCH="${SMARTSIM_LIBTORCH_ARCH:-cu124}"

    RUNTIME_ROOT="${SMARTSIM_RUNTIME_ROOT:-${SCRIPT_DIR}/extern/python}"
    RUNTIME_TAR_SOURCE_DIR="${SMARTSIM_RUNTIME_TAR_SOURCE_DIR:-/work/ro092286/python}"
    RUNTIME_TAR_DIR="${SMARTSIM_RUNTIME_TAR_DIR:-$RUNTIME_ROOT}"
    CREATE_RUNTIME_TARS="${SMARTSIM_CREATE_RUNTIME_TARS:-0}"
    FORCE_RUNTIME_TAR_REBUILD="${SMARTSIM_FORCE_RUNTIME_TAR_REBUILD:-0}"
    VERIFY_RUNTIME_TAR_FRESHNESS="${SMARTSIM_VERIFY_RUNTIME_TAR_FRESHNESS:-0}"
    FORCE_INSTALL="${SMARTSIM_FORCE_INSTALL:-0}"

    RUNTIME_LIBSTDCPP_GCCCORE_VERSION="${SMARTSIM_RUNTIME_LIBSTDCPP_GCCCORE_VERSION:-13.2.0}"
    RUNTIME_LIBSTDCPP_SOURCE="/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/GCCcore/${RUNTIME_LIBSTDCPP_GCCCORE_VERSION}/lib64/libstdc++.so.6"
    RUNTIME_LIBGCC_SOURCE="/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/GCCcore/${RUNTIME_LIBSTDCPP_GCCCORE_VERSION}/lib64/libgcc_s.so.1"

    if [ ! -d "$RUNTIME_ROOT" ]; then
        mkdir -p "$RUNTIME_ROOT" || { echo "ERROR: failed to create runtime root '$RUNTIME_ROOT'" >&2; return 1; }
    fi
    if [ ! -w "$RUNTIME_ROOT" ]; then
        echo "ERROR: runtime root '$RUNTIME_ROOT' is not writable" >&2
        return 1
    fi
    if [ "$CREATE_RUNTIME_TARS" = "1" ]; then
        mkdir -p "$RUNTIME_TAR_DIR" || { echo "ERROR: failed to create runtime tar dir '$RUNTIME_TAR_DIR'" >&2; return 1; }
    fi

    echo "Using SmartSim runtime root: $RUNTIME_ROOT"
    echo "Using SmartSim runtime tar source: $RUNTIME_TAR_SOURCE_DIR"

if [ "$CREATE_LIBTORCH_SYMLINK" = "1" ] && [ -n "$EXTERN_LIBTORCH_ROOT" ]; then
    if [ ! -L "$LIBTORCH_DIR" ]; then
        if [ -d "$LIBTORCH_DIR" ]; then
            if [ "$FORCE_LIBTORCH_SYMLINK" = "1" ]; then
                echo "Replacing existing '${LIBTORCH_DIR}' directory with symlink."
                rm -rf "$LIBTORCH_DIR"
                ln -snf "$EXTERN_LIBTORCH_ROOT" "$LIBTORCH_DIR" 2>/dev/null || true
            else
                echo "Keeping existing '${LIBTORCH_DIR}' directory (not replacing with symlink)."
            fi
        else
            ln -snf "$EXTERN_LIBTORCH_ROOT" "$LIBTORCH_DIR" 2>/dev/null || true
        fi
    fi
fi

libtorch_ready=false
if [ -d "$LIBTORCH_DIR" ]; then
    if [ -f "$LIBTORCH_DIR/lib/libtorch.so" ] && [ -f "$LIBTORCH_DIR/lib/libc10.so" ]; then
        if [ -f "$LIBTORCH_DIR/build-version" ]; then
            installed_ver="$(cat "$LIBTORCH_DIR/build-version" | tr -d '[:space:]')"
            if [[ "$installed_ver" == "${LIBTORCH_VERSION}"* ]]; then
                libtorch_ready=true
            else
                echo "libtorch version mismatch in $LIBTORCH_DIR (found $installed_ver, expected ${LIBTORCH_VERSION})."
            fi
        else
            libtorch_ready=true
        fi
    fi
fi

if [ "$libtorch_ready" = false ]; then
    echo "libtorch not found or incomplete in $LIBTORCH_DIR. Downloading..."
    # If libtorch dir is a dangling symlink, remove it so we can create a real directory.
    if [ -L "$LIBTORCH_DIR" ] && [ ! -e "$LIBTORCH_DIR" ]; then
        echo "Removing dangling symlink: $LIBTORCH_DIR"
        rm -f "$LIBTORCH_DIR"
    fi
    tmp_dir="$(mktemp -d "${TMPDIR}/libtorch.XXXXXX" 2>/dev/null || mktemp -d)"
    libtorch_zip="libtorch-cxx11-abi-shared-with-deps-${LIBTORCH_VERSION}%2B${LIBTORCH_ARCH}.zip"
    libtorch_url="https://download.pytorch.org/libtorch/${LIBTORCH_ARCH}/${libtorch_zip}"
    local_zip="libtorch.zip"
    (cd "$tmp_dir" && wget -O "$local_zip" "$libtorch_url" && unzip "$local_zip")
    if [ -d "$tmp_dir/libtorch" ]; then
        if [ -L "$LIBTORCH_DIR" ]; then
            rm -f "$LIBTORCH_DIR"
        else
            rm -rf "$LIBTORCH_DIR"
        fi
        if mv "$tmp_dir/libtorch" "$LIBTORCH_DIR"; then
            echo "libtorch installed to $LIBTORCH_DIR"
        else
            echo "Failed to move libtorch into $LIBTORCH_DIR"
            rm -rf "$tmp_dir"
            return 1
        fi
    else
        echo "Failed to unpack libtorch from $libtorch_url"
        rm -rf "$tmp_dir"
        return 1
    fi
    rm -rf "$tmp_dir"
else
    echo "libtorch found in $LIBTORCH_DIR"
fi

# options: cpu,rocm-64,cuda-11,cuda-12
devices="cpu cuda-12"

# Optional override: source ./install.sh cuda-12
# If provided, install only for the requested device(s).
if [ -n "${1:-}" ]; then
    devices="$1"
    echo "Overriding devices via argument: $devices"
fi

# options: torch tensorflow onnxruntime
backends="torch tensorflow onnxruntime"

CHANGED_RUNTIME_DEVICES=""

for device in $devices; do

    echo ""
    echo "=== Installing SmartSim for device: $device ==="

    # See smart build --help for all options

    # TODO: if cuda-12 is selected, we want to disable torch installation by smartsim, and instead install it using pip3 directly so we can omit the uninstall of pytorch-cu121 which is not perfectly compatible with CUDA 12.4 (and neither 12.3).

    all_backends="torch onnxruntime tensorflow"
    backend_opts=""
    for backend in $all_backends; do
        if echo "$backends" | grep -qw "$backend"; then
            echo "Including backend: $backend"
        else
            echo "Excluding backend: $backend"
            backend_opts="$backend_opts --skip-$backend"
        fi
#        if [ "$device" = "cuda-12" ] && [ "$backend" = "torch" ]; then
#            echo "Excluding torch backend for device $device to avoid CUDA 12.4 compatibility issues with PyTorch. We will install it separately using pip after the smartsim build."
#            backend_opts="$backend_opts --skip-torch"
#        fi
    done

    # Force GCC for Redis build to avoid Clang linker plugin issues
    export CC=gcc
    export CXX=g++
    export LD=ld
    
    smartsim_build_cmd="smart build --device $device$backend_opts"

    echo "SmartSim build command: $smartsim_build_cmd"

    python_env="$RUNTIME_ROOT/smartsim_$device"

    echo "Install location: $python_env"

    base_dir="${SCRIPT_DIR}/"

    echo "Base directory for SmartSim installation: $base_dir"

    env_created=false
    runtime_changed=false
    if [ "$FORCE_INSTALL" = "1" ]; then
        runtime_changed=true
    fi

    if [ ! -d "$python_env" ] || ! _cmi_runtime_ready "$python_env" "$device"; then
        if _cmi_find_runtime_tar "$device" >/dev/null 2>&1; then
            _cmi_prepare_runtime_from_tar "${device}" "${python_env}" || {
                echo "ERROR: failed to prepare runtime for '${device}' from tar" >&2
                return 1
            }
        fi
    fi

    if [ ! -d "$python_env" ]; then
        echo "Creating Python virtual environment at $python_env"
        python -m venv "$python_env" || { echo "ERROR: failed to create virtual environment at $python_env" >&2; return 1; }
        env_created=true
        runtime_changed=true
    else
        echo "Python virtual environment already exists at $python_env"
    fi

    # Check if virtual environment is already activated and it's the correct one
    if [ -z "${VIRTUAL_ENV:-}" ] || [ "$(realpath "${VIRTUAL_ENV:-}")" != "$(realpath "$python_env")" ]; then
        # Check if device is the last in the list, only activate virtual environment if it's the last device to avoid activating multiple virtual environments in the same shell session
        if [ "$device" = "${devices##* }" ] || [ "$env_created" = true ]; then
            echo "Activating Python virtual environment for device: $device"
            export VIRTUAL_ENV="$(realpath "$python_env")"
            export PATH="${VIRTUAL_ENV}/bin:${PATH}"
            unset PYTHONHOME
        else
            echo "Not activating virtual environment for device: $device to avoid pointless long loading times. Please activate it manually if you want to use it."
            continue
        fi
    else
        echo "Python virtual environment is already activated. (VIRTUAL_ENV=$VIRTUAL_ENV)"
    fi

    if [ "$env_created" != true ] && [ "$runtime_changed" != true ] && _cmi_runtime_ready "$python_env" "$device"; then
        echo "Prepared SmartSim runtime is ready for device: $device"
        continue
    fi

    # Check if smartsim is already installed
    if python -c "import smartsim" >/dev/null 2>&1; then
        echo "smartsim is already installed in the virtual environment."
    else
        # Installing smartsim python package
        echo "Installing smartsim python package..."
        pip install smartsim || { echo "ERROR: failed to install smartsim" >&2; return 1; }
        runtime_changed=true
    fi

    echo "Checking SmartSim build status..."

    install_full=false

    output=$(smart info 2>/dev/null)
    install_status=$?

    if [ "$install_status" -ne 0 ]; then
        echo "command failed"
        install_full=true
    else
        echo "command succeeded"

        if echo "$output" | grep -q "Installed.*REDIS"; then
            echo "SmartSim' redis is already built and available."
        else
            echo "SmartSim is missing redis."
            install_full=true
        fi
        
        if echo "$output" | grep -q "Tensorflow.*True"; then
            echo "SmartSim' has TensorFlow support."
        elif echo "$output" | grep -q "Torch.*True"; then
            echo "SmartSim' has Torch support."
        elif echo "$output" | grep -q "ONNX.*True"; then
            echo "SmartSim' has ONNXRuntime support."
        else
            echo "SmartSim is missing a ml backend."
            install_full=true
        fi
    fi

    if [ "$install_full" = true ]; then
        echo "Cleaning previous SmartSim build..."
        #smart clean
        echo "Building full SmartSim installation"
        $smartsim_build_cmd
        runtime_changed=true

        # Verify the build
        echo "Verifying SmartSim build..."
        smart validate        

        echo "Final SmartSim installation info:"

        smart info

        if [ "$device" = "cuda-12" ]; then
            echo "Running custom command for device $device..."
            echo "Installing PyTorch for CUDA 12.4..."
            pip uninstall torch torchvision torchaudio -y && \
            pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124 && \
            echo "PyTorch installation for CUDA 12.4 complete." && \
            smart info
            runtime_changed=true
        elif [ "$device" = "cpu" ]; then
            echo "No custom command defined for device $device. Skipping."
        else
            echo "No custom command defined for device $device. Skipping."
        fi
    else
        echo "SmartSim is already fully built with all backends."
    fi


    if [ "$env_created" = true ] || [ "$runtime_changed" = true ]; then
        pip install -r "${SCRIPT_DIR}/requirements.txt" || { echo "ERROR: failed to install requirements" >&2; return 1; }

        runtime_lib_dir="$python_env/runtime_libs"
        mkdir -p "$runtime_lib_dir"
        if [ -f "$RUNTIME_LIBSTDCPP_SOURCE" ]; then
            if strings "$RUNTIME_LIBSTDCPP_SOURCE" 2>/dev/null | grep -q GLIBCXX_3.4.32; then
                :
            else
                echo "Warning: bundled runtime libstdc++ does not report GLIBCXX_3.4.32 (source: $RUNTIME_LIBSTDCPP_SOURCE)"
            fi
            if [ ! -f "$runtime_lib_dir/libstdc++.so.6" ] || ! cmp -s "$RUNTIME_LIBSTDCPP_SOURCE" "$runtime_lib_dir/libstdc++.so.6"; then
                cp -f "$RUNTIME_LIBSTDCPP_SOURCE" "$runtime_lib_dir/libstdc++.so.6"
                echo "Bundled runtime libstdc++ from GCCcore/${RUNTIME_LIBSTDCPP_GCCCORE_VERSION} into $runtime_lib_dir"
                runtime_changed=true
            else
                echo "Runtime libstdc++ already up-to-date in $runtime_lib_dir"
            fi
        else
            echo "Warning: compatible runtime libstdc++ source not found at $RUNTIME_LIBSTDCPP_SOURCE"
        fi
        if [ -f "$RUNTIME_LIBGCC_SOURCE" ]; then
            if [ ! -f "$runtime_lib_dir/libgcc_s.so.1" ] || ! cmp -s "$RUNTIME_LIBGCC_SOURCE" "$runtime_lib_dir/libgcc_s.so.1"; then
                cp -f "$RUNTIME_LIBGCC_SOURCE" "$runtime_lib_dir/libgcc_s.so.1"
                echo "Bundled runtime libgcc_s from GCCcore/${RUNTIME_LIBSTDCPP_GCCCORE_VERSION} into $runtime_lib_dir"
                runtime_changed=true
            fi
        fi
    else
        echo "Runtime requirements and libs already prepared in $python_env"
    fi

    if [ "$runtime_changed" = true ]; then
        CHANGED_RUNTIME_DEVICES="$CHANGED_RUNTIME_DEVICES $device"
    fi

done

if [ "$CREATE_RUNTIME_TARS" = "1" ]; then
    echo ""
    echo "--- Creating SmartSim runtime tar bundles ---"
    for device in $devices; do
        runtime_dir="$RUNTIME_ROOT/smartsim_$device"
        runtime_tar="$RUNTIME_TAR_DIR/smartsim_$device.tar"
        if [ -d "$runtime_dir" ]; then
            rebuild_tar=0
            if [ "$FORCE_RUNTIME_TAR_REBUILD" = "1" ]; then
                rebuild_tar=1
                echo "Forcing tar rebuild for device '$device' via SMARTSIM_FORCE_RUNTIME_TAR_REBUILD=1"
            elif [ ! -f "$runtime_tar" ]; then
                rebuild_tar=1
                echo "Creating missing runtime tar: $runtime_tar"
            elif echo " $CHANGED_RUNTIME_DEVICES " | grep -qw "$device"; then
                rebuild_tar=1
                echo "Runtime for '$device' changed during this run; rebuilding: $runtime_tar"
            elif [ "$VERIFY_RUNTIME_TAR_FRESHNESS" = "1" ] && find "$runtime_dir" -type f -newer "$runtime_tar" -print -quit | grep -q .; then
                rebuild_tar=1
                echo "Runtime changed since last tar (freshness scan enabled); rebuilding: $runtime_tar"
            fi

            if [ "$rebuild_tar" = "1" ]; then
                echo "Packing $runtime_dir -> $runtime_tar"
                tar -cf "$runtime_tar" -C "$RUNTIME_ROOT" "smartsim_$device"
            else
                echo "Runtime tar is up-to-date; skipping: $runtime_tar"
            fi
        else
            echo "Skipping tar for device '$device' (runtime dir missing: $runtime_dir)"
        fi
    done
fi

echo "Installation of the smartsim 'backend' complete. This includes the SmartRedis Python client. The Fortran/C/C++ clients can be built from source as needed."

echo ""

echo "--- Installing SmartRedis C/C++ client ---"

# This entails multiple bugfixes that have been merged into develop but that for some reason
# have not resulted in a new tagged release.
# Official Repo:
#smartsim_repo="https://github.com/CrayLabs/SmartRedis.git"
#smartsim_branch="develop"
#smartsim_commit="552d05b3a59bdd79fc119c25eb75126ebba41b14"

# My fork
smartsim_repo="https://github.com/chrisb09/SmartRedis.git"
smartsim_branch="develop"
smartsim_commit="a5e235564f5d3912eec9541ea3ebce9dd42eccf7"

compile=false

if [ -d "${SMARTREDIS_DIR}" ]; then
    echo "SmartRedis directory already exists (${SMARTREDIS_DIR}). Skipping clone."

    current_commit=$(git -C "${SMARTREDIS_DIR}" rev-parse HEAD 2>/dev/null || true)
    if [ "$current_commit" = "$smartsim_commit" ]; then
        echo "Already at the expected commit: $current_commit"
    else
        echo "Current commit is ${current_commit:-unknown}, expected $smartsim_commit. Checking out the expected commit..."
        git -C "${SMARTREDIS_DIR}" checkout --detach "${smartsim_commit}" || { echo "Failed to checkout SmartRedis commit $smartsim_commit. Please check the SmartRedis directory." >&2; return 1; }
        compile=true
    fi
else
    echo "Cloning SmartRedis repository (${smartsim_branch} branch, commit ${smartsim_commit})..."

    git clone "${smartsim_repo}" "${SMARTREDIS_DIR}" || { echo "Failed to clone SmartRedis." >&2; return 1; }
    git -C "${SMARTREDIS_DIR}" checkout --detach "${smartsim_commit}" || { echo "Failed to checkout SmartRedis commit $smartsim_commit." >&2; return 1; }
    compile=true
fi

installed_lib="${SMARTREDIS_DIR}/install/lib64/libsmartredis.so"
smartredis_install_dir="${SMARTREDIS_DIR}/install"
if [ -L "$smartredis_install_dir" ]; then
    echo "Removing legacy SmartRedis install symlink: $(readlink "$smartredis_install_dir")"
    rm -f "$smartredis_install_dir" || { echo "ERROR: failed to remove legacy SmartRedis install symlink" >&2; return 1; }
    compile=true
fi
if [ ! -f "$installed_lib" ]; then
    echo "SmartRedis installed library is missing. A rebuild is required."
    compile=true
elif find "${SMARTREDIS_DIR}/include" "${SMARTREDIS_DIR}/src" "${SMARTREDIS_DIR}/CMakeLists.txt" -newer "$installed_lib" -print -quit | grep -q .; then
    echo "SmartRedis installed library is older than the source tree. A rebuild is required."
    compile=true
fi

if [ "$compile" = true ]; then

# Debug: Print current environment and compiler info
    echo ""
    echo "=== SmartRedis Build Environment ==="
    echo "Current GCC version:"
    gcc --version | head -n 1
    echo "CC=$CC"
    echo "CXX=$CXX"
    echo "LD=$LD"
    echo "Loaded modules:"
    module -t list 
    echo "=================================="
    echo ""

    make -C "${SMARTREDIS_DIR}" lib -j 4 || { echo "ERROR: SmartRedis build failed" >&2; return 1; }
fi


export smartredis_DIR=${SMARTREDIS_DIR}/cmake

echo "Current directory: $(pwd)"

. "${SCRIPT_DIR}/env.sh" || return 1

#mkdir -p build && \
#cd build && \
#cmake .. -DCMAKE_INSTALL_PREFIX="${base_dir}/SmartRedis/install" -DBUILD_FORTRAN=OFF #-DBUILD_PYTHON=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DPEDANTIC=OFF #-DRETAIN_RPATH=ON && \
#make -j 4 && \
#make install

    return 0
}

_cmi_rc=0
_cmi_install_main "$@" || _cmi_rc=$?
cd -- "${_CMI_CALLER_PWD}" 2>/dev/null || true
if [ "${_CMI_SOURCED:-0}" = "1" ]; then
    return "${_cmi_rc}"
fi
exit "${_cmi_rc}"
