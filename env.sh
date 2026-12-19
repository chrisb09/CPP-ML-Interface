_cmi_env_main() {
    if [ -n "${ZSH_VERSION:-}" ]; then
        setopt localoptions nullglob
        eval '_cmi_env_path="${(%):-%x}"'
    else
        _cmi_env_path="${BASH_SOURCE[0]:-$0}"
    fi
    SCRIPT_DIR="$(cd -- "$(dirname -- "${_cmi_env_path}")" && pwd -P)"

    export smartredis_DIR="${SCRIPT_DIR}/extern/SmartRedis/cmake"
    export smartredis_INCLUDE_DIR="${SCRIPT_DIR}/extern/SmartRedis/include"

    for _runtime_libs_dir in "${SCRIPT_DIR}/extern/python"/smartsim_*/runtime_libs; do
        if [ -d "$_runtime_libs_dir" ]; then
            case ":${LD_LIBRARY_PATH:-}:" in
                *":${_runtime_libs_dir}:"*) ;;
                *) export LD_LIBRARY_PATH="${_runtime_libs_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
            esac
        fi
    done
    unset _runtime_libs_dir _cmi_env_path
}

_cmi_env_main
unset -f _cmi_env_main