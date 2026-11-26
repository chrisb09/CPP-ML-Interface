# CMI CIAO adapter: drop-in replacement for the Fortran-ML-Interface
# (FMI) ml_coupling layer of the CIAO solver (see README.md).
#
# Dual-mode project:
#   standalone : cmake -S cmi/integrations/ciao -B <build> -DCMI_BUILD_DIR=cmi/BUILD-providers
#   subproject : CIAO's build add_subdirectory()s this directory and compiles
#                the adapter itself ("CIAO includes CMI"); only the CMI core
#                library is prebuilt (by scripts/build_cmi.sh in the workspace).
#
# The provider selection (WITH_AIX / WITH_SMARTSIM / WITH_PHYDLL) is read
# from the CMI core build's CMakeCache.txt, so this adapter can never drift
# from the core library it links.

cmake_minimum_required(VERSION 3.10)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(CmiCiao VERSION 1.0 LANGUAGES Fortran C CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
endif()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
set(CMI_BUILD_DIR "" CACHE PATH "CMI build directory (libcpp_ml_interface_library.so + CMakeCache.txt)")
if(NOT CMI_BUILD_DIR)
    message(FATAL_ERROR "CMI_BUILD_DIR must point at a configured CMI build (e.g. cmi/BUILD-providers)")
endif()
if(NOT EXISTS "${CMI_BUILD_DIR}/CMakeCache.txt")
    message(FATAL_ERROR "not a CMI build directory: ${CMI_BUILD_DIR}")
endif()

file(STRINGS "${CMI_BUILD_DIR}/CMakeCache.txt" _cmi_cache_lines)
foreach(_line IN LISTS _cmi_cache_lines)
    if(_line MATCHES "^([A-Za-z0-9_]+):[A-Za-z]+=(.*)$")
        set("_cmi_${CMAKE_MATCH_1}" "${CMAKE_MATCH_2}")
    endif()
endforeach()

function(_cmi_cache_bool out name)
    if("${_cmi_${name}}" STREQUAL "ON")
        set(${out} ON PARENT_SCOPE)
    else()
        set(${out} OFF PARENT_SCOPE)
    endif()
endfunction()
_cmi_cache_bool(CMI_HAS_AIX WITH_AIX)
_cmi_cache_bool(CMI_HAS_SMARTSIM WITH_SMARTSIM)
_cmi_cache_bool(CMI_HAS_PHYDLL WITH_PHYDLL)
message(STATUS "CMI core build: ${CMI_BUILD_DIR} (AIX=${CMI_HAS_AIX} SmartSim=${CMI_HAS_SMARTSIM} PhyDLL=${CMI_HAS_PHYDLL})")

set(CMI_SOURCE_DIR "${_cmi_CMAKE_HOME_DIRECTORY}" CACHE PATH "CMI source directory (include/ with the provider headers)")
if(NOT EXISTS "${CMI_SOURCE_DIR}/include")
    message(FATAL_ERROR "CMI source directory not found or has no include/: ${CMI_SOURCE_DIR}")
endif()

# Provider prefixes. Defaults point at the workspace-materialized copies
# (scripts/bootstrap_env.sh); every value can be overridden.
set(CMI_CIAO_AIX_PREFIX "${CMI_SOURCE_DIR}/../env/extern/AIxeleratorService/INSTALL"
    CACHE PATH "AIxeleratorService install prefix (lib/libAIxeleratorService.so)")
set(CMI_CIAO_SMARTREDIS_PREFIX "${CMI_SOURCE_DIR}/../env/extern/SmartRedis/install"
    CACHE PATH "SmartRedis install prefix (lib64/libsmartredis.so)")
set(CMI_CIAO_PHYDLL_PREFIX "${CMI_SOURCE_DIR}/../env/extern/phydll/build"
    CACHE PATH "PhyDLL build prefix (lib/libphydll.so)")

# The shim is C++; host projects (CIAO) may only enable Fortran and C.
get_property(_cmi_ciao_langs GLOBAL PROPERTY ENABLED_LANGUAGES)
if(NOT "CXX" IN_LIST _cmi_ciao_langs)
    enable_language(CXX)
endif()

find_package(MPI REQUIRED COMPONENTS Fortran CXX)
find_library(CMI_CORE_LIB NAMES cpp_ml_interface_library
             PATHS "${CMI_BUILD_DIR}" NO_DEFAULT_PATH)
if(NOT CMI_CORE_LIB)
    message(FATAL_ERROR "libcpp_ml_interface_library.so not found in ${CMI_BUILD_DIR}")
endif()

# ---------------------------------------------------------------------------
# The adapter library
# ---------------------------------------------------------------------------
set(CIAO_INTEGRATION_MODULE_DIR "${CMAKE_CURRENT_BINARY_DIR}/mod")

add_library(cmi_ciao SHARED
    cmi_ciao_strategy.cpp
    fortran/ml_coupling_strategy.F90
    fortran/ml_coupling_strategy_cmi.F90
    fortran/ml_coupling.F90
    fortran/ml_coupling_turbulence.F90
    fortran/ml_coupling_combustion.F90
)
# Historical target name used by CIAO's per-source CMakeLists.
add_library(mlCouplingLib ALIAS cmi_ciao)

set_target_properties(cmi_ciao PROPERTIES
    Fortran_MODULE_DIRECTORY "${CIAO_INTEGRATION_MODULE_DIR}"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
)

# The inherited FMI sources contain lines beyond the 132-column Fortran
# limit (Intel ifort accepted them).
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(cmi_ciao PRIVATE $<$<COMPILE_LANGUAGE:Fortran>:-ffree-line-length-none>)
endif()

# Shim: provider headers + the provider selection matching the CMI core.
target_include_directories(cmi_ciao PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMI_SOURCE_DIR}/include"
    "${CMI_CIAO_AIX_PREFIX}/include"
    "${CMI_CIAO_SMARTREDIS_PREFIX}/include"
    "${CMI_CIAO_PHYDLL_PREFIX}/include"
)
if(CMI_HAS_AIX)
    target_compile_definitions(cmi_ciao PRIVATE WITH_AIX)
endif()
if(CMI_HAS_SMARTSIM)
    target_compile_definitions(cmi_ciao PRIVATE WITH_SMARTSIM)
endif()
if(CMI_HAS_PHYDLL)
    target_compile_definitions(cmi_ciao PRIVATE WITH_PHYDLL)
endif()

# Consumers (CIAO's arts/thermofluid/library targets) compile against the
# Fortran modules.
target_include_directories(cmi_ciao INTERFACE
    $<BUILD_INTERFACE:${CIAO_INTEGRATION_MODULE_DIR}>
)

target_link_libraries(cmi_ciao PUBLIC
    MPI::MPI_Fortran
    MPI::MPI_CXX
    "${CMI_CORE_LIB}"
)

# Explicit provider libraries (the same set the CMI core links), so the
# adapter's template instantiations resolve without relying on the core's
# RUNPATH during static linking.
set(_cmi_ciao_rpath_links "")
if(CMI_HAS_SMARTSIM)
    find_library(CMI_CIAO_SMARTREDIS_LIB NAMES smartredis
                 PATHS "${CMI_CIAO_SMARTREDIS_PREFIX}/lib64" NO_DEFAULT_PATH)
    target_link_libraries(cmi_ciao PUBLIC "${CMI_CIAO_SMARTREDIS_LIB}")
    list(APPEND _cmi_ciao_rpath_links "${CMI_CIAO_SMARTREDIS_PREFIX}/lib64")
endif()
if(CMI_HAS_AIX)
    find_library(CMI_CIAO_AIX_LIB NAMES AIxeleratorService
                 PATHS "${CMI_CIAO_AIX_PREFIX}/lib" NO_DEFAULT_PATH)
    target_link_libraries(cmi_ciao PUBLIC "${CMI_CIAO_AIX_LIB}")
    list(APPEND _cmi_ciao_rpath_links "${CMI_CIAO_AIX_PREFIX}/lib")
endif()
if(CMI_HAS_PHYDLL)
    find_library(CMI_CIAO_PHYDLL_LIB NAMES phydll
                 PATHS "${CMI_CIAO_PHYDLL_PREFIX}/lib" NO_DEFAULT_PATH)
    target_link_libraries(cmi_ciao PUBLIC "${CMI_CIAO_PHYDLL_LIB}")
    list(APPEND _cmi_ciao_rpath_links "${CMI_CIAO_PHYDLL_PREFIX}/lib")
endif()

# Let the linker chase the providers' own dependencies (e.g. the AIx
# library's bundled libtorch) without embedding new rpaths.
set(_rpath_link_flags "")
foreach(_dir IN LISTS _cmi_ciao_rpath_links)
    list(APPEND _rpath_link_flags "-Wl,-rpath-link,${_dir}")
endforeach()
if(_rpath_link_flags)
    target_link_options(cmi_ciao PRIVATE ${_rpath_link_flags})
endif()
