cmake_minimum_required(VERSION 3.10)

# Prevent CUDA stubs from being added to the RUNPATH/RPATH of binaries compiled on CPU login nodes
list(APPEND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES
  "/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.4.0/lib/stubs"
  "/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.4.0/targets/x86_64-linux/lib/stubs"
)
list(APPEND CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES
  "/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.4.0/lib/stubs"
  "/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.4.0/targets/x86_64-linux/lib/stubs"
)

# Honor <Package>_ROOT variables like CUDA_ROOT.
cmake_policy(SET CMP0074 NEW)

project(PhyDLLDlClient LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CPP_MODULE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(TORCH_VERSION "2.4.0" CACHE STRING "Required libtorch version for the DL client")

option(PHYDLL_DL_WITH_TORCH "Build DL client with libtorch" ON)
option(PHYDLL_DL_WITH_TENSORFLOW "Build DL client with the TensorFlow C API" OFF)
option(WITH_SCOREP "Enable Score-P instrumentation for the PhyDLL DL client" OFF)
set(LIBTORCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../extern/libtorch" CACHE PATH "Path to libtorch root (contains share/cmake/Torch)")
set(LIBTENSORFLOW_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../extern/libtensorflow" CACHE PATH "Path to the TensorFlow C API root (contains include/ and lib/libtensorflow.so)")

if(NOT PHYDLL_BUILD_DIR)
    set(PHYDLL_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../extern/phydll/build" CACHE PATH "PhyDLL build prefix")
endif()

add_library(phydll_dl_runtime SHARED
    phydll_dl_runtime.cpp
)

target_include_directories(phydll_dl_runtime PRIVATE ${PHYDLL_BUILD_DIR}/include)
target_link_directories(phydll_dl_runtime PRIVATE ${PHYDLL_BUILD_DIR}/lib)
target_link_libraries(phydll_dl_runtime PRIVATE phydll)

add_executable(phydll_dl_client dl_client.cpp)
target_compile_options(phydll_dl_client PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-frtti>)


target_include_directories(phydll_dl_client PRIVATE ${PHYDLL_BUILD_DIR}/include)
target_link_directories(phydll_dl_client PRIVATE ${PHYDLL_BUILD_DIR}/lib)
target_link_libraries(phydll_dl_client PRIVATE phydll phydll_dl_runtime)

if(PHYDLL_DL_WITH_TORCH)
    if(LIBTORCH_DIR AND EXISTS "${LIBTORCH_DIR}/share/cmake/Torch/TorchConfig.cmake")
        list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}")
    endif()
    find_package(Torch ${TORCH_VERSION} EXACT QUIET)
    if(Torch_FOUND)
        target_link_libraries(phydll_dl_client PRIVATE ${TORCH_LIBRARIES})
        target_compile_definitions(phydll_dl_client PRIVATE PHYDLL_DL_USE_TORCH)
        message(STATUS "Torch found; building DL client with libtorch.")
    else()
        message(WARNING "Torch not found; building DL client without libtorch.")
    endif()
endif()

if(PHYDLL_DL_WITH_TENSORFLOW)
    if(EXISTS "${LIBTENSORFLOW_DIR}/include/tensorflow/c/c_api.h" AND
       EXISTS "${LIBTENSORFLOW_DIR}/lib/libtensorflow.so")
        target_include_directories(phydll_dl_client PRIVATE "${LIBTENSORFLOW_DIR}/include")
        target_link_directories(phydll_dl_client PRIVATE "${LIBTENSORFLOW_DIR}/lib")
        target_link_libraries(phydll_dl_client PRIVATE tensorflow)
        target_compile_definitions(phydll_dl_client PRIVATE PHYDLL_DL_USE_TENSORFLOW)
        message(STATUS "TensorFlow C API found at ${LIBTENSORFLOW_DIR}; building DL client with TF support.")
    else()
        message(WARNING "TensorFlow C API not found under ${LIBTENSORFLOW_DIR}; building DL client without TF.")
    endif()
endif()

find_package(MPI QUIET)

if(MPI_FOUND)
    target_link_libraries(phydll_dl_client PRIVATE MPI::MPI_CXX)
    target_link_libraries(phydll_dl_runtime PRIVATE MPI::MPI_CXX)
endif()

# MPMD regression harness: 2 solver ranks + 1 DL rank. Header-only: the PhyDLL
# provider and MLCouplingData are template headers, so no CPP-ML-Interface
# shared library is required. This keeps the target buildable when dl_clients is
# configured standalone (as the module_test matrix does).
add_executable(phydll_phy_test
    ../test/phydll_phy_test.cpp
)

target_include_directories(phydll_phy_test PRIVATE
    ${CPP_MODULE_DIR}/include
    ${PHYDLL_BUILD_DIR}/include
)
target_link_directories(phydll_phy_test PRIVATE
    ${PHYDLL_BUILD_DIR}/lib
)
target_link_libraries(phydll_phy_test PRIVATE phydll MPI::MPI_CXX)
target_compile_definitions(phydll_phy_test PRIVATE WITH_PHYDLL MPI_FOUND)
set(PHYDLL_TEST_REGISTRY_DIR "" CACHE PATH "Directory containing isolated generated phydll_test_registry.hpp")
if(PHYDLL_TEST_REGISTRY_DIR)
    target_include_directories(phydll_phy_test PRIVATE ${PHYDLL_TEST_REGISTRY_DIR})
    target_compile_definitions(phydll_phy_test PRIVATE PHYDLL_TEST_REGISTRY)
endif()
set(PHYDLL_TEST_CONFIG_DIR "" CACHE PATH "Directory containing isolated generated_registry.hpp for full TOML tests")
set(PHYDLL_TEST_TOML_INCLUDE_DIR "" CACHE PATH "toml++ include directory for full TOML tests")
if(PHYDLL_TEST_CONFIG_DIR)
    target_include_directories(phydll_phy_test PRIVATE ${PHYDLL_TEST_CONFIG_DIR} ${PHYDLL_TEST_TOML_INCLUDE_DIR})
    target_compile_definitions(phydll_phy_test PRIVATE PHYDLL_TEST_CONFIG)
endif()

option(PHYDLL_TEST_FAULT_CLIENT "Build test-only readiness token fault injector" OFF)
if(PHYDLL_TEST_FAULT_CLIENT)
    add_executable(phydll_dl_fault_client
        dl_client.cpp ../test/phydll_mpmd/readiness_fault.cpp)
    target_include_directories(phydll_dl_fault_client PRIVATE ${PHYDLL_BUILD_DIR}/include)
    target_link_directories(phydll_dl_fault_client PRIVATE ${PHYDLL_BUILD_DIR}/lib)
    target_link_libraries(phydll_dl_fault_client PRIVATE phydll phydll_dl_runtime MPI::MPI_CXX)
endif()

if(WITH_SCOREP)
    # The helper supplies instrumentation and executable initialization itself.
    # Combining it with a Score-P compiler or launcher duplicates that work.
    foreach(_scorep_driver "${CMAKE_C_COMPILER}" "${CMAKE_CXX_COMPILER}"
                           "${CMAKE_C_COMPILER_LAUNCHER}" "${CMAKE_CXX_COMPILER_LAUNCHER}")
        if(_scorep_driver MATCHES "(^|[/; ])scorep([-/; ]|$)")
            message(FATAL_ERROR "WITH_SCOREP requires uninstrumented C and C++ compilers and launchers; do not use Score-P wrappers with scorep_instrument_target.")
        endif()
    endforeach()
    list(APPEND CMAKE_MODULE_PATH "${CPP_MODULE_DIR}/extern/AIxeleratorService/cmake")
    find_package(Scorep REQUIRED)
    set(CPPML_SCOREP_MPP "mpi" CACHE STRING "Score-P MPP subsystem for client targets")
    foreach(_scorep_target phydll_dl_runtime phydll_dl_client phydll_phy_test phydll_dl_fault_client)
        if(TARGET ${_scorep_target})
            scorep_instrument_target(${_scorep_target} COMPILER ON USER ON MPP "${CPPML_SCOREP_MPP}")
            target_compile_definitions(${_scorep_target} PRIVATE USE_SCOREP)
        endif()
    endforeach()
endif()
