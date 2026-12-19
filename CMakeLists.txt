# Basic Defitions and Version(s)
cmake_minimum_required(VERSION 3.10)
project(HPC_Registry_Project)

# Set C++ standard to C++17
set(CMAKE_CXX_STANDARD 17)

include(CTest)

# Options
option(CPPML_RUN_REGISTRY_TESTS "Run Python registry parser unittests during build" OFF)
option(CPPML_DISABLE_REGISTRY_GEN "Disable registry generation (use externally generated registry)" OFF)

option(WITH_SMARTSIM "Enable SmartSim provider (requires SmartSim dependencies)" ON)
option(WITH_AIX "Enable AIXelerator provider (requires AIXelerator dependencies)" ON)
option(AIX_USE_PREBUILT "Link against a prebuilt AIxelerator library instead of building from source" ON)
option(WITH_PHYDLL "Enable using phyDLL for physics coupling (requires phyDLL dependencies)" OFF)

option(WITH_TORCH "Enable Torch support in AIxelerator (only applies if building AIxelerator from source or using a prebuilt with Torch support)" ON)
option(WITH_TENSORFLOW "Enable TensorFlow support in AIxelerator (only applies if building AIxelerator from source or using a prebuilt with TF support)" OFF)
option(WITH_ONNX "Enable ONNX support in AIxelerator (only applies if building AIxelerator from source or using a prebuilt with ONNX support)" OFF)
option(FORCE_AIX_REBUILD "Force rebuilding AIxelerator from source even if a prebuilt library is found (only applies if AIX_USE_PREBUILT is ON)" OFF)
option(WITH_SCOREP "Enable Score-P manual instrumentation" OFF)
option(WITH_FORTRAN "Build Fortran API bindings" ON)
set(CPPML_SCOREP_MPP "mpi" CACHE STRING "Score-P MPP subsystem for CMI targets")
set(AIX_SCOREP_MPP "none" CACHE STRING "Score-P MPP subsystem for AIxelerator")

# Set Variables
set(EXECUTABLE_NAME "cpp_ml_interface_executable")
set(LIBRARY_NAME "cpp_ml_interface_library")
set(SMARTREDIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/SmartRedis" CACHE PATH "SmartRedis prefix (must contain install/)")
set(AIXELERATOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/AIxeleratorService" CACHE PATH "AIxeleratorService directory")
set(AIXELERATOR_PREBUILT_INSTALL_PREFIX "${AIXELERATOR_DIR}/INSTALL-SCOREP" CACHE PATH "Install prefix used for prebuilt AIxelerator")
set(AIXELERATOR_PREBUILT_LIB_DIR "${AIXELERATOR_PREBUILT_INSTALL_PREFIX}/lib" CACHE PATH "Library directory containing prebuilt AIxelerator .so")
set(AIXELERATOR_PREBUILT_BUILD_DIR "${CMAKE_BINARY_DIR}/aixelerator-prebuilt-build" CACHE PATH "AIxelerator bootstrap build directory")
set(AIXELERATOR_CMAKE_ARGS "-DWITH_TORCH=ON" CACHE STRING "Additional CMake args used when auto-building prebuilt AIxelerator")
set(TORCH_VERSION "2.4.0" CACHE STRING "PyTorch/LibTorch version")
set(LIBTORCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/libtorch" CACHE PATH "Path to libtorch directory")
set(PHYDLL_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/phydll/build" CACHE PATH "PhyDLL build prefix")

message("WITH_SMARTSIM: ${WITH_SMARTSIM}")
message("WITH_AIX: ${WITH_AIX}")
message("AIX_USE_PREBUILT: ${AIX_USE_PREBUILT}")
message("WITH_PHYDLL: ${WITH_PHYDLL}")
message("WITH_TORCH: ${WITH_TORCH}")
message("WITH_TENSORFLOW: ${WITH_TENSORFLOW}")
message("WITH_ONNX: ${WITH_ONNX}")
message("Using SmartRedis directory: ${SMARTREDIS_DIR}")
message("Using AIXelerator directory: ${AIXELERATOR_DIR}")


include(FetchContent)

# Prefer a vendored tomlplusplus checkout (CMI workspace layout: <root>/cmi and
# <root>/external/tomlplusplus) so that configure works offline. Override with
# -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS=<path> for other layouts.
set(_cmi_vendored_tomlplusplus "${CMAKE_CURRENT_SOURCE_DIR}/../external/tomlplusplus")
if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS AND EXISTS "${_cmi_vendored_tomlplusplus}/CMakeLists.txt")
    set(FETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS "${_cmi_vendored_tomlplusplus}" CACHE PATH "Vendored tomlplusplus source directory")
endif()

FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG        v3.4.0
)

FetchContent_MakeAvailable(tomlplusplus)

# Optional: Find and include MPI if available
find_package(MPI)

if(MPI_FOUND)
    message(STATUS "MPI found: ${MPI_CXX_COMPILER}")
    add_compile_definitions(MPI_FOUND)
else()
    message(STATUS "MPI not found, proceeding without MPI support.")
endif()

# 1. Alle Header-Dateien finden, die gescannt werden sollen
file(GLOB_RECURSE ALL_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/include/**/*.hpp")

# 2. Pfad für die generierte Datei definieren
set(GENERATED_SRC "${CMAKE_CURRENT_BINARY_DIR}/generated_registry.hpp")

if(NOT CPPML_DISABLE_REGISTRY_GEN)
    if(NOT DEFINED PYTHON_EXECUTABLE OR NOT PYTHON_EXECUTABLE)
        if(DEFINED SMARTSIM_PYTHON AND SMARTSIM_PYTHON)
            set(PYTHON_EXECUTABLE "${SMARTSIM_PYTHON}")
        else()
            set(PYTHON_EXECUTABLE "python3")
        endif()
    endif()
    # 3. Custom Command für Code-Generierung
    add_custom_target(generate_registry
        COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_registry.py" 
                "${GENERATED_SRC}" "MLCouplingLibrary,MLCouplingNormalization,MLCouplingBehavior,MLCouplingApplication" ${ALL_HEADERS}
        DEPENDS ${ALL_HEADERS} "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_registry.py"
        COMMENT "Generating registry from headers..."
    )

    # Python regression tests for registry parser (optional)
    if(CPPML_RUN_REGISTRY_TESTS)
        add_custom_target(registry_parser_tests
            COMMAND "${PYTHON_EXECUTABLE}" -m unittest scripts.test_generate_registry_defaults scripts.test_generate_registry_abstract_detection scripts.test_generate_registry_constructor_visibility
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_registry.py"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_generate_registry_defaults.py"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_generate_registry_abstract_detection.py"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_generate_registry_constructor_visibility.py"
            COMMENT "Running registry parser regression tests..."
        )
        add_dependencies(generate_registry registry_parser_tests)
    endif()
endif()

# 4.1 SHARED Library mit tatsächlichen Quelldateien
file(GLOB_RECURSE LIB_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER LIB_SOURCES EXCLUDE REGEX ".*main\\.cpp$")  # main.cpp ausschließen

add_library(${LIBRARY_NAME} SHARED 
    ${LIB_SOURCES}
)

# CMI uses typeid in generated registry (get_type_name functions),
# so it needs RTTI even if the consuming project compiles with -fno-rtti.
target_compile_options(${LIBRARY_NAME} PUBLIC -frtti)

if(NOT CPPML_DISABLE_REGISTRY_GEN)
    # Abhängigkeit zur Code-Generierung
    add_dependencies(${LIBRARY_NAME} generate_registry)
endif()

target_include_directories(${LIBRARY_NAME} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}")

# Header-only interface target for consumers that do not link the .so
add_library(cpp_ml_interface_headers INTERFACE)
target_include_directories(cpp_ml_interface_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cpp_ml_interface_headers INTERFACE tomlplusplus::tomlplusplus)

if (WITH_SCOREP)
    list(APPEND CMAKE_MODULE_PATH "${AIXELERATOR_DIR}/cmake")
    find_package(Scorep REQUIRED)
    if(SCOREP_FOUND)
        # scorep_instrument_target is NOT called here: when building with the
        # scorep-mpicxx compiler wrapper, the wrapper already injects the
        # scorep_init.o stub at link time. Calling scorep_instrument_target
        # additionally would produce a duplicate-symbol linker error
        # (scorep_subsystems defined twice).
        target_compile_definitions(${LIBRARY_NAME} PUBLIC USE_SCOREP)
        target_compile_definitions(cpp_ml_interface_headers INTERFACE USE_SCOREP)
    endif()
endif()


# Manually set SmartRedis include and library paths
if(WITH_SMARTSIM)
    target_compile_definitions(${LIBRARY_NAME} PUBLIC WITH_SMARTSIM)
    target_compile_definitions(cpp_ml_interface_headers INTERFACE WITH_SMARTSIM)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${SMARTREDIS_DIR}/include)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${SMARTREDIS_DIR}/install/include)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${SMARTREDIS_DIR}/extern/SmartRedis/include)
    target_link_directories(${LIBRARY_NAME} PUBLIC ${SMARTREDIS_DIR}/install/lib64)
    target_link_libraries(${LIBRARY_NAME} PUBLIC smartredis)
    target_include_directories(cpp_ml_interface_headers INTERFACE ${SMARTREDIS_DIR}/include ${SMARTREDIS_DIR}/install/include ${SMARTREDIS_DIR}/extern/SmartRedis/include)
endif()

if(WITH_AIX)
    target_compile_definitions(${LIBRARY_NAME} PUBLIC WITH_AIX)
    target_compile_definitions(cpp_ml_interface_headers INTERFACE WITH_AIX)

    target_include_directories(cpp_ml_interface_headers INTERFACE ${AIXELERATOR_DIR}/src)

    message(STATUS "AIXelerator support enabled.")
    message(STATUS "AIxelerator backend flags: WITH_TORCH=${WITH_TORCH}, WITH_TENSORFLOW=${WITH_TENSORFLOW}, WITH_ONNX=${WITH_ONNX}")

    if(NOT WITH_TORCH AND NOT WITH_TENSORFLOW AND NOT WITH_ONNX)
        message(FATAL_ERROR
            "WITH_AIX is ON, but no AIxelerator backend is enabled. "
            "Enable at least one backend: -DWITH_TORCH=ON or -DWITH_TENSORFLOW=ON or -DWITH_ONNX=ON."
        )
    endif()

    if(AIX_USE_PREBUILT)
        set(_aix_submodule_commit "")
        execute_process(
            COMMAND git -C "${AIXELERATOR_DIR}" rev-parse HEAD
            OUTPUT_VARIABLE _aix_submodule_commit
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        set(_aix_stamp_file "${AIXELERATOR_PREBUILT_INSTALL_PREFIX}/.git_commit")
        set(_aix_installed_commit "")
        if(EXISTS "${_aix_stamp_file}")
            file(READ "${_aix_stamp_file}" _aix_installed_commit)
            string(STRIP "${_aix_installed_commit}" _aix_installed_commit)
        endif()

        find_library(AIXELERATOR_PREBUILT_LIB
            NAMES AIxeleratorService aixelerator
            PATHS ${AIXELERATOR_PREBUILT_LIB_DIR}
            NO_DEFAULT_PATH
        )

        set(_aix_needs_rebuild FALSE)
        if(FORCE_AIX_REBUILD)
            set(_aix_needs_rebuild TRUE)
            message(STATUS "FORCE_AIX_REBUILD is ON, forcing rebuild of AIxelerator from source.")
        elseif(NOT AIXELERATOR_PREBUILT_LIB)
            set(_aix_needs_rebuild TRUE)
            message(STATUS "Prebuilt AIxelerator library not found in ${AIXELERATOR_PREBUILT_LIB_DIR}.")
        elseif(_aix_submodule_commit AND NOT "${_aix_submodule_commit}" STREQUAL "${_aix_installed_commit}")
            set(_aix_needs_rebuild TRUE)
            message(STATUS "AIxeleratorService submodule commit (${_aix_submodule_commit}) differs from prebuilt stamp (${_aix_installed_commit}); rebuilding from source...")
        endif()

        if(_aix_needs_rebuild)
            file(MAKE_DIRECTORY "${AIXELERATOR_PREBUILT_BUILD_DIR}")

            set(_aixelerator_cmake_args "${AIXELERATOR_CMAKE_ARGS}")
            separate_arguments(_aixelerator_cmake_args NATIVE_COMMAND "${_aixelerator_cmake_args}")
            set(_aixelerator_scorep_arg)
            if(WITH_SCOREP)
                set(_aixelerator_scorep_arg -DWITH_SCOREP=ON -DAIX_SCOREP_MPP=${AIX_SCOREP_MPP})
            endif()

            message(STATUS "Configuring AIxelerator prebuilt bootstrap build in ${AIXELERATOR_PREBUILT_BUILD_DIR}...")
            execute_process(
                COMMAND ${CMAKE_COMMAND}
                    -S ${AIXELERATOR_DIR}
                    -B ${AIXELERATOR_PREBUILT_BUILD_DIR}
                    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
                    -DCMAKE_INSTALL_PREFIX=${AIXELERATOR_PREBUILT_INSTALL_PREFIX}
                    -DBUILD_TESTS=OFF
                    -DAIX_SKIP_VENV_CREATION=ON
                    -DUSE_PYTHON_TORCH_CMAKE_PREFIX=${USE_PYTHON_TORCH_CMAKE_PREFIX}
                    -DTORCH_VERSION=${TORCH_VERSION}
                    -DLIBTORCH_DIR=${LIBTORCH_DIR}
                    -DAIX_VENV_DIR=${AIX_VENV_DIR}
                    ${_aixelerator_cmake_args}
                    ${_aixelerator_scorep_arg}
                RESULT_VARIABLE AIXELERATOR_CONFIGURE_RESULT
            )
            if(NOT AIXELERATOR_CONFIGURE_RESULT EQUAL 0)
                message(FATAL_ERROR "Failed to configure AIxelerator prebuilt bootstrap build.")
            endif()

            execute_process(
                COMMAND ${CMAKE_COMMAND} --build ${AIXELERATOR_PREBUILT_BUILD_DIR} -j
                RESULT_VARIABLE AIXELERATOR_BUILD_RESULT
            )
            if(NOT AIXELERATOR_BUILD_RESULT EQUAL 0)
                message(FATAL_ERROR "Failed to build AIxelerator prebuilt bootstrap build.")
            endif()

            execute_process(
                COMMAND ${CMAKE_COMMAND} --install ${AIXELERATOR_PREBUILT_BUILD_DIR}
                RESULT_VARIABLE AIXELERATOR_INSTALL_RESULT
            )
            if(NOT AIXELERATOR_INSTALL_RESULT EQUAL 0)
                message(FATAL_ERROR "Failed to install AIxelerator prebuilt bootstrap build.")
            endif()

            if(_aix_submodule_commit)
                file(WRITE "${_aix_stamp_file}" "${_aix_submodule_commit}\n")
            endif()

            find_library(AIXELERATOR_PREBUILT_LIB
                NAMES AIxeleratorService aixelerator
                PATHS ${AIXELERATOR_PREBUILT_LIB_DIR}
                NO_DEFAULT_PATH
            )
        endif()

        if(NOT AIXELERATOR_PREBUILT_LIB)
            message(FATAL_ERROR "AIxelerator prebuilt library not found after bootstrap in ${AIXELERATOR_PREBUILT_LIB_DIR}.")
        endif()

        target_include_directories(${LIBRARY_NAME} PUBLIC ${AIXELERATOR_DIR}/src)
        target_include_directories(${LIBRARY_NAME} PUBLIC ${AIXELERATOR_PREBUILT_INSTALL_PREFIX}/include)
        target_link_libraries(${LIBRARY_NAME} PUBLIC ${AIXELERATOR_PREBUILT_LIB})
        target_include_directories(cpp_ml_interface_headers INTERFACE ${AIXELERATOR_PREBUILT_INSTALL_PREFIX}/include)
        target_link_libraries(cpp_ml_interface_headers INTERFACE ${AIXELERATOR_PREBUILT_LIB})
    else()
        target_include_directories(${LIBRARY_NAME} PUBLIC ${AIXELERATOR_DIR}/src)
        if(NOT TARGET AIxeleratorServiceLib)
            add_subdirectory(${AIXELERATOR_DIR} ${CMAKE_BINARY_DIR}/aixelerator-build)
        endif()
        target_link_libraries(${LIBRARY_NAME} PUBLIC AIxeleratorServiceLib)
        target_link_libraries(cpp_ml_interface_headers INTERFACE AIxeleratorServiceLib)
    endif()
endif()

if(WITH_PHYDLL)
    target_compile_definitions(${LIBRARY_NAME} PUBLIC WITH_PHYDLL)
    target_compile_definitions(cpp_ml_interface_headers INTERFACE WITH_PHYDLL)
    target_include_directories(${LIBRARY_NAME} PUBLIC ${PHYDLL_BUILD_DIR}/include)
    target_link_directories(${LIBRARY_NAME} PUBLIC ${PHYDLL_BUILD_DIR}/lib)
    target_link_libraries(${LIBRARY_NAME} PUBLIC phydll)
    target_include_directories(cpp_ml_interface_headers INTERFACE ${PHYDLL_BUILD_DIR}/include)
    target_link_directories(cpp_ml_interface_headers INTERFACE ${PHYDLL_BUILD_DIR}/lib)
    target_link_libraries(cpp_ml_interface_headers INTERFACE phydll)
    add_subdirectory(dl_clients)
endif()

# TOML++ verlinken
target_link_libraries(${LIBRARY_NAME} PUBLIC tomlplusplus::tomlplusplus)

# 4.2 Executable erstellen
add_executable(${EXECUTABLE_NAME} src/main.cpp)

target_include_directories(${EXECUTABLE_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Libraries verlinken
target_link_libraries(${EXECUTABLE_NAME} PRIVATE 
    ${LIBRARY_NAME}
    tomlplusplus::tomlplusplus
)

if (WITH_SCOREP)
    # scorep_instrument_target is NOT called here: the scorep-mpicxx wrapper
    # already injects scorep_init.o at link time. Calling scorep_instrument_target
    # additionally would cause a duplicate-symbol linker error.
    set_target_properties(${EXECUTABLE_NAME} PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
endif()

if(WITH_SMARTSIM)
    target_link_directories(${EXECUTABLE_NAME} PRIVATE ${SMARTREDIS_DIR}/install/lib64)
    target_link_libraries(${EXECUTABLE_NAME} PRIVATE smartredis)
endif()

if(WITH_PHYDLL)
    target_link_directories(${EXECUTABLE_NAME} PRIVATE ${PHYDLL_BUILD_DIR}/lib)
    target_link_libraries(${EXECUTABLE_NAME} PRIVATE phydll)
endif()

if (MPI_FOUND)
    target_compile_definitions(${LIBRARY_NAME} PUBLIC MPI_FOUND)
    target_compile_definitions(cpp_ml_interface_headers INTERFACE MPI_FOUND)
    target_link_libraries(${LIBRARY_NAME} PUBLIC MPI::MPI_CXX)
    target_link_libraries(${EXECUTABLE_NAME} PRIVATE MPI::MPI_CXX)
    target_link_libraries(cpp_ml_interface_headers INTERFACE MPI::MPI_CXX)
endif()

if(WITH_FORTRAN)
    include(CheckLanguage)
    check_language(Fortran)
    if(CMAKE_Fortran_COMPILER)
        enable_language(Fortran)
        add_library(cpp_ml_interface_fortran SHARED include/fortran/cmi_fortran.f90)
        target_link_libraries(cpp_ml_interface_fortran PUBLIC ${LIBRARY_NAME})
        set_target_properties(cpp_ml_interface_fortran PROPERTIES
            Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fortran"
        )
        target_include_directories(cpp_ml_interface_fortran PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/fortran>
            $<INSTALL_INTERFACE:include>
        )
    else()
        message(STATUS "Fortran compiler not found; skipping Fortran API")
        set(WITH_FORTRAN OFF CACHE BOOL "Build Fortran API bindings" FORCE)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(ml_coupling_data_tests test/test_ml_coupling_data.cpp)
    target_include_directories(ml_coupling_data_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME ml_coupling_data_tests COMMAND ml_coupling_data_tests)

    add_executable(smartsim_key_balancing_tests test/test_smartsim_key_balancing.cpp)
    target_include_directories(smartsim_key_balancing_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME smartsim_key_balancing_tests COMMAND smartsim_key_balancing_tests)
    if(MPI_CXX_FOUND)
        target_link_libraries(smartsim_key_balancing_tests PRIVATE MPI::MPI_CXX)
        if(MPIEXEC_EXECUTABLE)
            add_executable(smartsim_upload_chains_mpi_tests test/test_smartsim_key_balancing.cpp)
            target_include_directories(smartsim_upload_chains_mpi_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_definitions(smartsim_upload_chains_mpi_tests PRIVATE SMARTSIM_TEST_MPI)
            target_link_libraries(smartsim_upload_chains_mpi_tests PRIVATE MPI::MPI_CXX)
            add_test(NAME smartsim_upload_chains_mpi_tests
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 6 ${MPIEXEC_PREFLAGS}
                        $<TARGET_FILE:smartsim_upload_chains_mpi_tests> ${MPIEXEC_POSTFLAGS})
            set_tests_properties(smartsim_upload_chains_mpi_tests PROPERTIES PROCESSORS 6 TIMEOUT 30)
        endif()
    endif()

    add_executable(test_flexible_fallback test/test_flexible_fallback.cpp)
    target_include_directories(test_flexible_fallback PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_flexible_fallback PRIVATE cpp_ml_interface_library)
    if (WITH_SCOREP)
        set_target_properties(test_flexible_fallback PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
    endif()
    add_test(NAME test_flexible_fallback COMMAND test_flexible_fallback)

    add_executable(test_behavior_flow_extrapolator test/test_behavior_flow_extrapolator.cpp)
    target_include_directories(test_behavior_flow_extrapolator PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME test_behavior_flow_extrapolator COMMAND test_behavior_flow_extrapolator)

    add_executable(test_generic_implementations test/test_generic_implementations.cpp)
    target_include_directories(test_generic_implementations PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_generic_implementations PRIVATE cpp_ml_interface_library)
    if (WITH_SCOREP)
        set_target_properties(test_generic_implementations PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
    endif()
    add_test(NAME test_generic_implementations COMMAND test_generic_implementations)

    add_executable(test_c_api test/test_c_api.cpp)
    target_include_directories(test_c_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_c_api PRIVATE cpp_ml_interface_library)
    if (WITH_SCOREP)
        set_target_properties(test_c_api PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
    endif()
    add_test(NAME test_c_api COMMAND test_c_api)

    # Pure C99 compilation/linkage test (compiled with the C compiler).
    add_executable(test_c_api_c99 test/test_c_api_c99.c)
    target_include_directories(test_c_api_c99 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_c_api_c99 PRIVATE cpp_ml_interface_library)
    set_target_properties(test_c_api_c99 PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    if (WITH_SCOREP)
        set_target_properties(test_c_api_c99 PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
    endif()
    add_test(NAME test_c_api_c99 COMMAND test_c_api_c99)

    if(WITH_FORTRAN)
        add_executable(test_fortran_api test/test_fortran_api.f90)
        target_include_directories(test_fortran_api PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}/fortran"
        )
        target_link_libraries(test_fortran_api PRIVATE cpp_ml_interface_fortran cpp_ml_interface_library)
        set_target_properties(test_fortran_api PROPERTIES LINKER_LANGUAGE CXX)
        if (WITH_SCOREP)
            set_target_properties(test_fortran_api PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
        endif()
        add_test(NAME test_fortran_api COMMAND test_fortran_api)
    endif()

    # --- Provider inference integration test ---
    # Requires a TorchScript model generated by scripts/create_test_model.py.
    # The model is created via a CTest fixture so it is only generated once
    # per test run, even if the test is re-run with --rerun-failed.
    set(TEST_PYTHON_EXECUTABLE "" CACHE FILEPATH
        "Python executable used to generate integration-test models (defaults to python3 in PATH)")
    if(NOT TEST_PYTHON_EXECUTABLE)
        find_program(TEST_PYTHON_EXECUTABLE NAMES python3 python)
    endif()

    if(TEST_PYTHON_EXECUTABLE)
        set(TEST_MODEL_PATH "${CMAKE_CURRENT_BINARY_DIR}/test_addition_model.pt")

        # Fixture: generate the TorchScript model once before the test runs
        add_test(NAME generate_test_model
            COMMAND "${TEST_PYTHON_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/create_test_model.py"
                    "${TEST_MODEL_PATH}"
        )
        set_tests_properties(generate_test_model PROPERTIES
            FIXTURES_SETUP   InferenceModelFixture
            LABELS           "fixture"
        )

        add_executable(test_provider_inference test/test_provider_inference.cpp)
        target_include_directories(test_provider_inference PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(test_provider_inference PRIVATE cpp_ml_interface_library)
        if (WITH_SCOREP)
            set_target_properties(test_provider_inference PROPERTIES SCOREP_MPP_SYSTEM "${CPPML_SCOREP_MPP}")
        endif()

        add_test(NAME test_provider_inference
            COMMAND test_provider_inference "${TEST_MODEL_PATH}"
        )
        set_tests_properties(test_provider_inference PROPERTIES
            FIXTURES_REQUIRED InferenceModelFixture
            LABELS            "integration"
        )
    else()
        message(WARNING
            "No Python executable found; skipping test_provider_inference. "
            "Set -DTEST_PYTHON_EXECUTABLE=/path/to/python3 to enable it.")
    endif()
endif()

# --- Documentation target (Doxygen) ---
find_package(Doxygen)
if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM
    )
endif()
