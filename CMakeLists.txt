# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(v16 VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(V16_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on V16 targets" OFF)

if(NOT MSVC)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mno-omit-leaf-frame-pointer" V16_HAS_NO_OMIT_LEAF_FP)
endif()

function(v16_apply_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8 /permissive-)
        if(V16_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Werror=switch -fno-omit-frame-pointer)
        if(V16_HAS_NO_OMIT_LEAF_FP)
            target_compile_options(${target} PRIVATE -mno-omit-leaf-frame-pointer)
        endif()
        if(V16_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

find_package(Threads REQUIRED)

# Mandatory Google Highway discovery (CMake package -> PkgConfig -> system prefix -> FetchContent)
set(V16_HWY_TARGET "")
set(_v16_skip_sys_hwy FALSE)
if(APPLE AND CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL CMAKE_HOST_SYSTEM_PROCESSOR)
    set(_v16_skip_sys_hwy TRUE)
endif()
if(NOT _v16_skip_sys_hwy)
    find_package(hwy CONFIG QUIET)
    if(TARGET hwy::hwy)
        set(V16_HWY_TARGET hwy::hwy)
        get_target_property(_v16_hwy_inc hwy::hwy INTERFACE_INCLUDE_DIRECTORIES)
        if(_v16_hwy_inc)
            list(GET _v16_hwy_inc 0 HWY_INCLUDE_DIR)
        endif()
    endif()
    if(NOT V16_HWY_TARGET)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(PC_HWY QUIET IMPORTED_TARGET GLOBAL libhwy)
            if(TARGET PkgConfig::PC_HWY)
                set(V16_HWY_TARGET PkgConfig::PC_HWY)
                if(PC_HWY_INCLUDE_DIRS)
                    list(GET PC_HWY_INCLUDE_DIRS 0 HWY_INCLUDE_DIR)
                endif()
            endif()
        endif()
    endif()
    if(NOT V16_HWY_TARGET)
        find_path(HWY_INCLUDE_DIR NAMES hwy/highway.h)
        find_library(HWY_LIBRARY NAMES hwy)
        if(HWY_INCLUDE_DIR AND HWY_LIBRARY)
            add_library(v16_hwy_sys UNKNOWN IMPORTED GLOBAL)
            set_target_properties(v16_hwy_sys PROPERTIES
                IMPORTED_LOCATION "${HWY_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${HWY_INCLUDE_DIR}"
            )
            set(V16_HWY_TARGET v16_hwy_sys)
        endif()
    endif()
endif()
if(NOT V16_HWY_TARGET)
    include(FetchContent)
    set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        highway
        GIT_REPOSITORY https://github.com/google/highway.git
        GIT_TAG        1.2.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(highway)
    if(TARGET hwy AND NOT TARGET hwy::hwy)
        add_library(hwy::hwy ALIAS hwy)
    endif()
    set(V16_HWY_TARGET hwy)
    set(HWY_INCLUDE_DIR "${highway_SOURCE_DIR}")
endif()
if(NOT HWY_INCLUDE_DIR)
    find_path(HWY_INCLUDE_DIR NAMES hwy/highway.h)
endif()
if(NOT V16_HWY_TARGET OR NOT HWY_INCLUDE_DIR OR NOT EXISTS "${HWY_INCLUDE_DIR}/hwy/highway.h")
    message(FATAL_ERROR "v16 unconditionally requires Google Highway (hwy/highway.h and libhwy not found)")
endif()
if(NOT TARGET hwy::hwy)
    add_library(hwy::hwy INTERFACE IMPORTED GLOBAL)
    target_link_libraries(hwy::hwy INTERFACE ${V16_HWY_TARGET})
endif()

set(V16_SIBLING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
if(DEFINED ENV{FOUNDRY_REPO_ROOT} AND EXISTS "$ENV{FOUNDRY_REPO_ROOT}")
    set(V16_SIBLING_ROOT "$ENV{FOUNDRY_REPO_ROOT}/..")
endif()

set(DCT8_DIR "")
foreach(_dct8_cand
    "${CMAKE_CURRENT_SOURCE_DIR}/../dct8"
    "${V16_SIBLING_ROOT}/dct8"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../dct8"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dct8")
    if(EXISTS "${_dct8_cand}/CMakeLists.txt")
        set(DCT8_DIR "${_dct8_cand}")
        break()
    endif()
endforeach()
if(NOT DCT8_DIR AND NOT TARGET dct8::dct8)
    include(FetchContent)
    FetchContent_Declare(
        dct8_ext
        GIT_REPOSITORY https://github.com/Yikai-Liao/dct8.git
        GIT_TAG        main
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(dct8_ext)
    set(DCT8_DIR "${dct8_ext_SOURCE_DIR}")
endif()
if(EXISTS "${DCT8_DIR}/CMakeLists.txt" AND NOT TARGET dct8::dct8)
    if(TARGET hwy::hwy)
        set(CMAKE_DISABLE_FIND_PACKAGE_hwy TRUE)
    endif()
    set(DCT8_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(DCT8_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(DCT8_ENABLE_NATIVE_OPT OFF CACHE BOOL "" FORCE)
    add_subdirectory("${DCT8_DIR}" "${CMAKE_BINARY_DIR}/dct8_build" EXCLUDE_FROM_ALL)
    unset(CMAKE_DISABLE_FIND_PACKAGE_hwy)
endif()

set(UNIPAR_DIR "")
foreach(_unipar_cand
    "${CMAKE_CURRENT_SOURCE_DIR}/../unipar"
    "${V16_SIBLING_ROOT}/unipar"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../unipar"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/unipar")
    if(EXISTS "${_unipar_cand}/CMakeLists.txt")
        set(UNIPAR_DIR "${_unipar_cand}")
        break()
    endif()
endforeach()
if(NOT UNIPAR_DIR AND NOT TARGET unipar::unipar)
    include(FetchContent)
    FetchContent_Declare(
        unipar_ext
        GIT_REPOSITORY https://github.com/Yikai-Liao/unipar.git
        GIT_TAG        main
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(unipar_ext)
    set(UNIPAR_DIR "${unipar_ext_SOURCE_DIR}")
endif()
if(EXISTS "${UNIPAR_DIR}/CMakeLists.txt" AND NOT TARGET unipar::unipar)
    set(CMAKE_DISABLE_FIND_PACKAGE_hwy TRUE)
    set(UNIPAR_TESTS OFF CACHE BOOL "" FORCE)
    set(UNIPAR_NATIVE_ARCH OFF CACHE BOOL "" FORCE)
    set(HIGHWAY_INCLUDE_DIR "${HWY_INCLUDE_DIR}" CACHE PATH "" FORCE)
    add_subdirectory("${UNIPAR_DIR}" "${CMAKE_BINARY_DIR}/unipar_build" EXCLUDE_FROM_ALL)
    unset(CMAKE_DISABLE_FIND_PACKAGE_hwy)
endif()

set(STRIA_DIR "")
foreach(_stria_cand
    "${CMAKE_CURRENT_SOURCE_DIR}/../stria"
    "${V16_SIBLING_ROOT}/stria"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../stria"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stria")
    if(EXISTS "${_stria_cand}/cpp/CMakeLists.txt")
        set(STRIA_DIR "${_stria_cand}")
        break()
    endif()
endforeach()
if(NOT STRIA_DIR AND NOT TARGET stria::stria)
    include(FetchContent)
    FetchContent_Declare(
        stria_ext
        GIT_REPOSITORY https://github.com/Yikai-Liao/stria.git
        GIT_TAG        main
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(stria_ext)
    set(STRIA_DIR "${stria_ext_SOURCE_DIR}")
endif()
if(EXISTS "${STRIA_DIR}/cpp/CMakeLists.txt" AND NOT TARGET stria::stria)
    set(_v16_had_build_testing FALSE)
    if(DEFINED BUILD_TESTING)
        set(_v16_had_build_testing TRUE)
        set(_v16_saved_build_testing "${BUILD_TESTING}")
    endif()
    set(BUILD_TESTING OFF)
    set(CMAKE_DISABLE_FIND_PACKAGE_hwy TRUE)
    set(STRIA_ENABLE_IPO OFF)
    set(STRIA_WARNINGS_AS_ERRORS OFF)
    set(STRIA_SANITIZE OFF)
    add_subdirectory("${STRIA_DIR}/cpp" "${CMAKE_BINARY_DIR}/stria_build" EXCLUDE_FROM_ALL)
    unset(CMAKE_DISABLE_FIND_PACKAGE_hwy)
    if(_v16_had_build_testing)
        set(BUILD_TESTING "${_v16_saved_build_testing}")
    else()
        unset(BUILD_TESTING)
    endif()
    unset(_v16_had_build_testing)
    unset(_v16_saved_build_testing)
endif()

set(V16_SUBSTRATE_SOURCES
    cpp/src/substrate/arch_traits.cpp
    cpp/src/substrate/tile_kernels.cpp
    cpp/src/substrate/emit_arm64.cpp
    cpp/src/substrate/emit_x86_64.cpp
)
foreach(_v16_sub_opt
    cpp/src/substrate/diag_ledger.cpp
    cpp/src/substrate/executable_pool.cpp
    cpp/src/substrate/runtime/code_pool.cpp
    cpp/src/substrate/runtime/sym_table.cpp
    cpp/src/substrate/prim/ssa_builder.cpp
    cpp/src/substrate/prim/simplify.cpp
    cpp/src/substrate/prim/container.cpp
    cpp/src/substrate/prim/ownership.cpp
    cpp/src/substrate/prim/resume_boxed.cpp
    cpp/src/substrate/mach/lower_prim.cpp
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_v16_sub_opt}")
        list(APPEND V16_SUBSTRATE_SOURCES "${_v16_sub_opt}")
    endif()
endforeach()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/hwy_splice.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/hwy_splice.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/parallel_exec.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/parallel_exec.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/reg_alloc.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/reg_alloc.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/emit_vec_arm64.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/emit_vec_arm64.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/emit_vec_x86_64.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/emit_vec_x86_64.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/prim/scalar_eval.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/prim/scalar_eval.cpp)
    if(NOT MSVC)
        set_source_files_properties(cpp/src/substrate/prim/scalar_eval.cpp
            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/substrate/prim/edge_ownership.cpp")
    list(APPEND V16_SUBSTRATE_SOURCES cpp/src/substrate/prim/edge_ownership.cpp)
endif()

add_library(v16_substrate STATIC ${V16_SUBSTRATE_SOURCES})
target_compile_features(v16_substrate PUBLIC cxx_std_20)
v16_apply_warnings(v16_substrate)
target_include_directories(v16_substrate PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>)
target_include_directories(v16_substrate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(v16_substrate SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
target_link_libraries(v16_substrate PRIVATE ${V16_HWY_TARGET})
if(TARGET dct8::dct8)
    message(STATUS "v16: Integrating DCT8 target dct8::dct8 from ${DCT8_DIR}")
    target_link_libraries(v16_substrate PUBLIC dct8::dct8)
    target_compile_definitions(v16_substrate PUBLIC V16_HAS_DCT8=1)
endif()
if(TARGET unipar::unipar)
    message(STATUS "v16: Integrating unipar from ${UNIPAR_DIR}")
    target_link_libraries(v16_substrate PUBLIC unipar::unipar)
    target_compile_definitions(v16_substrate PUBLIC V16_HAS_UNIPAR=1)
endif()
target_link_libraries(v16_substrate PUBLIC Threads::Threads)
if(APPLE)
    target_link_libraries(v16_substrate PUBLIC "-framework Accelerate")
endif()

enable_testing()
add_executable(test_substrate cpp/tests/test_substrate.cpp)
target_link_libraries(test_substrate PRIVATE v16_substrate)
v16_apply_warnings(test_substrate)
target_compile_options(test_substrate PRIVATE -UNDEBUG)
add_test(NAME substrate_unit_tests COMMAND test_substrate)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_prim.cpp")
    add_executable(test_prim cpp/tests/test_prim.cpp)
    target_link_libraries(test_prim PRIVATE v16_substrate)
    v16_apply_warnings(test_prim)
    target_compile_options(test_prim PRIVATE -UNDEBUG)
    add_test(NAME prim_ir_unit_tests COMMAND test_prim)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_abi_c11.c")
    add_executable(test_abi_c11 cpp/tests/test_abi_c11.c)
    set_target_properties(test_abi_c11 PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_link_libraries(test_abi_c11 PRIVATE v16_substrate)
    v16_apply_warnings(test_abi_c11)
    target_compile_options(test_abi_c11 PRIVATE -UNDEBUG)
    if(NOT MSVC)
        target_compile_options(test_abi_c11 PRIVATE -pedantic-errors)
    endif()
    add_test(NAME substrate_c11_abi_tests COMMAND test_abi_c11)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_prim_scalar_subst.cpp")
    add_executable(test_prim_scalar_subst cpp/tests/test_prim_scalar_subst.cpp)
    target_link_libraries(test_prim_scalar_subst PRIVATE v16_substrate)
    v16_apply_warnings(test_prim_scalar_subst)
    target_compile_options(test_prim_scalar_subst PRIVATE -UNDEBUG -UPy_BUILD_CORE)
    add_test(NAME prim_scalar_subst_tests COMMAND test_prim_scalar_subst)
endif()

option(V16_BUILD_PYEXT "Build Python 3.15+ _v16 C extension and nanobind _bench_ref" ON)
if(V16_BUILD_PYEXT)
    find_package(Python 3.15 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NB_CMAKE_DIR
        RESULT_VARIABLE NB_OK
    )
    if(NB_OK EQUAL 0 AND NB_CMAKE_DIR)
        list(APPEND CMAKE_PREFIX_PATH "${NB_CMAKE_DIR}")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    set(_V16_SRC_DIR "cpp/src/v16")
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_V16_SRC_DIR}/flat_ssa.cpp")
        file(GLOB _v16_baseline_flat LIST_DIRECTORIES false RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "cpp/src/*/flat_ssa.cpp")
        if(_v16_baseline_flat)
            list(GET _v16_baseline_flat 0 _v16_baseline_flat_first)
            get_filename_component(_V16_SRC_DIR "${_v16_baseline_flat_first}" DIRECTORY)
        endif()
    endif()
    set(_V16_SOURCES
        ${_V16_SRC_DIR}/v16_module.cpp
    )
    file(GLOB _v16_flat_ssa_dir_tus LIST_DIRECTORIES false
        RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${_V16_SRC_DIR}/flat_ssa/*.cpp")
    if(_v16_flat_ssa_dir_tus)
        list(SORT _v16_flat_ssa_dir_tus)
        list(APPEND _V16_SOURCES ${_v16_flat_ssa_dir_tus})
    endif()
    foreach(_v16_tu
        ${_V16_SRC_DIR}/flat_ssa.cpp
        ${_V16_SRC_DIR}/flat_ssa_ops.cpp
        ${_V16_SRC_DIR}/flat_ssa_calls.cpp
        ${_V16_SRC_DIR}/flat_ssa_driver.cpp
        ${_V16_SRC_DIR}/cpython_core_island.cpp
        ${_V16_SRC_DIR}/runtime_stats.cpp
        ${_V16_SRC_DIR}/entry_stub_table.cpp
        ${_V16_SRC_DIR}/external_span.cpp
        ${_V16_SRC_DIR}/swar_object.cpp
        ${_V16_SRC_DIR}/ic_recipe.cpp
        ${_V16_SRC_DIR}/direct_dispatch.cpp
        ${_V16_SRC_DIR}/watcher_graph.cpp
        ${_V16_SRC_DIR}/runtime_bridge.cpp
        ${_V16_SRC_DIR}/registry.cpp
        ${_V16_SRC_DIR}/jit_dispatch.cpp
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_v16_tu}")
            list(APPEND _V16_SOURCES "${_v16_tu}")
        endif()
    endforeach()
    Python_add_library(_v16 MODULE WITH_SOABI ${_V16_SOURCES})
    v16_apply_warnings(_v16)
    target_include_directories(_v16 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/${_V16_SRC_DIR}
    )
    target_include_directories(_v16 SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
    target_link_libraries(_v16 PRIVATE v16_substrate)
    if(TARGET stria::stria)
        message(STATUS "v16: Integrating stria target stria::stria from ${STRIA_DIR}")
        target_link_libraries(_v16 PRIVATE stria::stria)
    endif()

    Python_add_library(cwheel_probe MODULE WITH_SOABI cpp/tests/cwheel_probe.c)
    v16_apply_warnings(cwheel_probe)

    nanobind_add_module(_bench_ref NB_STATIC FREE_THREADED bench/cpp/bench_ref.cpp)
    v16_apply_warnings(_bench_ref)
    if(NOT MSVC)
        target_compile_options(_bench_ref PRIVATE -O3)
    endif()

    if(SKBUILD)
        install(TARGETS _v16 _bench_ref LIBRARY DESTINATION v16)
        install(TARGETS cwheel_probe LIBRARY DESTINATION .)
    else()
        set_target_properties(_v16 _bench_ref PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/v16"
        )
        set_target_properties(cwheel_probe PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
        )
        add_custom_command(TARGET _v16 POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/python/v16" "${CMAKE_BINARY_DIR}/python/v16"
        )
    endif()

    add_test(
        NAME v16_conformance_tests
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v16.py"
    )
    add_test(
        NAME wheel_compat_tests
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wheel_compat.py"
    )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_external_span_oracle.py")
        add_test(
            NAME external_span_oracle_tests
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                    "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_external_span_oracle.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_315t_reclaim_stress.py")
        add_test(
            NAME reclaim_stress_tests
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                    "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_315t_reclaim_stress.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_formal_soundness.py")
        add_test(
            NAME formal_soundness_tests
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                    "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_formal_soundness.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_swar_oracle.py")
        add_test(
            NAME swar_oracle_tests
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                    "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_swar_oracle.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_offline_exporters.py")
        add_test(
            NAME offline_exporters_tests
            COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_offline_exporters.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/prove_mixed_compare.py")
        add_test(
            NAME prim_mixed_compare_z3
            COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/prove_mixed_compare.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/ownership_example.py")
        add_test(
            NAME prim_ownership_oracle
            COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/ownership_example.py"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/continuation_example.py")
        add_test(
            NAME prim_continuation_oracle
            COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/continuation_example.py"
        )
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_py_manifest.cpp")
        set(_v16_manifest_probe_srcs
            cpp/src/v16/runtime/manifest.cpp cpp/tests/test_py_manifest.cpp)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/v16/runtime/island.hpp")
            list(APPEND _v16_manifest_probe_srcs cpp/src/v16/cpython_core_island.cpp)
        endif()
        Python_add_library(py_manifest_probe MODULE WITH_SOABI ${_v16_manifest_probe_srcs})
        v16_apply_warnings(py_manifest_probe)
        target_include_directories(py_manifest_probe PRIVATE cpp/include cpp/src/v16)
        target_link_libraries(py_manifest_probe PRIVATE Threads::Threads)
        target_compile_options(py_manifest_probe PRIVATE -UPy_BUILD_CORE)
        set_target_properties(py_manifest_probe PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
        )
        add_test(NAME py_manifest_tests COMMAND "${Python_EXECUTABLE}" -c
            "import py_manifest_probe; py_manifest_probe.run_all_tests()")
        set_tests_properties(py_manifest_tests PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/v16/runtime/island.hpp")
            Python_add_library(py_manifest_fallback_probe MODULE WITH_SOABI
                ${_v16_manifest_probe_srcs})
            v16_apply_warnings(py_manifest_fallback_probe)
            target_include_directories(py_manifest_fallback_probe PRIVATE cpp/include cpp/src/v16)
            target_link_libraries(py_manifest_fallback_probe PRIVATE Threads::Threads)
            target_compile_definitions(py_manifest_fallback_probe PRIVATE
                V16_PURE_PUBLIC_FALLBACK=1 V16_MANIFEST_FALLBACK_PROBE=1)
            target_compile_options(py_manifest_fallback_probe PRIVATE -UPy_BUILD_CORE)
            set_target_properties(py_manifest_fallback_probe PROPERTIES
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
            )
            add_test(NAME py_manifest_fallback_tests COMMAND "${Python_EXECUTABLE}" -c
                "import py_manifest_fallback_probe; py_manifest_fallback_probe.run_all_tests()")
            set_tests_properties(py_manifest_fallback_tests PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_py_registry.cpp")
        Python_add_library(py_registry_probe MODULE WITH_SOABI
            cpp/src/v16/registry.cpp cpp/tests/test_py_registry.cpp)
        v16_apply_warnings(py_registry_probe)
        target_include_directories(py_registry_probe PRIVATE cpp/include cpp/src/v16)
        target_link_libraries(py_registry_probe PRIVATE v16_substrate stria::stria Threads::Threads)
        target_compile_options(py_registry_probe PRIVATE -UPy_BUILD_CORE)
        set_target_properties(py_registry_probe PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
        add_test(NAME py_registry_tests COMMAND "${Python_EXECUTABLE}" -c
            "import py_registry_probe; py_registry_probe.run_all_tests()")
        set_tests_properties(py_registry_tests PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/v16/lift_py315.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_py_lift_py315.cpp")
    Python_add_library(py_lift_probe MODULE WITH_SOABI
        cpp/src/v16/lift_py315.cpp cpp/src/v16/cpython_core_island.cpp
        cpp/src/v16/runtime_bridge.cpp cpp/tests/test_py_lift_py315.cpp)
    v16_apply_warnings(py_lift_probe)
    target_include_directories(py_lift_probe PRIVATE cpp/include cpp/src/v16)
    target_link_libraries(py_lift_probe PRIVATE v16_substrate dct8::dct8 Threads::Threads)
    target_compile_options(py_lift_probe PRIVATE -UPy_BUILD_CORE)
    set_target_properties(py_lift_probe PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
    add_test(NAME py_lift_tests COMMAND "${Python_EXECUTABLE}" -c
        "import py_lift_probe; py_lift_probe.run_all_tests()")
    set_tests_properties(py_lift_tests PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/v16/runtime_bridge.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_py_runtime_bridge.cpp")
    Python_add_library(py_runtime_bridge_probe MODULE WITH_SOABI
        cpp/src/v16/runtime_bridge.cpp cpp/tests/test_py_runtime_bridge.cpp)
    v16_apply_warnings(py_runtime_bridge_probe)
    target_include_directories(py_runtime_bridge_probe PRIVATE cpp/include cpp/src/v16)
    target_link_libraries(py_runtime_bridge_probe PRIVATE v16_substrate dct8::dct8 Threads::Threads)
    target_compile_options(py_runtime_bridge_probe PRIVATE -UPy_BUILD_CORE)
    set_target_properties(py_runtime_bridge_probe PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
    add_test(NAME py_runtime_bridge_tests COMMAND "${Python_EXECUTABLE}" -c
        "import py_runtime_bridge_probe; py_runtime_bridge_probe.run_all_tests()")
    set_tests_properties(py_runtime_bridge_tests PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/v16/vectorcall_dispatch.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/test_py_vectorcall_dispatch.cpp")
    Python_add_library(py_vectorcall_dispatch_probe MODULE WITH_SOABI
        cpp/src/v16/registry.cpp cpp/src/v16/runtime_bridge.cpp
        cpp/src/v16/vectorcall_dispatch.cpp cpp/tests/test_py_vectorcall_dispatch.cpp)
    v16_apply_warnings(py_vectorcall_dispatch_probe)
    target_include_directories(py_vectorcall_dispatch_probe PRIVATE cpp/include cpp/src/v16)
    target_link_libraries(py_vectorcall_dispatch_probe PRIVATE
        v16_substrate stria::stria dct8::dct8 Threads::Threads)
    target_compile_options(py_vectorcall_dispatch_probe PRIVATE -UPy_BUILD_CORE)
    set_target_properties(py_vectorcall_dispatch_probe PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
    add_test(NAME py_vectorcall_dispatch_tests COMMAND "${Python_EXECUTABLE}" -c
        "import py_vectorcall_dispatch_probe; py_vectorcall_dispatch_probe.run_all_tests()")
    set_tests_properties(py_vectorcall_dispatch_tests PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
endif()

if(NOT V16_BUILD_PYEXT)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/ownership_example.py")
            add_test(
                NAME prim_ownership_oracle
                COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/ownership_example.py"
            )
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/continuation_example.py")
            add_test(
                NAME prim_continuation_oracle
                COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/continuation_example.py"
            )
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/prove_mixed_compare.py")
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c "import z3"
                RESULT_VARIABLE _v16_standalone_z3
                OUTPUT_QUIET ERROR_QUIET
            )
            if(_v16_standalone_z3 EQUAL 0)
                add_test(
                    NAME prim_mixed_compare_z3
                    COMMAND "${Python3_EXECUTABLE}"
                            "${CMAKE_CURRENT_SOURCE_DIR}/docs/proposals/prim-architecture/prove_mixed_compare.py"
                )
            endif()
        endif()
    endif()
endif()
