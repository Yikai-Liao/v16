# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(v16 VERSION 0.5.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Werror=switch -O3)
find_package(Threads REQUIRED)

# Portable Google Highway discovery (CMake package -> PkgConfig -> system prefix -> FetchContent)
find_package(hwy CONFIG QUIET)
if(TARGET hwy::hwy)
    get_target_property(HWY_INCLUDE_DIR hwy::hwy INTERFACE_INCLUDE_DIRECTORIES)
endif()
if(NOT HWY_INCLUDE_DIR)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PC_HWY QUIET libhwy)
        if(PC_HWY_INCLUDE_DIRS)
            list(GET PC_HWY_INCLUDE_DIRS 0 HWY_INCLUDE_DIR)
        endif()
    endif()
endif()
if(NOT HWY_INCLUDE_DIR)
    find_path(HWY_INCLUDE_DIR NAMES hwy/highway.h)
endif()
if(NOT HWY_INCLUDE_DIR)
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
    FetchContent_Populate(highway)
    set(HWY_INCLUDE_DIR "${highway_SOURCE_DIR}")
endif()

set(V16_SIBLING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
if(DEFINED ENV{FOUNDRY_REPO_ROOT} AND EXISTS "$ENV{FOUNDRY_REPO_ROOT}")
    set(V16_SIBLING_ROOT "$ENV{FOUNDRY_REPO_ROOT}/..")
endif()

find_path(DCT8_INCLUDE_DIR NAMES dct8/lexical_arena.hpp
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../dct8/include"
          "${V16_SIBLING_ROOT}/dct8/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dct8/include")
if(NOT DCT8_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(
        dct8_ext
        GIT_REPOSITORY https://github.com/Yikai-Liao/dct8.git
        GIT_TAG        main
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(dct8_ext)
    set(DCT8_INCLUDE_DIR "${dct8_ext_SOURCE_DIR}/include")
endif()

set(UNIPAR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../unipar")
if(NOT EXISTS "${UNIPAR_DIR}/CMakeLists.txt" AND EXISTS "${V16_SIBLING_ROOT}/unipar/CMakeLists.txt")
    set(UNIPAR_DIR "${V16_SIBLING_ROOT}/unipar")
endif()
if(NOT EXISTS "${UNIPAR_DIR}/CMakeLists.txt" AND NOT TARGET unipar::unipar)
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
endif()

add_library(v16_substrate STATIC
    src/substrate/arch_traits.cpp
    src/substrate/diag_ledger.cpp
    src/substrate/executable_pool.cpp
    src/substrate/tile_kernels.cpp
    src/substrate/hwy_splice.cpp
    src/substrate/emit_arm64.cpp
    src/substrate/emit_x86_64.cpp
)
target_include_directories(v16_substrate PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(v16_substrate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(v16_substrate SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
if(DCT8_INCLUDE_DIR)
    message(STATUS "v16: Integrating DCT8 lexical_arena from ${DCT8_INCLUDE_DIR}")
    target_include_directories(v16_substrate SYSTEM PUBLIC ${DCT8_INCLUDE_DIR})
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
add_executable(test_substrate tests/test_substrate.cpp)
target_link_libraries(test_substrate PRIVATE v16_substrate)
target_compile_options(test_substrate PRIVATE -UNDEBUG)
add_test(NAME substrate_unit_tests COMMAND test_substrate)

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

    Python_add_library(_v16 MODULE WITH_SOABI
        src/pyjit/flat_ssa.cpp
        src/pyjit/v16_module.cpp
    )
    target_include_directories(_v16 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_include_directories(_v16 SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
    target_link_libraries(_v16 PRIVATE v16_substrate)

    Python_add_library(cwheel_probe MODULE WITH_SOABI tests/cwheel_probe.c)

    nanobind_add_module(_bench_ref NB_STATIC benchmarks/cpp_baseline.cpp)
    target_compile_options(_bench_ref PRIVATE -O3)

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
endif()
