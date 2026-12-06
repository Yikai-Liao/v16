cmake_minimum_required(VERSION 3.20)
project(fulmen VERSION 0.5.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Werror=switch -O3)
find_package(Threads REQUIRED)

find_path(HWY_INCLUDE_DIR NAMES hwy/highway.h HINTS /opt/homebrew/include /usr/local/include REQUIRED)

find_path(PULSEGC_INCLUDE_DIR NAMES pulse/lexical_arena.hpp
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../pulsegc/include
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pulsegc/include
          /opt/homebrew/include /usr/local/include)

set(UNIPAR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../unipar")
if(EXISTS "${UNIPAR_DIR}/CMakeLists.txt" AND NOT TARGET unipar::unipar)
    set(CMAKE_DISABLE_FIND_PACKAGE_hwy TRUE)
    set(UNIPAR_TESTS OFF CACHE BOOL "" FORCE)
    set(UNIPAR_NATIVE_ARCH OFF CACHE BOOL "" FORCE)
    set(HIGHWAY_INCLUDE_DIR "${HWY_INCLUDE_DIR}" CACHE PATH "" FORCE)
    add_subdirectory("${UNIPAR_DIR}" "${CMAKE_BINARY_DIR}/unipar_build" EXCLUDE_FROM_ALL)
endif()

add_library(fulmen_substrate STATIC
    src/substrate/arch_traits.cpp
    src/substrate/diag_ledger.cpp
    src/substrate/executable_pool.cpp
    src/substrate/tile_kernels.cpp
    src/substrate/hwy_splice.cpp
    src/substrate/emit_arm64.cpp
    src/substrate/emit_x86_64.cpp
)
target_include_directories(fulmen_substrate PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(fulmen_substrate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(fulmen_substrate SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
if(PULSEGC_INCLUDE_DIR)
    message(STATUS "fulmen: Integrating PulseGC lexical_arena from ${PULSEGC_INCLUDE_DIR}")
    target_include_directories(fulmen_substrate SYSTEM PUBLIC ${PULSEGC_INCLUDE_DIR})
    target_compile_definitions(fulmen_substrate PUBLIC FULMEN_HAS_PULSEGC=1)
endif()
if(TARGET unipar::unipar)
    message(STATUS "fulmen: Integrating unipar from ${UNIPAR_DIR}")
    target_link_libraries(fulmen_substrate PUBLIC unipar::unipar)
    target_compile_definitions(fulmen_substrate PUBLIC FULMEN_HAS_UNIPAR=1)
endif()
target_link_libraries(fulmen_substrate PUBLIC Threads::Threads)
if(APPLE)
    target_link_libraries(fulmen_substrate PUBLIC "-framework Accelerate")
endif()

enable_testing()
add_executable(test_substrate tests/test_substrate.cpp)
target_link_libraries(test_substrate PRIVATE fulmen_substrate)
add_test(NAME substrate_unit_tests COMMAND test_substrate)

option(FULMEN_BUILD_PYEXT "Build Python 3.15+ _fulmen C extension" ON)
if(FULMEN_BUILD_PYEXT)
    find_program(PYTHON3_EXECUTABLE NAMES python3.15 python3 HINTS /opt/homebrew/opt/python@3.15/bin /opt/homebrew/bin REQUIRED)
    execute_process(COMMAND ${PYTHON3_EXECUTABLE} -c "import sys; assert sys.version_info >= (3, 15), f'Python >= 3.15 required, got {sys.version}'" RESULT_VARIABLE PY_VER_OK)
    if(NOT PY_VER_OK EQUAL 0)
        message(FATAL_ERROR "Fulmen locks minimum Python version to 3.15+")
    endif()
    execute_process(COMMAND ${PYTHON3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('include'), end='')" OUTPUT_VARIABLE PYTHON_INCLUDE_DIR)
    execute_process(COMMAND ${PYTHON3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'), end='')" OUTPUT_VARIABLE PYTHON_EXT_SUFFIX)

    add_library(_fulmen MODULE
        src/pyjit/flat_ssa.cpp
        src/pyjit/fulmen_module.cpp
    )
    target_include_directories(_fulmen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_include_directories(_fulmen SYSTEM PRIVATE ${PYTHON_INCLUDE_DIR} ${HWY_INCLUDE_DIR})
    target_link_libraries(_fulmen PRIVATE fulmen_substrate)

    add_library(cwheel_probe MODULE tests/cwheel_probe.c)
    target_include_directories(cwheel_probe SYSTEM PRIVATE ${PYTHON_INCLUDE_DIR})

    if(APPLE)
        target_link_options(_fulmen PRIVATE -Wl,-undefined,dynamic_lookup)
        target_link_options(cwheel_probe PRIVATE -Wl,-undefined,dynamic_lookup)
    endif()

    set_target_properties(_fulmen PROPERTIES
        PREFIX ""
        SUFFIX "${PYTHON_EXT_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/fulmen"
    )
    set_target_properties(cwheel_probe PROPERTIES
        PREFIX ""
        SUFFIX "${PYTHON_EXT_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    )

    add_custom_command(TARGET _fulmen POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/python/fulmen" "${CMAKE_BINARY_DIR}/python/fulmen"
    )

    add_test(
        NAME fulmen_conformance_tests
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fluxjit.py
    )
    add_test(
        NAME wheel_compat_tests
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python
                ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_wheel_compat.py
    )
endif()

add_library(bench_cpp_ref SHARED benchmarks/cpp_baseline.cpp)
target_compile_options(bench_cpp_ref PRIVATE -O3)
