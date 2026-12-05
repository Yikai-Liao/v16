cmake_minimum_required(VERSION 3.20)
project(fulmen VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -O3)
find_package(Threads REQUIRED)

find_path(HWY_INCLUDE_DIR NAMES hwy/highway.h HINTS /opt/homebrew/include /usr/local/include)
find_library(HWY_LIBRARY NAMES hwy HINTS /opt/homebrew/lib /usr/local/lib)
find_library(HWY_CONTRIB_LIBRARY NAMES hwy_contrib HINTS /opt/homebrew/lib /usr/local/lib)
if(NOT HWY_INCLUDE_DIR OR NOT HWY_LIBRARY OR NOT HWY_CONTRIB_LIBRARY)
    message(FATAL_ERROR "Google Highway (hwy + hwy_contrib) not found")
endif()

find_path(PULSEGC_INCLUDE_DIR NAMES pulse/pulse_gc.hpp
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pulsegc/include
          ${CMAKE_CURRENT_SOURCE_DIR}/../pulsegc/include
          /opt/homebrew/include /usr/local/include)

add_library(fulmen_substrate STATIC
    src/substrate/arch_traits.cpp
    src/substrate/diag_ledger.cpp
    src/substrate/executable_pool.cpp
    src/substrate/hwy_kernels.cpp
    src/substrate/unified64_emitter.cpp
)
target_include_directories(fulmen_substrate PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(fulmen_substrate SYSTEM PRIVATE ${HWY_INCLUDE_DIR})
if(PULSEGC_INCLUDE_DIR)
    message(STATUS "fulmen: Integrating PulseGC from ${PULSEGC_INCLUDE_DIR}")
    target_include_directories(fulmen_substrate SYSTEM PRIVATE ${PULSEGC_INCLUDE_DIR})
    target_compile_definitions(fulmen_substrate PRIVATE FULMEN_HAS_PULSEGC=1 PULSE_DISABLE_GLOBAL_NEW_OVERRIDE=1)
endif()
target_link_libraries(fulmen_substrate PRIVATE Threads::Threads ${HWY_LIBRARY} ${HWY_CONTRIB_LIBRARY})

enable_testing()
add_executable(test_substrate tests/test_substrate.cpp)
target_link_libraries(test_substrate PRIVATE fulmen_substrate)
add_test(NAME substrate_unit_tests COMMAND test_substrate)

find_program(PYTHON3_EXECUTABLE NAMES python3.14 python3 HINTS /opt/homebrew/bin /usr/local/bin REQUIRED)
execute_process(COMMAND ${PYTHON3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('include'), end='')" OUTPUT_VARIABLE PYTHON_INCLUDE_DIR)
execute_process(COMMAND ${PYTHON3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'), end='')" OUTPUT_VARIABLE PYTHON_EXT_SUFFIX)

add_library(_fulmen MODULE
    src/pyjit/fast_sort.cpp
    src/pyjit/flat_ssa.cpp
    src/pyjit/fulmen_module.cpp
)
target_include_directories(_fulmen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(_fulmen SYSTEM PRIVATE ${PYTHON_INCLUDE_DIR})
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
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/python/fluxjit.py" "${CMAKE_BINARY_DIR}/python/fluxjit.py"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/python/fulmen_autoload.pth" "${CMAKE_BINARY_DIR}/python/fulmen_autoload.pth"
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

add_library(bench_cpp_ref SHARED benchmarks/cpp_baseline.cpp)
target_compile_options(bench_cpp_ref PRIVATE -O3)
