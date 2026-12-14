# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(inferssd-magi2 LANGUAGES C CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The MAGI-2 integration requires the Linux CUDA runtime")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
    RESULT_VARIABLE torch_status OUTPUT_VARIABLE torch_headers OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT torch_status EQUAL 0)
    message(FATAL_ERROR "Configure with the Python interpreter from the MAGI-2 environment")
endif()
# Use the same host budget, expert cache and Linux reader as the native engine.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../ggml" ggml EXCLUDE_FROM_ALL)
Python3_add_library(_magi2_ssd MODULE reader.cpp)
target_link_libraries(_magi2_ssd PRIVATE ggml-ssd-host ggml-ssd-linux-ring)
target_include_directories(_magi2_ssd PRIVATE "${torch_headers}")
target_compile_features(_magi2_ssd PRIVATE cxx_std_17)
