cmake_minimum_required(VERSION 3.16)
project(stereo_preview LANGUAGES CXX)
include(CTest)

add_library(terrain_projection INTERFACE)
target_include_directories(terrain_projection INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(terrain_projection INTERFACE cxx_std_17)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  # Preserve the arithmetic on either side of observation thresholds.
  target_compile_options(terrain_projection INTERFACE
    -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off)
endif()

option(STEREO_PREVIEW_PYTHON "Build NumPy adapter" ON)
if(STEREO_PREVIEW_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_stereo_preview MODULE binding.cpp)
  target_link_libraries(_stereo_preview PRIVATE terrain_projection)
endif()

if(BUILD_TESTING)
  add_executable(test_projection test_projection.cpp)
  target_link_libraries(test_projection PRIVATE terrain_projection)
  add_test(NAME projection COMMAND test_projection)
endif()
