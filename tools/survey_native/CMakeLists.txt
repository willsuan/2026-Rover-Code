cmake_minimum_required(VERSION 3.16)
project(survey_native LANGUAGES CXX)
include(CTest)

add_library(survey INTERFACE)
target_compile_features(survey INTERFACE cxx_std_17)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(survey INTERFACE
    -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off)
endif()

option(SURVEY_PYTHON "Build the NumPy adapter" ON)
if(SURVEY_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_survey_native MODULE binding.cpp)
  target_link_libraries(_survey_native PRIVATE survey)
endif()

if(BUILD_TESTING)
  add_executable(test_survey test_survey.cpp)
  target_link_libraries(test_survey PRIVATE survey)
  add_test(NAME survey_geometry COMMAND test_survey)
endif()
