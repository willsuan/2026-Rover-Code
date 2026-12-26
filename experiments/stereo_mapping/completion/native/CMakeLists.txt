cmake_minimum_required(VERSION 3.21)
project(stereo_completion_cpu LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_completion_cpu MODULE NO_EXTRAS mixture.cpp)
target_compile_features(_completion_cpu PRIVATE cxx_std_17)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(_completion_cpu PRIVATE
    -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off)
elseif(MSVC)
  target_compile_options(_completion_cpu PRIVATE /fp:strict)
endif()
