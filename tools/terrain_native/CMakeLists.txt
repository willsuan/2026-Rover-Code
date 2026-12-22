cmake_minimum_required(VERSION 3.16)
project(rover_terrain LANGUAGES CXX)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_rover_astar MODULE search.cpp)
target_compile_features(_rover_astar PRIVATE cxx_std_17)
# Preserve the reference operation order even when the compiler supports FMA.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(_rover_astar PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
endif()
