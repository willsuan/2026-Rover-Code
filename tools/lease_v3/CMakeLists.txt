cmake_minimum_required(VERSION 3.16)
project(lease_v3 LANGUAGES CXX)

add_library(lease_v3 INTERFACE)
target_include_directories(lease_v3 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(lease_v3 INTERFACE cxx_std_17)
add_executable(lease_check check.cpp)
target_link_libraries(lease_check PRIVATE lease_v3)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(lease_check PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Werror)
endif()
include(CTest)
if(BUILD_TESTING)
  add_test(NAME lease_boundaries COMMAND lease_check)
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
  add_test(NAME lease_parity COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_CURRENT_SOURCE_DIR}/parity.py $<TARGET_FILE:lease_check>)
endif()

set(ROVER_V2_ROOT "" CACHE PATH "Optional separate v2 rover_control source tree")
if(ROVER_V2_ROOT)
  add_executable(legacy_trace legacy.cpp
    "${ROVER_V2_ROOT}/src/command_client.cpp"
    "${ROVER_V2_ROOT}/src/controller.cpp"
    "${ROVER_V2_ROOT}/src/protocol.cpp"
    "${ROVER_V2_ROOT}/src/safety.cpp"
    "${ROVER_V2_ROOT}/src/shaping.cpp")
  target_link_libraries(legacy_trace PRIVATE lease_v3)
  target_include_directories(legacy_trace PRIVATE "${ROVER_V2_ROOT}/include")
  if(BUILD_TESTING)
    add_test(NAME legacy_trace COMMAND legacy_trace)
  endif()
endif()
