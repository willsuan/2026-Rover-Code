# Disconnected host tests only. This tree has no ROS or device drivers.
cmake_minimum_required(VERSION 3.21)
project(rover_offline LANGUAGES CXX)
include(CTest)
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

set(ROVER_TIMING ON CACHE BOOL "Build offline pipe checks")
foreach(component IN ITEMS
    contact_sampling corridor_sweep ground_alignment lease_v3 response_native
    stereo_native stereo_preview stereo_window survey_native terrain_native world_native)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../${component}" "${component}")
endforeach()
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/action_latents/efficient" future_inputs)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/action_latents/identification" rate_sampler)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/track_transfer/native" recorded_motion)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_odometry/trails" stereo_patch)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_odometry/bearing_light" stereo_bearing)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_mapping/cpu" stereo_mapping)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_mapping/surfaces" surface_checks)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_mapping/surfaces/visibility" ray_visibility)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/stereo_mapping/completion/native" completion_cpu)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/swept_clearance" swept_clearance)
