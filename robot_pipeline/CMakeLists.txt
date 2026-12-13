# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)

project(robot_pipeline VERSION 0.1.0 LANGUAGES CXX CUDA)

install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/robot_pipeline)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CTest)
option(ROBOT_PIPELINE_BUILD_PYTHON "Build viewer bindings" ON)
add_subdirectory(cpp)
if(ROBOT_PIPELINE_BUILD_PYTHON)
  install(DIRECTORY src/robot_pipeline/ DESTINATION robot_pipeline
          FILES_MATCHING PATTERN "*.py")
  install(FILES src/robot_pipeline/viewer_defaults.json DESTINATION robot_pipeline)
endif()
if(ROBOT_PIPELINE_BUILD_PYTHON)
  install(PROGRAMS tools/launch_native_viewer.py DESTINATION bin RENAME robot-pipeline-ui)
endif()
