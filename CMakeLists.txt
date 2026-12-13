# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)
project(curobo_deploy VERSION 0.1.0 LANGUAGES CXX)

install(FILES LICENSE LICENSE_ASSETS THIRD_PARTY_NOTICES.md
        DESTINATION share/licenses/curobo_deploy)

include(CTest)
add_subdirectory(deployment/native)
install(PROGRAMS deployment/start.py DESTINATION bin RENAME robot-launcher)
install(PROGRAMS deployment/start_calibration.py DESTINATION bin RENAME robot-camera-calibration)
install(DIRECTORY deployment/curobo_launcher DESTINATION .
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
option(CUROBO_DEPLOY_BUILD_CONTROLLERS "Build the independent CPU controller daemon" ON)
option(CUROBO_DEPLOY_BUILD_PIPELINE "Build the native deployment pipeline" ON)
option(CUROBO_DEPLOY_BUILD_VIZ "Build the independent visualization library" ON)

if(CUROBO_DEPLOY_BUILD_CONTROLLERS)
  option(YAM_BUILD_TESTS "Build controller tests" "${BUILD_TESTING}")
  add_subdirectory(robot_controllers)
endif()
if(CUROBO_DEPLOY_BUILD_PIPELINE)
  add_subdirectory(robot_pipeline)
endif()
if(CUROBO_DEPLOY_BUILD_VIZ)
  option(VIZ_WITH_CUROBO "Enable articulated robots with cuRobo GPU kinematics" ON)
  set(CUROBO_DEPLOY_ROBOT_VIZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/robot_viz"
      CACHE PATH "Path to the independent robot_viz project")
  if(NOT EXISTS "${CUROBO_DEPLOY_ROBOT_VIZ_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
        "CUROBO_DEPLOY_ROBOT_VIZ_ROOT must point to a robot_viz project containing CMakeLists.txt")
  endif()
  if(DEFINED ROBOT_PIPELINE_CUROBO_ROOT)
    set(VIZ_CUROBO_ROOT "${ROBOT_PIPELINE_CUROBO_ROOT}"
        CACHE PATH "Path to the shared cuRobo checkout" FORCE)
  endif()
  add_subdirectory("${CUROBO_DEPLOY_ROBOT_VIZ_ROOT}"
      "${CMAKE_CURRENT_BINARY_DIR}/robot_viz")
endif()
