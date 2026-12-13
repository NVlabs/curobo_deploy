# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

project(robot_controllers VERSION 0.1.0 LANGUAGES CXX)

install(FILES LICENSE THIRD_PARTY_NOTICES.md
        DESTINATION share/licenses/robot_controllers)

option(YAM_BUILD_TESTS "Build controller unit tests" ON)
if(YAM_BUILD_TESTS)
  enable_testing()
endif()

# yam_controller owns the complete production build and brings in the generic
# robot_control library exactly once.
add_subdirectory(yam_controller)
