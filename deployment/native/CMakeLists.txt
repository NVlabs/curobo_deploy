# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(robot-camera-probe camera_probe.cpp)
target_compile_features(robot-camera-probe PRIVATE cxx_std_17)
target_compile_options(robot-camera-probe PRIVATE -Wall -Wextra -Werror)
install(TARGETS robot-camera-probe RUNTIME DESTINATION bin)
