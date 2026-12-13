// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

namespace robot_deploy {
// Restore the controller/viewer's seventh joint without optimizing it.
void launch_expand_arm_trajectory(const float* arm, const float* gripper,
                                 float* full, int rows, cudaStream_t stream);

// Remove spline roundoff only for an already-stationary, zero-distance arm plan.
void launch_preserve_configuration_hold(
    const float* start, const float* goal, float* knots, int knot_count,
    float* positions, float* velocities, float* accelerations, float* jerks,
    int rows, cudaStream_t stream);

void launch_pack_pose_goals(const float* source_from_goal,
                            const float* robot_from_source,
                            int goal_count, int goal_capacity, float* positions,
                            float* quaternions_wxyz,
                            cudaStream_t stream);

}  // namespace robot_deploy
