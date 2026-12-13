// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "motion_kernels.h"

#include <cmath>

namespace robot_deploy {
namespace {

constexpr int kThreads = 128;

__device__ void rotation_to_quaternion(const float* rotation,
                                       float* quaternion) {
  const float trace = rotation[0] + rotation[4] + rotation[8];
  if (trace > 0.0F) {
    const float scale = 2.0F * sqrtf(trace + 1.0F);
    quaternion[0] = 0.25F * scale;
    quaternion[1] = (rotation[7] - rotation[5]) / scale;
    quaternion[2] = (rotation[2] - rotation[6]) / scale;
    quaternion[3] = (rotation[3] - rotation[1]) / scale;
  } else if (rotation[0] > rotation[4] && rotation[0] > rotation[8]) {
    const float scale = 2.0F * sqrtf(1.0F + rotation[0] - rotation[4] -
                                    rotation[8]);
    quaternion[0] = (rotation[7] - rotation[5]) / scale;
    quaternion[1] = 0.25F * scale;
    quaternion[2] = (rotation[1] + rotation[3]) / scale;
    quaternion[3] = (rotation[2] + rotation[6]) / scale;
  } else if (rotation[4] > rotation[8]) {
    const float scale = 2.0F * sqrtf(1.0F + rotation[4] - rotation[0] -
                                    rotation[8]);
    quaternion[0] = (rotation[2] - rotation[6]) / scale;
    quaternion[1] = (rotation[1] + rotation[3]) / scale;
    quaternion[2] = 0.25F * scale;
    quaternion[3] = (rotation[5] + rotation[7]) / scale;
  } else {
    const float scale = 2.0F * sqrtf(1.0F + rotation[8] - rotation[0] -
                                    rotation[4]);
    quaternion[0] = (rotation[3] - rotation[1]) / scale;
    quaternion[1] = (rotation[2] + rotation[6]) / scale;
    quaternion[2] = (rotation[5] + rotation[7]) / scale;
    quaternion[3] = 0.25F * scale;
  }
  const float inverse_norm = rsqrtf(
      fmaxf(quaternion[0] * quaternion[0] +
                quaternion[1] * quaternion[1] +
                quaternion[2] * quaternion[2] +
                quaternion[3] * quaternion[3],
            1.0e-12F));
#pragma unroll
  for (int index = 0; index < 4; ++index) quaternion[index] *= inverse_norm;
}

__global__ void pack_pose_goals_kernel(const float* source_from_goal,
                                        const float* robot_from_source,
                                        int grasp_count, int goal_capacity, float* positions,
                                        float* quaternions) {
  const int grasp = blockIdx.x * blockDim.x + threadIdx.x;
  if (grasp >= goal_capacity) return;
  // Repeat only qualifying input goals, preserving their original indices.
  const float* local = source_from_goal + (grasp % grasp_count) * 16;
  float rotation[9];
#pragma unroll
  for (int row = 0; row < 3; ++row) {
#pragma unroll
    for (int column = 0; column < 3; ++column) {
      float value = 0.0F;
#pragma unroll
      for (int inner = 0; inner < 3; ++inner) {
        value = fmaf(robot_from_source[row * 4 + inner],
                     local[inner * 4 + column], value);
      }
      rotation[row * 3 + column] = value;
    }
    float translation = robot_from_source[row * 4 + 3];
#pragma unroll
    for (int inner = 0; inner < 3; ++inner) {
      translation = fmaf(robot_from_source[row * 4 + inner],
                         local[inner * 4 + 3], translation);
    }
    positions[grasp * 3 + row] = translation;
  }
  rotation_to_quaternion(rotation, quaternions + grasp * 4);
}

}  // namespace

void launch_pack_pose_goals(const float* source_from_goal,
                            const float* robot_from_source,
                            int goal_count, int goal_capacity, float* positions,
                            float* quaternions_wxyz,
                            cudaStream_t stream) {
  pack_pose_goals_kernel<<<(goal_capacity + kThreads - 1) / kThreads,
                            kThreads, 0, stream>>>(
      source_from_goal, robot_from_source, goal_count, goal_capacity, positions,
      quaternions_wxyz);
}

__global__ void expand_arm_trajectory(const float* arm, const float* gripper,
                                      float* full, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 7) return;
  const int joint = i % 7;
  full[i] = joint < 6 ? arm[(i / 7) * 6 + joint]
                      : (gripper ? *gripper : 0.0F);
}

void launch_expand_arm_trajectory(const float* arm, const float* gripper,
                                 float* full, int rows, cudaStream_t stream) {
  expand_arm_trajectory<<<(rows * 7 + 255) / 256, 256, 0, stream>>>(
      arm, gripper, full, rows);
}

__global__ void preserve_configuration_hold(
    const float* start, const float* goal, float* knots, int knot_count,
    float* positions, float* velocities, float* accelerations, float* jerks,
    int rows) {
  __shared__ int moving;
  if (threadIdx.x == 0) moving = 0;
  __syncthreads();
  for (int j = threadIdx.x; j < 6; j += blockDim.x) {
    if (!isfinite(start[j]) || start[j] != goal[j]) atomicOr(&moving, 1);
  }
  // An equal goal may still have a real out-and-back trajectory. Do not erase
  // it, invalid output, or meaningful derivatives. Only roundoff may be removed.
  for (int i = threadIdx.x; i < rows * 6; i += blockDim.x) {
    if (!isfinite(positions[i]) || !isfinite(velocities[i]) ||
        !isfinite(accelerations[i]) || !isfinite(jerks[i]) ||
        fabsf(positions[i] - start[i % 6]) > 1.e-6F ||
        fabsf(velocities[i]) > 1.e-5F || fabsf(accelerations[i]) > 1.e-3F) {
      atomicOr(&moving, 1);
    }
  }
  __syncthreads();
  if (moving) return;
  for (int i = threadIdx.x; i < rows * 6; i += blockDim.x) {
    positions[i] = start[i % 6];
    velocities[i] = accelerations[i] = jerks[i] = 0.0F;
  }
  for (int i = threadIdx.x; i < knot_count * 6; i += blockDim.x) {
    knots[i] = start[i % 6];
  }
}

void launch_preserve_configuration_hold(
    const float* start, const float* goal, float* knots, int knot_count,
    float* positions, float* velocities, float* accelerations, float* jerks,
    int rows, cudaStream_t stream) {
  preserve_configuration_hold<<<1, 256, 0, stream>>>(
      start, goal, knots, knot_count, positions, velocities, accelerations,
      jerks, rows);
}

}  // namespace robot_deploy
