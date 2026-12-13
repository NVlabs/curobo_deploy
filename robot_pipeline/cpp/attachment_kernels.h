// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mapping_kernels.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace robot_deploy {
// Extra perception-only tolerance; never enlarge planning collision spheres.
inline constexpr float kPerceptionSpherePadding = 0.005F;
// Project the fixed base cuboid [-10,10] x [-15,15] x [0,18] cm into RGB.
// Perception only: does not modify URDF/planning collision geometry.
void launch_robot_base_cuboid_mask(const float* camera_from_robot,
    const float* intrinsics, const float* enabled, int height, int width,
    float* probability, float* logits, std::uint8_t* geometry_mask,
    cudaStream_t stream);
// Depth points inside collision spheres; output is camera-major, depth composite.
void launch_depth_sphere_mask(const float* spheres, int sphere_count,
    const float* camera_from_frame, const float* intrinsics, int intrinsics_stride,
    const float* depth, int cameras, int height, int width, float padding,
    const float* enabled, std::uint8_t* mask, cudaStream_t stream);
void launch_attachment_camera_transforms(const float* camera_from_world,
    const float* world_from_robot, const float* tool_position,
    const float* tool_quaternion, int cameras, float* camera_from_tool,
    cudaStream_t stream);

// Eight floats per instance: world min/max, object pixel count, reserved count.
void launch_task_bounds(const float* depth_batch, const void* semantics,
    const std::uint8_t* instances, const float* intrinsics,
    const float* camera_positions, const float* camera_quaternions,
    int cameras, int height, int width, float* bounds, cudaStream_t stream);

void launch_attachment_tip_seeds(const float* tips, const int* tip_links,
    const float* positions, const float* rotations, const float* tool_position,
    const float* tool_quaternion, float* points, float* seed_bounds, float* bounds,
    int* count, cudaStream_t stream);
void launch_gather_attachment_neighbors(const float* voxels, const void* semantics,
    int voxel_count, const float* tool_position, const float* tool_quaternion,
    const float* world_from_robot, const float* seed_bounds, int seed_count,
    float radius, int capacity, float* points, float* bounds, int* count,
    std::uint8_t* selected, float maximum_expansion, cudaStream_t stream);

void launch_compose_attachment_transform(
    const float* world_from_source, const float* source_from_tool,
    float* world_from_tool, cudaStream_t stream);

void launch_prepare_attachment_points(
    const float* world_points, int point_count, const float* world_from_tool,
    float* tool_points, float* tool_aabb, cudaStream_t stream);

// Cube axes in tool coordinates, from a world-from-tool transform or measured FK.
void launch_attachment_voxel_rotation(const float* world_from_frame,
    const float* robot_from_tool_quaternion, float* tool_from_world_rotation,
    cudaStream_t stream);


void launch_flag_attached_detections(
    MappingSegmentationInput segmentation, const std::uint8_t* held_payload_mask,
    int camera_count, int height, int width, std::uint8_t* detection_flags,
    std::int32_t* attached_detection_count, cudaStream_t stream);

void launch_pack_attachment_voxels(
    const float* tool_points, int point_count,
    const float* robot_from_tool_position,
    const float* robot_from_tool_quaternion,
    const float* world_from_robot, float voxel_size, int output_offset,
    float* voxels, std::uint8_t* rgba, void* semantic_probabilities_fp16,
    std::uint8_t* instance_slots, cudaStream_t stream);

}  // namespace robot_deploy
