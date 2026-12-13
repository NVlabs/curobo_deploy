// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>
#include <scenefields_mapper_runtime/api.h>

#include <cstdint>

namespace robot_deploy {

// Copy a display-only trajectory while holding the measured gripper position.
void launch_task_preview(const float* plan, const float* current, float* preview, int rows, cudaStream_t stream);
// Separate visualization copy: approach, insert, close at grasp, retract.
void launch_grasp_preview(const float* plan, float* preview, int steps,
                          float open_position, float closed_position,
                          cudaStream_t stream);

struct MappingSegmentationInput {
  const float* boxes_xyxy;
  const float* scores;
  const std::int32_t* valid;
  const std::int32_t* class_ids;
  const std::int32_t* track_ids;
  const float* roi_probabilities;
  const float* robot_score;
  const float* robot_probability;
  // Side-by-side input image layout, matching robot_probability.
  const std::uint8_t* robot_geometry_mask;
  const std::uint8_t* held_payload_mask;
  const std::uint8_t* attached_detection_flags;
  int detection_capacity;
  int roi_size;
  float object_score_threshold;
  float robot_score_threshold;
};

void launch_update_instance_registry(
    MappingSegmentationInput segmentation, int frame_index,
    std::int32_t* slot_track_ids, std::int32_t* slot_last_seen,
    std::uint8_t* detection_slots, std::uint8_t* recycled_slots,
    SceneFieldsMapperDeviceView mapper, cudaStream_t stream, int protected_slot = 0);

void launch_pack_mapping_frame(
    const std::uint8_t* composite_rgb, const float* composite_depth,
    MappingSegmentationInput segmentation, int camera_count, int height,
    int width, std::uint8_t* rgb_batch, float* depth_batch,
    void* semantic_probabilities_fp16, std::uint8_t* instance_slots,
    const std::uint8_t* detection_slots, cudaStream_t stream);

void launch_pack_mapping_voxels(
    const float* centers, const std::int32_t* pool_indices, int count,
    SceneFieldsMapperDeviceView mapper, const std::int32_t* instance_track_ids,
    int display_mode, int probability_class,
    float* voxels, std::uint8_t* rgba, void* semantic_probabilities_fp16,
    std::uint8_t* instance_slots, cudaStream_t stream);

void launch_find_nearest_object_voxel(
    const float* voxels, const std::uint8_t* instance_slots,
    const void* semantic_probabilities_fp16, float3 world_position, int count,
    float maximum_distance, std::uint64_t* nearest_candidate,
    cudaStream_t stream);

void launch_count_selected_instance_voxels(
    const std::uint8_t* instance_slots,
    const void* semantic_probabilities_fp16,
    const std::int32_t* slot_track_ids,
    const std::uint64_t* nearest_candidate, int count,
    std::int32_t* total_count, std::int32_t* foreground_count,
    float* semantic_sums,
    std::uint8_t* selected_slot, std::int32_t* selected_track_id,
    cudaStream_t stream);

int esdf_slice_voxel_count(const SceneFieldsMapperDeviceView& mapper, int axis);

void launch_pack_esdf_slice(SceneFieldsMapperDeviceView mapper, int axis,
                            int slice_index, float distance_range,
                            float* voxels, std::uint8_t* rgba,
                            cudaStream_t stream);

}  // namespace robot_deploy
