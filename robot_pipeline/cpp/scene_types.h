// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "native_tensor.h"
#include <array>
#include <robot_deploy/execution.h>
namespace robot_deploy::scene_native {
using native::DeviceTensor;
using native::HostView;
using native::TensorSet;
struct MappingStats {
  int frame{}, occupied_voxels{}, required_voxels{};
  bool truncated{}, planning_buffer_in_esdf_graph{}, esdf_updated{};
  float total_ms{}, tsdf_ms{}, esdf_ms{}, input_pack_ms{};
  double usb_read_to_planning_esdf_ms{}, inference_to_mapping_ms{}, mapping_to_planning_esdf_ms{};
  std::int64_t planning_esdf_ready_ns{};
  TensorSet buffers;
};
struct SelectedInstance {
  float selection_distance_m{};
  int instance_slot{}, track_id{-1}, total_voxels{}, foreground_voxels{}, sampled_points{};
  std::array<float, 4> semantic_probabilities{};
  DeviceTensor points;
};
struct MotionConfig {
  int joint_count{}, trajectory_steps{}, phase_count{}, maximum_grasps{},
      attachment_sphere_capacity{};
  std::array<float, 16> world_from_robot{};
  DeviceTensor default_joint_position;
};
struct GraspPlan {
  int status{}, goalset_index{-1};
  float other_objects_esdf_stream_ms{}, full_esdf_stream_ms{}, esdf_build_wall_ms{}, elapsed_ms{};
  std::array<std::uint8_t, 3> phase_success{}, used_rrt{};
  std::array<float, 3> trajectory_dt{};
  std::array<std::int32_t, 3> rrt_iterations{};
  TensorSet buffers;
};
struct SimplePlan {
  bool success{}, used_rrt{};
  int rrt_iterations{}, planning_attempts{}, drop_goal_count{}, drop_goal_index{-1};
  float cost{}, collision_cost{}, trajectory_dt{}, position_error{}, orientation_error{},
      elapsed_ms{};
  std::string failure_stage;
  TensorSet buffers;
};
struct AttachmentStatus {
  std::string state, evidence_source;
  int instance_slot{}, track_id{-1}, point_count{}, gathered_point_count{},
      voxel_point_count{}, sphere_count{}, attached_detection_count{};
  bool voxel_evaluated{};
};
struct Instance {
  int track_id{}, slot{}, class_id{};
  std::array<float, 6> bounds{};
};
struct TaskObservation {
  std::int64_t timestamp_ns{};
  std::vector<Instance> instances;
};
struct DropGoalset {
  std::size_t goal_count{};
  std::vector<std::array<float, 16>> robot_from_goals;
  std::uint64_t esdf_generation{};
  float elapsed_ms{};
};
struct SceneConfig {
  int camera_count{}, instance_grid_size{};
  std::array<int, 2> image_shape{};
  std::array<int, 3> esdf_shape{};
  std::array<float, 3> volume_dimensions{}, origin{};
  float voxel_size{}, esdf_voxel_size{}, minimum_tsdf_weight{}, decay_factor{},
      frustum_decay_factor{}, accumulator_w_max{};
  std::vector<std::string> semantic_classes;
  std::string planning_excludes_class;
};
struct HostTensor {
  std::vector<std::int64_t> shape;
  std::string dtype;
  std::vector<std::uint8_t> bytes;
};
using HostTensors = std::map<std::string, HostTensor>;
struct GatherDebug {
  HostTensors arrays;
  AttachmentStatus status;
  std::uint64_t tsdf_generation{}, esdf_generation{};
};
struct DownloadedPlan {
  HostTensors arrays;
  std::vector<float> trajectory_dt;
  std::vector<RetimedMotionPhase> retimed_phases;
};
struct GraspPreview {
  DeviceTensor positions;
  std::vector<float> phase_dt;
};
}  // namespace robot_deploy::scene_native
