// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <robot_deploy/raw_stereo.h>
#include <robot_deploy/controller_client.h>
#include <robot_deploy/deployment_controls.h>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>
namespace robot_deploy {
using ObjectId = std::int32_t;
using PlanToken = std::uint64_t;
struct ObjectStatus {
  ObjectId id{-1};
  int instance_slot{}, class_id{};
  std::array<float, 6> bounds{};
};
struct DeploymentStatus {
  std::string phase{"starting"}, error, bundle_identity, attachment_source, run_record;
  std::string latency_record;
  std::string last_stereo_capture;
  ExecutionMode mode{ExecutionMode::Preview};
  PlanToken pending_plan{};
  ControllerStatus controller;
  std::vector<ObjectStatus> objects;
  std::vector<std::vector<float>> detection_regions;
  std::vector<std::array<float, 9>> camera_intrinsics;
  PerceptionSettings perception;
  ViewSettings view;
  PlanningSettings planning;
  ExecutionSpeeds speeds;
  std::array<float, 16> drop_pose{}, tool_pose{};
  std::array<float, 7> measured_joints{};
  std::array<float, 3> volume_dimensions{}, volume_origin{};
  std::array<int, 3> esdf_shape{};
  std::uint64_t frame{}, scene_generation{}, rejected_frames{}, dropped_views{};
  std::uint64_t view_revision{}, planning_scene_generation{};
  bool planning_active{};
  bool busy{};
  PlanToken pose_preview_token{};
  bool pose_preview_valid{};
  std::array<float, 7> pose_preview_joints{};
  std::string pose_preview_error;
  std::uint64_t perception_calls{}, mapping_calls{}, esdf_calls{}, grasp_calls{}, planning_calls{}, ik_calls{};
  int camera_count{}, occupied_voxels{}, attachment_points{};
  int camera_fps{};
  double rgb_to_esdf_ms{-1.}, camera_to_esdf_ms{-1.}, rgb_queue_age_ms{-1.};
  double rgb_to_inference_ms{-1.}, inference_to_mapping_ms{-1.}, mapping_to_esdf_ms{-1.};
  float esdf_ms{};
  bool ready{}, active{}, automatic{}, single_pick{}, retiming_enabled{true};
  float inference_ms{}, mapping_ms{}, grasp_ms{}, planning_ms{};
};
struct ImageView {
  const std::uint8_t* rgb{};
  const std::uint8_t* rgba{};
  const std::uint8_t* rgba_clockwise{};
  const std::uint32_t* mask_clockwise{};
  const float* depth{};
  int width{1280}, height{720};
  const float* boxes_clockwise{};
  const std::uint8_t* boxes_rgba{};
  int box_count{};
  int rotation_quarters{};
};
struct FrameView {
  struct Buffer {
    std::string name, dtype;
    const void* pointer{};
    std::vector<std::int64_t> shape;
    std::size_t bytes{};
  };
  std::uint64_t frame{};
  PerceptionSettings perception;
  std::vector<ImageView> images;
  const float* preview_joints{};
  int preview_steps{};
  std::vector<float> preview_phase_dt;
  std::uint64_t preview_generation{};
  const float* voxels{};
  const std::uint8_t* voxel_rgba{};
  int voxel_count{};
  const float* slice_voxels{};
  const std::uint8_t* slice_rgba{};
  int slice_count{};
  std::vector<Buffer> visual_buffers;
};
// Immutable completed CUDA snapshot. Retaining a lease cannot delay control or
// overwrite an older snapshot. Slow consumers cause visualization updates to drop.
class FrameLease {
 public:
  FrameLease() = default;
  explicit operator bool() const { return bool(owner_); }
  const FrameView& view() const { return view_; }

 private:
  friend class Deployment;
  FrameView view_;
  std::shared_ptr<const void> owner_;
};
class Deployment final {
 public:
  explicit Deployment(const std::filesystem::path& bundle,
                      ExecutionMode mode = ExecutionMode::Preview);
  ~Deployment();
  Deployment(const Deployment&) = delete;
  Deployment& operator=(const Deployment&) = delete;
  void set_speeds(ExecutionSpeeds speeds);
  // Idle-only, asynchronous; invalidates prepared plans and rebuilds the scene.
  void set_perception(const std::vector<std::vector<float>>& regions,
                      const std::optional<PerceptionSettings>& settings = std::nullopt);
  // Display updates preserve prepared plans and collision geometry.
  void set_view(const ViewSettings& settings);
  void set_planning(const PlanningSettings& settings);
  void clear_plan();
  void set_gripper(bool closed);
  void clear_attachment();
  void set_drop_pose(const std::array<float, 16>& robot_from_tool);
  void capture_stereo();
  // Recording controls are independent of prepared plans and active motion.
  void set_task_recording(bool enabled);
  void set_raw_stereo_recording(bool enabled);
  void set_raw_stereo_recording(bool enabled, unsigned fps);
  std::optional<RawStereoFrame> take_raw_stereo();
  std::uint64_t raw_stereo_dropped() const;
  std::string raw_stereo_metadata() const;
  PlanToken prepare_home();
  PlanToken prepare_pose(const std::array<float, 16>& robot_from_tool, bool drop_goalset = false);
  PlanToken prepare_pick(ObjectId object);
  PlanToken preview_pose(const std::array<float, 16>& robot_from_tool);
  void execute(PlanToken plan);
  void start_auto();
  void finish_auto();
  PlanToken prepare_random_pick();
  void go_home();
  void save_settings(const std::filesystem::path& path, const std::string& json);
  void stop();
  void reset_fault();
  DeploymentStatus status() const;
  FrameLease acquire_view() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace robot_deploy
