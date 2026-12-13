// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <robot_deploy/execution.h>

namespace curobo::robot {
class Scene;
}

namespace robot_deploy {

struct MotionInfo {
  int joint_count{0};
  int trajectory_steps{0};
  int phase_count{3};
  int maximum_grasps{0};
};

struct GraspMotionOptions {
  float approach_offset{-0.15F};
  float lift_offset{-0.15F};
  bool lift_in_robot_z{false};
  bool double_pass_constrained_phases{false};
  bool objects_only_finger_collision{false};
};

struct GraspMotionResult {
  int status{0};
  int goalset_index{-1};
  std::array<std::uint8_t, 3> phase_success{};
  std::array<float, 3> trajectory_dt{};
  std::array<std::uint8_t, 3> used_rrt{};
  std::array<std::int32_t, 3> rrt_iterations{};
  float elapsed_ms{0.0F};
  const float* trajectory_positions{nullptr};
  const float* trajectory_velocities{nullptr};
  const float* trajectory_accelerations{nullptr};
  const float* default_joint_position{nullptr};
};

struct PoseMotionResult {
  bool success{false};
  float cost{0.0F};
  float collision_cost{0.0F};
  float trajectory_dt{0.0F};
  float position_error{0.0F};
  float orientation_error{0.0F};
  bool used_rrt{false};
  std::int32_t rrt_iterations{0};
  std::int32_t planning_attempts{0};
  float elapsed_ms{0.0F};
  const float* trajectory_positions{nullptr};
  const float* trajectory_velocities{nullptr};
  const float* trajectory_accelerations{nullptr};
  const float* default_joint_position{nullptr};
  int drop_goal_count{0};
  int drop_goal_index{-1};
  const char* failure_stage{""};
};

struct PoseIkPreview {
  bool success{false};
  std::array<float, 7> joints{};
};

struct ConfigurationMotionResult {
  bool success{false};
  float cost{0.0F};
  float collision_cost{0.0F};
  float trajectory_dt{0.0F};
  bool used_rrt{false};
  std::int32_t rrt_iterations{0};
  float elapsed_ms{0.0F};
  const float* trajectory_positions{nullptr};
  const float* trajectory_velocities{nullptr};
  const float* trajectory_accelerations{nullptr};
  const float* default_joint_position{nullptr};
};

class MotionRuntime final {
 public:
  MotionRuntime(const std::string& artifact_directory,
                const curobo::robot::Scene* scene,
                int maximum_grasps, cudaStream_t stream);
  ~MotionRuntime();

  MotionRuntime(const MotionRuntime&) = delete;
  MotionRuntime& operator=(const MotionRuntime&) = delete;

  const MotionInfo& info() const noexcept;
  void set_execution_speed_scale(float scale, float grasp_insertion_scale = 0.8F);
  std::vector<RetimedMotionPhase> download_retimed_phases(int phases) const;
  const float* default_joint_position() const noexcept;
  GraspMotionResult plan_grasp(
      const float* source_from_grasp, int grasp_count,
      const float* current_joint_position,
      const std::array<float, 16>& robot_from_source,
      const GraspMotionOptions& options);
  PoseMotionResult plan_pose(
      const std::array<float, 16>& robot_from_goal,
      const float* current_joint_position);
  PoseIkPreview preview_pose_ik(const std::array<float, 16>& robot_from_goal);
  std::vector<std::array<float, 16>> prepare_drop_goalset(
      const std::array<float, 16>& robot_from_goal, bool force = false);
  PoseMotionResult plan_drop_pose(
      const std::array<float, 16>& robot_from_goal,
      const float* current_joint_position);
  ConfigurationMotionResult plan_home(
      const float* current_joint_position);
  ConfigurationMotionResult plan_configuration(
      const float* goal_joint_position,
      const float* current_joint_position);
  void set_current_joint_position(const float* joint_position);
  const float* current_joint_position() const noexcept;
  const float* robot_from_tool_position() const noexcept;
  const float* robot_from_tool_quaternion() const noexcept;
  int attachment_sphere_capacity() const;
  void attach_payload(const std::vector<std::array<float, 4>>& spheres);
  void detach_payload();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace robot_deploy
