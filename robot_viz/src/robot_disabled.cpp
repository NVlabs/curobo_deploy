// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "viz/robot.hpp"
#include "robot_support.hpp"

namespace viz {

bool has_curobo() noexcept { return false; }

// Keep the joint-input API linkable in a scene-only build. No model can be
// constructed; unsupported operations fail without loading a CUDA/FK runtime.
class Robot::Impl {};

Robot::Robot(Viewer&, RobotConfig) { detail::curobo_unavailable(); }
Robot::~Robot() = default;
std::size_t Robot::joint_count() const noexcept { return 0; }
std::size_t Robot::link_count() const noexcept { return 0; }
std::size_t Robot::trajectory_steps() const noexcept { return 0; }
const std::vector<std::string>& Robot::joint_names() const noexcept {
  static const std::vector<std::string> empty;
  return empty;
}
const std::vector<std::string>& Robot::link_names() const noexcept {
  return joint_names();
}
std::array<float, 16> Robot::link_transform(std::size_t, cudaStream_t) const {
  detail::curobo_unavailable();
}
void Robot::set_world_from_robot(const std::array<float, 16>&, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_state(RobotJointStateView, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_target(RobotJointStateView, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_trajectory(RobotJointTrajectoryView, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_state_host(const float*, std::size_t, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_target_host(const float*, std::size_t, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_trajectory_host(const float*, std::size_t, std::size_t, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::set_spheres_visible(bool, cudaStream_t) {
  detail::curobo_unavailable();
}
void Robot::clear_state() { detail::curobo_unavailable(); }
void Robot::clear_trajectory() { detail::curobo_unavailable(); }

}  // namespace viz
