// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "viz/viewer.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace viz {

struct RobotJointStateView {
  const float* positions = nullptr;  // device float32 [joint_count]
  std::size_t joint_count = 0;
};

struct RobotJointTrajectoryView {
  const float* positions = nullptr;  // device float32 [step_count, joint_count]
  std::size_t step_count = 0;
  std::size_t joint_count = 0;
};

struct RobotConfig {
  std::string asset_path;
  // Fixed CUDA-graph capacity; each update may render any positive prefix.
  std::size_t trajectory_steps = 32;
  float trajectory_alpha = 0.12F;
  std::array<float, 16> world_from_robot{
      1.0F, 0.0F, 0.0F, 0.0F,
      0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F,
      0.0F, 0.0F, 0.0F, 1.0F};
};

// Requires has_curobo(); construction throws in a build without cuRobo.
// Single immutable robot model rendered by Viewer. cuRobo FK and 3x4-to-4x4
// conversion are captured as fixed-shape CUDA graphs. Viewer must outlive this
// object. Device joint inputs stay on the GPU through FK; host inputs are
// uploaded by the explicit host adapters.
class Robot {
 public:
  Robot(Viewer& viewer, RobotConfig config);
  ~Robot();

  Robot(const Robot&) = delete;
  Robot& operator=(const Robot&) = delete;
  Robot(Robot&&) = delete;
  Robot& operator=(Robot&&) = delete;

  std::size_t joint_count() const noexcept;
  std::size_t link_count() const noexcept;
  std::size_t trajectory_steps() const noexcept;
  const std::vector<std::string>& joint_names() const noexcept;
  const std::vector<std::string>& link_names() const noexcept;
  // Small inspection metadata from GPU FK; does not compute FK on the host.
  std::array<float, 16> link_transform(std::size_t link_index,
                                      cudaStream_t stream = nullptr) const;

  void set_world_from_robot(const std::array<float, 16>& transform,
                            cudaStream_t stream = nullptr);
  void set_state(RobotJointStateView state, cudaStream_t stream = nullptr);
  void set_target(RobotJointStateView state, cudaStream_t stream = nullptr);
  void set_trajectory(RobotJointTrajectoryView trajectory,
                      cudaStream_t stream = nullptr);
  void set_state_host(const float* positions, std::size_t joint_count,
                      cudaStream_t stream = nullptr);
  void set_target_host(const float* positions, std::size_t joint_count,
                       cudaStream_t stream = nullptr);
  void set_trajectory_host(const float* positions, std::size_t step_count,
                           std::size_t joint_count, cudaStream_t stream = nullptr);
  // Sphere geometry is supplied separately with Viewer::set_robot_spheres.
  void set_spheres_visible(bool visible, cudaStream_t stream = nullptr);
  void clear_state();
  void clear_trajectory();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace viz
