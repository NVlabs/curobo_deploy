// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace robot_deploy {
struct CalibrationMaps {
  int output_width{0};
  int output_height{0};
  int source_eye_width{0};
  int source_height{0};
  double fx{0.0};
  double fy{0.0};
  double cx{0.0};
  double cy{0.0};
  double baseline_m{0.0};
  std::vector<float> left_xy;
  std::vector<float> right_xy;
};

struct RobotKinematicsModel {
  std::uint32_t joint_count{0};
  std::uint32_t link_count{0};
  std::uint32_t sphere_count{0};
  std::string runtime_directory;
  std::vector<std::string> joint_names;
  std::vector<std::string> link_names;
  std::vector<float> reference_spheres;
  std::vector<std::int16_t> link_sphere_map;
};


CalibrationMaps load_calibration_maps(const std::filesystem::path& path);
RobotKinematicsModel load_robot_kinematics_model(const std::filesystem::path& path);
}  // namespace robot_deploy
