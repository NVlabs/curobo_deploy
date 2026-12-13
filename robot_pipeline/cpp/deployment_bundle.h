// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <filesystem>
#include <string>
#include <map>
#include <vector>
namespace robot_deploy {
struct BundleCamera {
  std::string identity, device, usb_topology;
  std::filesystem::path rectification;
  std::array<float, 16> robot_from_camera{}, camera_from_robot{};
  std::array<float, 9> intrinsics{};
  float baseline{};
  std::map<std::string, int> camera_settings;
};
struct DeploymentBundle {
  struct Policy {
    float object_score{}, robot_score{}, grasp_score{}, decay{}, minimum_weight{};
    int robot_dilation{}, input_points{}, minimum_points_in_volume{1};
  } policy;
  std::filesystem::path root, perception, robot, held_geometry, grasp,
      embeddings, motion, mapper, static_seed, records, replay;
  std::filesystem::path visual_gripper;
  std::vector<BundleCamera> cameras;
  std::vector<std::vector<float>> regions;
  std::array<float, 6> grasp_volume_bounds{};
  std::array<float, 16> drop{};
  std::array<float, 7> initial_joints{};
  std::string controller_socket, identity;
  int gpu_arch{}, tensorrt_version{}, fps{60};
  int gpu_owner_cpu{-1}, gpu_owner_rt_priority{};
  static DeploymentBundle load(const std::filesystem::path& manifest, bool verify_gpu = true);
};
}  // namespace robot_deploy
