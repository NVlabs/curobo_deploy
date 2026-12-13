// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "deployment_assets.h"
#include "binary_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace robot_deploy {
namespace fs = std::filesystem;
namespace {
constexpr int kModelWidth = 1280;
constexpr int kModelHeight = 720;
}

CalibrationMaps load_calibration_maps(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("Could not open calibration maps " + path.string());
  }
  std::array<char, 8> magic{};
  stream.read(magic.data(), magic.size());
  const std::array<char, 8> expected{'Z', 'E', 'D', 'M', 'A', 'P', '1', '\0'};
  if (magic != expected) {
    throw std::runtime_error("Unexpected calibration-map magic in " + path.string());
  }
  const auto version = read_scalar<std::uint32_t>(stream, "version");
  if (version != 1) {
    throw std::runtime_error("Unsupported calibration-map version");
  }
  CalibrationMaps maps;
  maps.output_width = static_cast<int>(read_scalar<std::uint32_t>(stream, "output_width"));
  maps.output_height = static_cast<int>(read_scalar<std::uint32_t>(stream, "output_height"));
  maps.source_eye_width =
      static_cast<int>(read_scalar<std::uint32_t>(stream, "source_eye_width"));
  maps.source_height = static_cast<int>(read_scalar<std::uint32_t>(stream, "source_height"));
  maps.fx = read_scalar<double>(stream, "fx");
  maps.fy = read_scalar<double>(stream, "fy");
  maps.cx = read_scalar<double>(stream, "cx");
  maps.cy = read_scalar<double>(stream, "cy");
  maps.baseline_m = read_scalar<double>(stream, "baseline_m");
  if (maps.output_width != kModelWidth || maps.output_height != kModelHeight) {
    throw std::runtime_error("Calibration map does not target 1280x720");
  }
  if (maps.source_eye_width <= 0 || maps.source_height <= 0 ||
      !std::isfinite(maps.fx) || maps.fx <= 0 ||
      !std::isfinite(maps.fy) || maps.fy <= 0 ||
      !std::isfinite(maps.cx) || !std::isfinite(maps.cy) ||
      !std::isfinite(maps.baseline_m) || maps.baseline_m <= 0) {
    throw std::runtime_error("Invalid calibration dimensions or intrinsics");
  }
  const std::size_t map_elements =
      static_cast<std::size_t>(maps.output_width) * maps.output_height * 2;
  maps.left_xy = read_vector<float>(stream, map_elements, "left map");
  maps.right_xy = read_vector<float>(stream, map_elements, "right map");
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!std::all_of(maps.left_xy.begin(), maps.left_xy.end(), finite) ||
      !std::all_of(maps.right_xy.begin(), maps.right_xy.end(), finite))
    throw std::runtime_error("Non-finite calibration map coordinate");
  if (stream.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("Calibration-map file has unexpected trailing data");
  return maps;
}


RobotKinematicsModel load_robot_kinematics_model(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("Could not open robot model " + path.string());
  }
  std::array<char, 8> magic{};
  stream.read(magic.data(), magic.size());
  const std::array<char, 8> expected{'Y', 'A', 'M', 'S', 'P', 'H', '1', '\0'};
  if (magic != expected) {
    throw std::runtime_error("Unexpected robot-model magic in " + path.string());
  }
  const auto version = read_scalar<std::uint32_t>(stream, "robot model version");
  if (version != 1) {
    throw std::runtime_error("Unsupported robot-model version");
  }
  RobotKinematicsModel model;
  model.joint_count = read_scalar<std::uint32_t>(stream, "joint_count");
  model.link_count = read_scalar<std::uint32_t>(stream, "link_count");
  model.sphere_count = read_scalar<std::uint32_t>(stream, "sphere_count");
  if (model.joint_count == 0 || model.link_count == 0 || model.sphere_count == 0 ||
      model.link_count > static_cast<std::uint32_t>(std::numeric_limits<std::int16_t>::max()) ||
      model.joint_count > model.link_count) {
    throw std::runtime_error("Unexpected YAM robot-model dimensions");
  }
  auto read_name = [&stream](const char* label) {
    const auto length = read_scalar<std::uint32_t>(stream, "joint name length");
    if (length == 0 || length > 128) {
      throw std::runtime_error(std::string("Invalid robot-model ") + label);
    }
    std::string name(length, '\0');
    stream.read(name.data(), static_cast<std::streamsize>(length));
    if (!stream) {
      throw std::runtime_error(std::string("Truncated robot-model ") + label);
    }
    if (name.find('\0') != std::string::npos)
      throw std::runtime_error(std::string("Embedded NUL in robot-model ") + label);
    return name;
  };
  model.runtime_directory = read_name("runtime directory");
  if (fs::path(model.runtime_directory).filename() != fs::path(model.runtime_directory) ||
      model.runtime_directory == "." || model.runtime_directory == "..")
    throw std::runtime_error("Robot kinematics runtime must be a sibling directory");
  for (std::uint32_t index = 0; index < model.joint_count; ++index) {
    model.joint_names.push_back(read_name("joint name"));
  }
  for (std::uint32_t index = 0; index < model.link_count; ++index) {
    model.link_names.push_back(read_name("link name"));
  }
  model.reference_spheres = read_vector<float>(
      stream, static_cast<std::size_t>(model.sphere_count) * 4, "reference_spheres");
  model.link_sphere_map = read_vector<std::int16_t>(
      stream, model.sphere_count, "link_sphere_map");
  if (stream.peek() != std::ifstream::traits_type::eof()) {
    throw std::runtime_error("Robot-model file has unexpected trailing data");
  }
  if (std::unordered_set<std::string>(model.joint_names.begin(), model.joint_names.end()).size() != model.joint_count ||
      std::unordered_set<std::string>(model.link_names.begin(), model.link_names.end()).size() != model.link_count)
    throw std::runtime_error("Duplicate robot-model joint or link name");
  if (!std::all_of(model.reference_spheres.begin(), model.reference_spheres.end(),
                   [](float value) { return std::isfinite(value); }))
    throw std::runtime_error("Non-finite robot-model sphere");
  for (const auto index : model.link_sphere_map)
    if (index < 0 || static_cast<std::uint32_t>(index) >= model.link_count)
      throw std::runtime_error("Invalid robot-model sphere link index");
  return model;
}

}  // namespace robot_deploy
