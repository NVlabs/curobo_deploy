// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "deployment_assets.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace robot_deploy;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class T> void put(std::ofstream& stream, T value) {
  stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
void name(std::ofstream& stream, const std::string& value) {
  put(stream, static_cast<std::uint32_t>(value.size())); stream.write(value.data(), value.size());
}
void calibration(const fs::path& path) {
  std::ofstream stream(path, std::ios::binary);
  stream.write("ZEDMAP1\0", 8);
  for (const auto value : {1U, 1280U, 720U, 1280U, 720U}) put(stream, value);
  for (const double value : {400., 400., 336., 188., .12}) put(stream, value);
  for (int camera = 0; camera < 2; ++camera)
    for (int y = 0; y < 720; ++y) for (int x = 0; x < 1280; ++x) {
      put(stream, static_cast<float>(x)); put(stream, static_cast<float>(y));
    }
}
void model(const fs::path& path, std::uint32_t spheres = 1) {
  std::ofstream stream(path, std::ios::binary);
  stream.write("YAMSPH1\0", 8);
  for (const auto value : {1U, 2U, 2U, spheres}) put(stream, value);
  name(stream, "kinematics"); name(stream, "joint1"); name(stream, "joint2");
  name(stream, "base"); name(stream, "tool");
  for (const float value : {0.F, 0.F, .1F, .02F}) put(stream, value);
  put(stream, static_cast<std::int16_t>(1));
}
template<class Function> void rejects(Function f) {
  bool rejected = false;
  try { f(); } catch (const std::runtime_error&) { rejected = true; }
  check(rejected, "Malformed asset admitted");
}
template<class T> void patch(const fs::path& path, std::streamoff offset, T value) {
  std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
  stream.seekp(offset); stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
}
int main(int argc, char** argv) {
  const auto directory = fs::temp_directory_path() / ("deploy-assets-test-" + std::to_string(getpid()));
  fs::create_directory(directory);
  try {
    const auto camera = directory / "camera.bin", robot = directory / "robot.bin";
    calibration(camera); model(robot);
    const auto maps = load_calibration_maps(camera);
    check(maps.left_xy.size() == 1280U * 720 * 2 && maps.baseline_m == .12, "Calibration round trip");
    const auto kinematics = load_robot_kinematics_model(robot);
    check(kinematics.joint_names.size() == 2 && kinematics.link_sphere_map[0] == 1, "Model round trip");
    patch(camera, 28, std::numeric_limits<double>::quiet_NaN());
    rejects([&] { load_calibration_maps(camera); });
    calibration(camera); patch(camera, 68, std::numeric_limits<float>::infinity());
    rejects([&] { load_calibration_maps(camera); });
    calibration(camera); fs::resize_file(camera, fs::file_size(camera) - 1);
    rejects([&] { load_calibration_maps(camera); });
    calibration(camera); { std::ofstream s(camera, std::ios::app | std::ios::binary); s.put('x'); }
    rejects([&] { load_calibration_maps(camera); });
    model(robot, std::numeric_limits<std::uint32_t>::max());
    rejects([&] { load_robot_kinematics_model(robot); });
    model(robot); patch(robot, fs::file_size(robot) - 2, static_cast<std::int16_t>(2));
    rejects([&] { load_robot_kinematics_model(robot); });
    model(robot); patch(robot, fs::file_size(robot) - 18, std::numeric_limits<float>::quiet_NaN());
    rejects([&] { load_robot_kinematics_model(robot); });
    model(robot); fs::resize_file(robot, fs::file_size(robot) - 1);
    rejects([&] { load_robot_kinematics_model(robot); });
    for (int i = 1; i < argc; ++i) {
      const auto actual = load_robot_kinematics_model(argv[i]);
      std::cout << "validated " << argv[i] << ": " << actual.sphere_count << " spheres\n";
    }
    fs::remove_all(directory);
    std::cout << "Deployment asset validation passed\n";
  } catch (const std::exception& e) {
    fs::remove_all(directory); std::cerr << e.what() << '\n'; return 1;
  }
}
