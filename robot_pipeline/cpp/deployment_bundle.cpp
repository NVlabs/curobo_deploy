// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "deployment_bundle.h"
#include "deployment_assets.h"
#include <nlohmann/json.hpp>
#include <neural_perception/engine.h>
#include <neural_perception/model_contract.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
namespace robot_deploy {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
bool below(const fs::path& root, const fs::path& file) {
  auto r = root.begin(), p = file.begin();
  for (; r != root.end(); ++r, ++p)
    if (p == file.end() || *r != *p) return false;
  return true;
}
fs::path resolve(const fs::path& root, const std::string& name) {
  const fs::path p(name);
  if (name.empty() || p.is_absolute())
    throw std::invalid_argument("Asset paths must be bundle relative: " + name);
  const auto full = fs::canonical(root / p);
  if (!below(root, full)) throw std::invalid_argument("Asset escapes bundle: " + name);
  return full;
}
std::array<float, 16> transform(const Json& value) {
  auto t = value.get<std::array<float, 16>>();
  for (float x : t)
    if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite bundle transform");
  if (std::abs(t[12]) + std::abs(t[13]) + std::abs(t[14]) + std::abs(t[15] - 1) > 1e-5F)
    throw std::invalid_argument("Nonhomogeneous bundle transform");
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      float dot = 0;
      for (int k = 0; k < 3; ++k) dot += t[k * 4 + i] * t[k * 4 + j];
      if (std::abs(dot - (i == j)) > 1e-4F)
        throw std::invalid_argument("Nonrigid bundle transform");
    }
  float det = t[0] * (t[5] * t[10] - t[6] * t[9]) - t[1] * (t[4] * t[10] - t[6] * t[8]) +
              t[2] * (t[4] * t[9] - t[5] * t[8]);
  if (std::abs(det - 1) > 1e-4F) throw std::invalid_argument("Reflected bundle transform");
  return t;
}
std::array<float, 16> inverse(const std::array<float, 16>& t) {
  std::array<float, 16> r{};
  r[15] = 1;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r[i * 4 + j] = t[j * 4 + i];
    for (int j = 0; j < 3; ++j) r[i * 4 + 3] -= r[i * 4 + j] * t[j * 4 + 3];
  }
  return r;
}
}  // namespace
DeploymentBundle DeploymentBundle::load(const fs::path& path, bool verify_gpu) {
  const auto manifest = fs::canonical(fs::is_directory(path) ? path / "deployment.json" : path);
  DeploymentBundle b;
  b.root = manifest.parent_path();
  std::ifstream stream(manifest);
  if (!stream) throw std::runtime_error("Cannot read deployment manifest");
  std::map<int, std::set<std::string>> keys;
  auto j = Json::parse(stream, [&](int depth, Json::parse_event_t event, Json& value) {
    if (event == Json::parse_event_t::object_start) keys[depth + 1].clear();
    if (event == Json::parse_event_t::key && !keys[depth].insert(value.get<std::string>()).second)
      throw std::invalid_argument("Duplicate manifest key");
    return true;
  });
  if (j.at("schema") != "robot_deploy.deployment/4")
    throw std::invalid_argument("Unsupported deployment schema");
  b.identity = j.at("identity").get<std::string>();
  if (b.identity.empty()) throw std::invalid_argument("Empty deployment identity");
  if (j.value("depth_source", std::string("nn")) != "nn")
    throw std::invalid_argument("Only neural stereo depth (nn) is supported");
  b.gpu_arch = j.at("gpu_arch");
  b.tensorrt_version = j.at("tensorrt_version");
  if (j.at("contract") != Json{{"width", 1280},
                               {"height", 720},
                               {"arm_joints", 6},
                               {"perception_joints", 7},
                               {"timing_controls", 32},
                               {"planning_grasps", 100},
                               {"diffusion_grasps", 100},
                               {"obb_grasps", 50},
                               {"ddpm_steps", 20},
                               {"attachment_spheres", 32}})
    throw std::invalid_argument("Deployment contract mismatch");
  auto asset = [&](const char* name) {
    auto p = resolve(b.root, j.at("assets").at(name).get<std::string>());
    if (fs::is_directory(p)) {
      bool any = false;
      for (const auto& e : fs::recursive_directory_iterator(p))
        if (e.is_regular_file()) {
          any = true;
          resolve(b.root, fs::relative(e.path(), b.root).string());
        }
      if (!any) throw std::invalid_argument("Empty asset directory");
    } else if (!fs::is_regular_file(p))
      throw std::invalid_argument(std::string("Required asset is not a regular file: ") + name);
    return p;
  };
  b.perception = asset("perception");
  if (j.at("assets").contains("stereo") || j.at("assets").contains("segmentation"))
    throw std::invalid_argument("Separate stereo/segmentation assets are unsupported");
  b.robot = asset("robot");
  if (j.at("assets").contains("held_engine"))
    throw std::invalid_argument("Neural attachment engines are unsupported; use voxel geometry");
  b.held_geometry = asset("held_geometry");

  if (j.at("assets").contains("visual_gripper")) b.visual_gripper = asset("visual_gripper");
  b.grasp = asset("grasp_ddpm");
  b.embeddings = asset("embeddings");
  const auto volume = asset("grasp_volume");
  std::ifstream volume_file(volume, std::ios::binary);
  if (!volume_file.read(reinterpret_cast<char*>(b.grasp_volume_bounds.data()), 24) ||
      volume_file.peek() != EOF)
    throw std::invalid_argument("Grasp volume requires six float32 bounds");
  for (int axis = 0; axis < 3; ++axis)
    if (!std::isfinite(b.grasp_volume_bounds[axis]) ||
        !std::isfinite(b.grasp_volume_bounds[axis + 3]) ||
        b.grasp_volume_bounds[axis] >= b.grasp_volume_bounds[axis + 3])
      throw std::invalid_argument("Invalid grasp volume bounds");
  b.motion = asset("motion");
  b.mapper = asset("mapper");
  b.static_seed = asset("static_seed");
  std::set<std::string> ids, devices;
  for (const auto& c : j.at("cameras")) {
    BundleCamera camera;
    camera.identity = c.at("identity");
    camera.device = c.at("device");
    if (c.contains("camera_settings")) {
      const auto& settings = c.at("camera_settings");
      if (!settings.is_object()) throw std::invalid_argument("Camera settings must be an object");
      for (const auto& [key, value] : settings.items()) {
        if ((key != "brightness" && key != "contrast") || !value.is_number_integer() ||
            value.get<std::int64_t>() < 0 || value.get<std::int64_t>() > 2147483647)
          throw std::invalid_argument("Invalid camera setting: " + key);
        camera.camera_settings[key] = value.get<int>();
      }
    }
    camera.usb_topology = c.value("usb_topology", std::string{});
    if (camera.identity.empty() || camera.device.empty() || !ids.insert(camera.identity).second ||
        !devices.insert(camera.device).second)
      throw std::invalid_argument("Duplicate or empty camera identity/device");
    camera.rectification = resolve(b.root, c.at("rectification"));
    if (!fs::is_regular_file(camera.rectification))
      throw std::invalid_argument("Missing camera calibration file");
    camera.robot_from_camera = transform(c.at("robot_from_camera"));
    camera.camera_from_robot = inverse(camera.robot_from_camera);
    const auto maps = load_calibration_maps(camera.rectification);
    if (maps.output_width != 1280 || maps.output_height != 720)
      throw std::invalid_argument("Camera calibration is not 1280x720");
    camera.intrinsics = {
        float(maps.fx), 0, float(maps.cx), 0, float(maps.fy), float(maps.cy), 0, 0, 1};
    camera.baseline = maps.baseline_m;
    b.cameras.push_back(camera);
  }
  if (b.cameras.size() != 1)
    throw std::invalid_argument("Deployment requires exactly one camera");
  {
    const auto kind = scenefields::neural::ModelKind::Shared;
    const auto& contract = scenefields::neural::model_contract(kind);
    const auto directory = b.perception;
    std::ifstream file(directory / "manifest.json");
    Json manifest;
    if (!file || !(file >> manifest) ||
        manifest.value("format", "") != contract.format ||
        manifest.value("robot", "") != "yam")
      throw std::invalid_argument("Expected a scenefields-model v1 YAM bundle");
    auto names = scenefields::neural::engine_filenames(kind, static_cast<int>(b.cameras.size()));
    names.push_back("libscenefields_perception.so");
    for (const auto& name : names) {
      const auto bytes = manifest.at("files").at(name).at("bytes").get<std::uintmax_t>();
      if (fs::file_size(directory / name) != bytes)
        throw std::invalid_argument("SceneFields artifact size mismatch: " + name);
    }
  }
  b.drop = transform(j.at("drop_robot_from_tool"));
  b.initial_joints = j.at("initial_joints").get<std::array<float, 7>>();
  for (float q : b.initial_joints)
    if (!std::isfinite(q)) throw std::invalid_argument("Nonfinite initial joints");
  b.regions = j.at("regions").get<std::vector<std::vector<float>>>();
  if (b.regions.size() != b.cameras.size())
    throw std::invalid_argument("Object regions required for every camera");
  for (const auto& row : b.regions) {
    if (row.size() < 7 || row.size() > 65 || row.size() % 2 != 1 || (row[0] != 0 && row[0] != 1))
      throw std::invalid_argument("Region requires boolean enable and 3..32 vertices");
    for (float value : row)
      if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("Region coordinates must be finite and normalized");
  }
  const auto policy = j.at("policy");
  for (const char* key : {"bin_score", "bin_mask", "held_score", "held_mask"})
    if (policy.contains(key)) throw std::invalid_argument("Unsupported perception policy; only object and robot thresholds are allowed");
  b.policy = {policy.at("object_score"),   policy.at("robot_score"),
              policy.at("grasp_score"),    policy.at("decay"),       policy.at("minimum_weight"),
              policy.at("robot_dilation"), policy.at("input_points"),
              policy.value("minimum_points_in_volume", 1)};
  for (float value : {b.policy.object_score, b.policy.robot_score,
                      b.policy.grasp_score, b.policy.decay})
    if (!std::isfinite(value) || value < 0 || value > 1)
      throw std::invalid_argument("Invalid approved bundle threshold");
  if (!std::isfinite(b.policy.minimum_weight) || b.policy.minimum_weight < 0 ||
      b.policy.robot_dilation < 0 || b.policy.robot_dilation > 16 || b.policy.input_points < 100 ||
      b.policy.input_points > 3500 || b.policy.minimum_points_in_volume < 0 ||
      b.policy.minimum_points_in_volume > 3500)
    throw std::invalid_argument("Invalid approved mapping/grasp policy");
  const auto robot = load_robot_kinematics_model(b.robot);
  const auto runtime = fs::canonical(b.robot.parent_path() / robot.runtime_directory);
  if (!below(b.root, runtime)) throw std::invalid_argument("Robot runtime escapes bundle");
  for (const auto& e : fs::recursive_directory_iterator(runtime))
    if (e.is_regular_file()) resolve(b.root, fs::relative(e.path(), b.root).string());
  if (robot.joint_count != 7)
    throw std::invalid_argument("YAM perception model must have seven joints");
  for (int i = 0; i < 7; ++i)
    if (robot.joint_names[i] != "joint" + std::to_string(i + 1))
      throw std::invalid_argument("Canonical controller/perception joint order mismatch");
  const auto held_metadata = asset("held_metadata");
  std::ifstream metadata_stream(held_metadata);
  Json metadata;
  metadata_stream >> metadata;
  if (metadata.at("link_names").get<std::vector<std::string>>() != robot.link_names)
    throw std::invalid_argument("Held geometry link order mismatch");
  b.controller_socket = j.at("controller_socket");
  if (b.controller_socket.empty() || b.controller_socket[0] != '/')
    throw std::invalid_argument("Controller socket must be absolute");
  b.records = b.root / "records";
  const auto source = j.at("source");
  if (source.contains("fps") && !source.at("fps").is_number_integer())
    throw std::invalid_argument("Camera FPS must be an integer");
  b.fps = source.value("fps", 60);
  if (b.fps <= 0 || b.fps > 60)
    throw std::invalid_argument("Camera FPS must be in [1, 60]");
  for (const auto* key : {"gpu_owner_cpu", "gpu_owner_rt_priority"})
    if (source.contains(key) && !source.at(key).is_number_integer())
      throw std::invalid_argument("GPU owner scheduling settings must be integers");
  b.gpu_owner_cpu = source.value("gpu_owner_cpu", -1);
  b.gpu_owner_rt_priority = source.value("gpu_owner_rt_priority", 0);
  if (b.gpu_owner_cpu < -1 || b.gpu_owner_cpu >= 1024 || b.gpu_owner_rt_priority < 0 ||
      b.gpu_owner_rt_priority > 99 || (b.gpu_owner_rt_priority && b.gpu_owner_cpu < 0))
    throw std::invalid_argument("Invalid GPU owner CPU or FIFO priority");
  if (source.at("kind") == "replay") {
    b.replay = resolve(b.root, source.at("path"));
    if (!fs::is_regular_file(b.replay)) throw std::invalid_argument("Missing replay file");
  } else if (source.at("kind") != "camera")
    throw std::invalid_argument("Unsupported observation source");
  if (b.replay.empty()) {
    for (const auto& camera : b.cameras) {
      const auto device = fs::canonical(camera.device);
      auto usb = fs::canonical(fs::path("/sys/class/video4linux") / device.filename() / "device");
      std::string serial;
      for (int parent = 0; parent < 10 && usb != usb.root_path();
           ++parent, usb = usb.parent_path()) {
        if (fs::exists(usb / "idVendor")) {
          std::ifstream value(usb / "serial");
          if (value) std::getline(value, serial);
          break;
        }
      }
      if (!serial.empty()) {
        if (serial != camera.identity)
          throw std::invalid_argument("Camera identity mismatch at " + camera.device);
      } else {
        // ZED-M exposes no USB serial. Bind its approved calibration to the
        // physical USB port and a stable udev path rather than /dev/videoN.
        const auto physical =
            fs::canonical(fs::path("/sys/class/video4linux") / device.filename() / "device")
                .parent_path()
                .filename()
                .string();
        if (camera.usb_topology.empty() || physical != camera.usb_topology ||
            camera.device.find("/dev/v4l/by-") != 0)
          throw std::invalid_argument(
              "Serial-less camera requires matching USB topology and stable device path");
      }
    }
  }
  if (verify_gpu) {
    cudaDeviceProp gpu{};
    auto code = cudaGetDeviceProperties(&gpu, 0);
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
    if (10 * gpu.major + gpu.minor != b.gpu_arch)
      throw std::invalid_argument("Bundle GPU architecture mismatch");
    if (neural_perception::runtime::tensorrt_version() != b.tensorrt_version)
      throw std::invalid_argument("Bundle TensorRT version mismatch");
  }
  return b;
}
}  // namespace robot_deploy
