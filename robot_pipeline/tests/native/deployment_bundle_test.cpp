// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "deployment_bundle.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
using namespace robot_deploy;
namespace fs = std::filesystem;
using Json = nlohmann::json;
namespace {
template <class T>
void put(std::ofstream& f, T v) {
  f.write(reinterpret_cast<char*>(&v), sizeof(v));
}
void name(std::ofstream& f, const std::string& n) {
  put(f, std::uint32_t(n.size()));
  f.write(n.data(), n.size());
}
}  // namespace
int main(int argc, char** argv) {
  if (argc == 2) {
    try {
      const auto bundle = DeploymentBundle::load(argv[1], false);
      std::cout << "CPU bundle validation passed: " << bundle.identity << '\n';
      return 0;
    } catch (const std::exception& e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
  const auto root = fs::temp_directory_path() / ("deploy-bundle-test-" + std::to_string(getpid()));
  fs::create_directory(root);
  try {
    const Json identity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    {
      std::ofstream f(root / "camera", std::ios::binary);
      f.write("ZEDMAP1\0", 8);
      for (auto v : {1U, 1280U, 720U, 1280U, 720U}) put(f, v);
      for (double v : {400., 400., 336., 188., .12}) put(f, v);
      for (int i = 0; i < 1280 * 720 * 4; ++i) put(f, 0.F);
    }
    fs::create_directory(root / "kinematics");
    std::ofstream(root / "kinematics/manifest") << "fixture";
    {
      std::ofstream f(root / "robot", std::ios::binary);
      f.write("YAMSPH1\0", 8);
      for (auto v : {1U, 7U, 7U, 1U}) put(f, v);
      name(f, "kinematics");
      for (int i = 1; i <= 7; ++i) name(f, "joint" + std::to_string(i));
      for (int i = 0; i < 7; ++i) name(f, "link" + std::to_string(i));
      for (float v : {0.F, 0.F, 0.F, .01F}) put(f, v);
      put(f, std::int16_t(0));
    }
    std::ofstream(root / "asset") << "fixture";
    std::ofstream(root / "replay") << "fixture";
    Json links = Json::array();
    for (int i = 0; i < 7; ++i) links.push_back("link" + std::to_string(i));
    std::ofstream(root / "held.json")
        << Json{{"link_names", links}};
    Json j = {{"schema", "robot_deploy.deployment/4"},
              {"identity", "fixture"},
              {"gpu_arch", 89},
              {"tensorrt_version", 101601},
              {"contract",
               {{"width", 1280},
                {"height", 720},
                {"arm_joints", 6},
                {"perception_joints", 7},
                {"timing_controls", 32},
                {"planning_grasps", 100},
                {"diffusion_grasps", 100},
                {"obb_grasps", 50},
                {"ddpm_steps", 20},
                {"attachment_spheres", 32}}},
              {"cameras", Json::array({{{"identity", "recorded"},
                                        {"device", "unused"},
                                        {"rectification", "camera"},
                                        {"robot_from_camera", identity}}})},
              {"drop_robot_from_tool", identity},
              {"initial_joints", {0, 0, 0, 0, 0, 0, 0}},
              {"regions", {{0, 0, 0, 1, 0, 1, 1, 0, 1}}},
              {"policy",
               {{"object_score", .4},
                {"robot_score", .09},
                {"grasp_score", .35},
                {"decay", .57},
                {"minimum_weight", 1.6},
                {"robot_dilation", 11},
                {"input_points", 2000}}},
              {"controller_socket", "/unused.sock"},
              {"source", {{"kind", "replay"}, {"path", "replay"}}}};
    for (auto role : {"perception", "held_geometry", "grasp_ddpm",
                      "embeddings", "motion", "mapper", "static_seed"})
      j["assets"][role] = "asset";
    {
      std::ofstream f(root / "grasp_volume", std::ios::binary);
      for (float v : {-.1F, -.02F, .05F, .1F, .02F, .12F}) put(f, v);
    }
    j["assets"]["grasp_volume"] = "grasp_volume";
    j["assets"]["robot"] = "robot";
    j["assets"]["held_metadata"] = "held.json";
    {
      fs::create_directory(root / "perception");
      Json model = {{"format", "scenefields-model-bundle-v1"}, {"robot", "yam"}};
      for (const auto& name : {"shared_core_with_prior_hd720.engine", "shared_masks_with_prior_hd720.engine", "shared_core_without_prior_hd720.engine", "shared_masks_without_prior_hd720.engine", "libscenefields_perception.so"}) {
        std::ofstream(root / "perception" / name) << "fixture";
        model["files"][name]["bytes"] = 7;
      }
      std::ofstream(root / "perception/manifest.json") << model;
      j["assets"]["perception"] = "perception";
    }
    auto write = [&](const Json& manifest) { std::ofstream(root / "deployment.json") << manifest; };
    write(j);
    auto loaded = DeploymentBundle::load(root, false);
    if (loaded.cameras.size() != 1) throw std::runtime_error("valid bundle rejected");
    {
      const auto path = root / "perception/manifest.json";
      Json original; std::ifstream(path) >> original;
      auto invalid_model = original;
      invalid_model["format"] = "unsupported-model-format";
      std::ofstream(path) << invalid_model;
      bool rejected = false;
      try { DeploymentBundle::load(root, false); } catch (const std::exception&) { rejected = true; }
      if (!rejected) throw std::runtime_error("unsupported model format admitted");
      std::ofstream(path) << original;
    }
    std::ofstream(root / "asset") << "changed";
    DeploymentBundle::load(root, false);
    auto nn = j;
    nn["depth_source"] = "nn";
    write(nn);
    DeploymentBundle::load(root, false);
    nn["source"]["fps"] = 60;
    write(nn);
    if (DeploymentBundle::load(root, false).fps != 60)
      throw std::runtime_error("Camera FPS ignored");
    auto cloud = nn;
    cloud["assets"].erase("held_engine");
    cloud["assets"].erase("hq_depth");
    write(cloud);
    auto point_cloud_bundle = DeploymentBundle::load(root, false);
    if (point_cloud_bundle.held_geometry.empty())
      throw std::runtime_error("Attachment geometry is required");
    int rejected = 0;
    auto reject = [&](Json bad) {
      write(bad);
      try {
        DeploymentBundle::load(root, false);
      } catch (const std::exception&) {
        ++rejected;
        return;
      }
      throw std::runtime_error("invalid bundle admitted");
    };
    if (loaded.policy.minimum_points_in_volume != 1)
      throw std::runtime_error("Wrong default occupancy threshold");
    auto zero = j;
    zero["policy"]["minimum_points_in_volume"] = 0;
    write(zero);
    if (DeploymentBundle::load(root, false).policy.minimum_points_in_volume != 0)
      throw std::runtime_error("Zero occupancy threshold rejected");
    write(j);
    auto image_settings = j;
    image_settings["cameras"][0]["camera_settings"] = {{"brightness", 3}, {"contrast", 5}};
    write(image_settings);
    if (DeploymentBundle::load(root, false).cameras[0].camera_settings !=
        std::map<std::string, int>{{"brightness", 3}, {"contrast", 5}})
      throw std::runtime_error("Camera settings were not retained");
    for (const auto& value : {Json(true), Json(1.5), Json(-1), Json("4"), Json(2147483648LL)}) {
      auto invalid_settings = image_settings;
      invalid_settings["cameras"][0]["camera_settings"]["brightness"] = value;
      reject(invalid_settings);
    }
    auto unknown_settings = image_settings;
    unknown_settings["cameras"][0]["camera_settings"]["exposure"] = 5;
    reject(unknown_settings);
    write(j);
    auto legacy = j;
    legacy["schema"] = "robot_deploy.deployment/1";
    reject(legacy);
    legacy = j;
    legacy["schema"] = "robot_deploy.deployment/2";
    reject(legacy);
    auto swapped = j;
    swapped["assets"]["stereo"] = "segmentation";
    swapped["assets"]["segmentation"] = "stereo";
    reject(swapped);
    auto missing_model = j;
    missing_model["assets"].erase("perception");
    reject(missing_model);
    legacy = j;
    legacy["assets"]["held_engine"] = "asset";
    reject(legacy);
    legacy = j;
    legacy["policy"]["bin_score"] = .5;
    reject(legacy);
    auto bad = j;
    bad["assets"].erase("grasp_ddpm");
    reject(bad);
    bad = j;
    bad["assets"].erase("grasp_volume");
    reject(bad);
    bad = j;
    bad["policy"]["minimum_points_in_volume"] = -1;
    reject(bad);
    bad = j;
    bad["policy"]["minimum_points_in_volume"] = 3501;
    reject(bad);
    bad = j;
    bad["source"]["fps"] = 0;
    reject(bad);
    bad = j;
    bad["source"]["gpu_owner_rt_priority"] = 20;
    reject(bad);
    bad = j;
    bad["depth_source"] = "fast_foundation_stereo";
    reject(bad);
    bad = j;
    bad["cameras"][0]["robot_from_camera"][0] = -1;
    reject(bad);
    bad = j;
    bad["cameras"].push_back(bad["cameras"][0]);
    reject(bad);
    bad["cameras"][1]["identity"] = "second";
    bad["cameras"][1]["device"] = "/dev/v4l/by-path/second";
    reject(bad);
    bad = j;
    bad["assets"]["mapper"] = "missing";
    reject(bad);
    fs::create_directory(root / "empty");
    bad = j;
    bad["assets"]["mapper"] = "empty";
    reject(bad);
    fs::create_symlink(fs::temp_directory_path(), root / "outside");
    bad = j;
    bad["assets"]["mapper"] = "outside";
    reject(bad);
    bad = j;
    bad["assets"]["mapper"] = "../outside";
    reject(bad);
    bad = j;
    bad["contract"]["timing_controls"] = 31;
    reject(bad);
    bad = j;
    bad["assets"]["held_metadata"] = "asset";
    reject(bad);
    write(j);
    auto encoded = j.dump();
    encoded.insert(1, "\"schema\":\"robot_deploy.deployment/4\",");
    std::ofstream(root / "deployment.json") << encoded;
    try {
      DeploymentBundle::load(root, false);
      throw std::runtime_error("duplicate key admitted");
    } catch (const std::invalid_argument&) {
      ++rejected;
    }
    fs::remove_all(root);
    std::cout << "Bundle validation passed: " << rejected << " malformed installations rejected\n";
    return 0;
  } catch (const std::exception& e) {
    fs::remove_all(root);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
