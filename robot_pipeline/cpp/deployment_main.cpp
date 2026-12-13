// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/deployment.h>
#include "deployment_bundle.h"
#include <atomic>
#include <csignal>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <thread>
#include <unistd.h>
namespace {
std::atomic<bool> running{true};
void interrupt(int) { running = false; }
}  // namespace
int main(int argc, char** argv) {
  try {
    std::filesystem::path bundle;
    bool execute = false, validate = false;
    std::uint64_t frames = 0;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--bundle" && i + 1 < argc)
        bundle = argv[++i];
      else if (arg == "--execute")
        execute = true;
      else if (arg == "--validate-only")
        validate = true;
      else if (arg == "--frames" && i + 1 < argc)
        frames = std::stoull(argv[++i]);
      else if (arg == "--help") {
        std::cout
            << "robot-pipeline --bundle DIR [--execute] [--frames N] [--validate-only]\nCommands: "
               "status, pick OBJECT, execute TOKEN, auto, home, speeds ARM INSERTION, stop, quit\n";
        return 0;
      } else
        throw std::invalid_argument("Unknown or incomplete argument: " + arg);
    }
    if (bundle.empty()) throw std::invalid_argument("--bundle is required");
    if (validate) {
      auto assets = robot_deploy::DeploymentBundle::load(bundle);
      std::cout << "Validated " << assets.identity << " cameras=" << assets.cameras.size() << '\n';
      return 0;
    }
    if (execute && frames)
      throw std::invalid_argument("--frames is an observation-only preview option");
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    robot_deploy::Deployment deployment(bundle, execute ? robot_deploy::ExecutionMode::Execute
                                                        : robot_deploy::ExecutionMode::Preview);
    std::cerr << "Deployment loaded in " << (execute ? "Execute" : "Preview")
              << " mode. No operation starts until commanded.\n";
    std::uint64_t last_frame = 0;
    std::string last_error;
    bool input = true;
    while (running) {
      const auto state = deployment.status();
      if (state.error != last_error && !state.error.empty()) {
        std::cerr << state.error << '\n';
        last_error = state.error;
      }
      if (frames && state.frame >= frames) break;
      if (!state.error.empty() && !state.ready) return 1;
      pollfd fd{STDIN_FILENO, POLLIN, 0};
      if (input && ::poll(&fd, 1, 20) > 0 && (fd.revents & POLLIN)) {
        std::string line;
        if (!std::getline(std::cin, line)) {
          input = false;
          continue;
        }
        std::istringstream command(line);
        std::string name;
        command >> name;
        try {
          if (name == "stop")
            deployment.stop();
          else if (name == "quit")
            break;
          else if (name == "home")
            deployment.go_home();
          else if (name == "auto")
            deployment.start_auto();
          else if (name == "pick") {
            int id;
            if (!(command >> id)) throw std::invalid_argument("pick requires an object ID");
            std::cout << "Plan token " << deployment.prepare_pick(id) << std::endl;
          } else if (name == "execute") {
            std::uint64_t token;
            if (!(command >> token)) throw std::invalid_argument("execute requires a plan token");
            deployment.execute(token);
          } else if (name == "speeds") {
            robot_deploy::ExecutionSpeeds speeds;
            if (!(command >> speeds.arm >> speeds.grasp_insertion))
              throw std::invalid_argument("speeds requires arm and insertion multipliers");
            deployment.set_speeds(speeds);
          } else if (name == "status") {
            std::cout << state.phase << " frame=" << state.frame
                      << " scene=" << state.scene_generation << " pending=" << state.pending_plan
                      << " objects=" << state.objects.size() << " retiming=enabled" << std::endl;
            for (const auto& o : state.objects)
              std::cout << "object " << o.id << " class=" << o.class_id
                        << " slot=" << o.instance_slot << std::endl;
          } else if (!name.empty())
            throw std::invalid_argument("Unknown command: " + name);
        } catch (const std::exception& e) {
          std::cerr << "Command rejected: " << e.what() << '\n';
        }
      } else
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      if (state.frame != last_frame) {
        last_frame = state.frame;
        if (frames && last_frame % 25 == 0)
          std::cout << "frame=" << last_frame << " map_voxels=" << state.occupied_voxels
                    << std::endl;
      }
    }
    deployment.stop();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Deployment failed: " << e.what() << '\n';
    return 1;
  }
}
