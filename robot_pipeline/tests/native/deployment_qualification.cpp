// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/deployment.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <vector>
using namespace robot_deploy;
namespace {
void check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
template <class F>
void reject(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception&) {
    rejected = true;
  }
  check(rejected, "Forbidden operation accepted");
}
DeploymentStatus wait_frame(Deployment& d, std::uint64_t frame) {
  auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (std::chrono::steady_clock::now() < end) {
    auto s = d.status();
    if (!s.error.empty()) throw std::runtime_error(s.error);
    if (s.frame >= frame) return s;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  throw std::runtime_error("Replay observation deadline exceeded");
}
std::vector<std::uint8_t> read_pixels(const FrameLease& lease) {
  const auto& v = lease.view();
  check(!v.images.empty(), "Missing leased image");
  std::vector<std::uint8_t> pixels(v.images[0].width * v.images[0].height * 3);
  check(cudaMemcpy(pixels.data(), v.images[0].rgb, pixels.size(), cudaMemcpyDeviceToHost) ==
            cudaSuccess,
        "Lease read failed");
  return pixels;
}
}  // namespace
int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "deployment_qualification BUNDLE\n";
    return 2;
  }
  try {
    FrameLease retained;
    std::vector<std::uint8_t> expected;
    {
      Deployment d(argv[1]);
      auto status = wait_frame(d, 5);
      check(status.retiming_enabled, "Retiming disabled");
      check(!status.controller.feedback, "Preview opened controller transport");
      retained = d.acquire_view();
      check(bool(retained), "No frame lease");
      expected = read_pixels(retained);
      wait_frame(d, status.frame + 5);
      auto second = d.acquire_view();
      wait_frame(d, status.frame + 10);
      auto third = d.acquire_view();
      check(
          second.view().frame != retained.view().frame && third.view().frame != second.view().frame,
          "Lease slots did not advance");
      auto later = wait_frame(d, status.frame + 50);
      check(later.dropped_views > 0, "Slow viewer did not drop updates");
      check(read_pixels(retained) == expected, "Leased frame was overwritten");
      reject([&] { d.execute(0); });
      reject([&] { d.start_auto(); });
      reject([&] { d.set_speeds({0, .8F}); });
      std::cout << "camera_count=" << later.camera_count << " frames=" << later.frame
                << " occupied_voxels=" << later.occupied_voxels
                << " objects=" << later.objects.size() << " dropped_views=" << later.dropped_views
                << '\n';
      for (const auto& o : later.objects)
        std::cout << "object=" << o.id << " class=" << o.class_id << '\n';
      second = {};
      third = {};
      bool planned = false;
      for (int attempt = 0; attempt < 6 && !planned; ++attempt) {
        for (const auto& object : later.objects) {
          if (object.class_id != 0) continue;
          const auto token = d.prepare_pick(object.id);
          auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
          while (std::chrono::steady_clock::now() < end) {
            auto s = d.status();
            if (s.phase == "prepared" && s.pending_plan == token) {
              planned = true;
              std::cout << "prepared_object=" << object.id << " token=" << token
                        << " planning_ms=" << s.planning_ms << '\n';
              reject([&] { d.execute(token); });
              break;
            }
            if (!s.error.empty()) {
              std::cout << "rejected_object=" << object.id << " reason=" << s.error << '\n';
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          if (planned) break;
        }
      }
      check(planned, "No recorded object produced an admitted retimed pick");
      d.set_speeds({.5F, .6F});
      check(!d.status().pending_plan, "Speed change retained prepared token");
      const auto cancelled = d.prepare_pick(later.objects.front().id);
      auto entered = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (std::chrono::steady_clock::now() < entered && d.status().phase != "preparing")
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      check(d.status().phase == "preparing", "Did not observe asynchronous preparation");
      auto start = std::chrono::steady_clock::now();
      d.stop();
      auto elapsed =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      check(elapsed < 100, "Stop waited for GPU work");
      std::cout << "stop_ms=" << elapsed << '\n';
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      check(d.status().pending_plan != cancelled, "Cancelled GPU callback revived a plan token");
    }
    check(read_pixels(retained) == expected, "Lease did not survive deployment destruction");
    std::cout << "Native preview replay and lease qualification passed; physical_execution=false\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
