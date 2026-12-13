// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/deployment.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <chrono>
#include <iostream>
#include <thread>
using namespace robot_deploy;
std::size_t free_bytes() {
  std::size_t free, total;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess)
    throw std::runtime_error("CUDA memory query failed");
  return free;
}
std::size_t descriptors() {
  return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                       std::filesystem::directory_iterator{});
}
DeploymentStatus wait(Deployment& d, std::uint64_t frame) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::minutes(3);
  while (std::chrono::steady_clock::now() < until) {
    auto s = d.status();
    if (!s.error.empty()) throw std::runtime_error(s.error);
    if (s.frame >= frame) return s;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  throw std::runtime_error("Replay stability timed out");
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    std::size_t released = 0, fd = 0;
    for (int iteration = 0; iteration < 3; ++iteration) {
      {
        Deployment d(argv[1]);
        wait(d, 100);
        auto baseline = free_bytes();
        auto s = wait(d, 1000);
        auto end = free_bytes();
        if (end + 32 * 1024 * 1024 < baseline)
          throw std::runtime_error("Steady observation allocated more than 32 MiB after warmup");
        std::cout << "iteration=" << iteration << " frames=" << s.frame
                  << " steady_memory_delta=" << std::int64_t(baseline) - std::int64_t(end)
                  << " rejected=" << s.rejected_frames << std::endl;
      }
      auto current = free_bytes();
      auto count = descriptors();
      if (iteration && (current + 1024 * 1024 < released || count > fd))
        throw std::runtime_error("Repeated startup/shutdown leaked GPU memory or descriptors");
      released = current;
      fd = count;
      std::cout << "released_free_bytes=" << current << " descriptors=" << count << std::endl;
    }
    std::cout << "3000-frame, three-startup replay stability passed; physical_execution=false\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
