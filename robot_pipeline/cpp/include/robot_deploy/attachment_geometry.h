// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>
namespace robot_deploy {
struct AttachmentGeometryInput {
  const float *link_positions{}, *link_quaternions{};
  std::size_t position_bytes{}, quaternion_bytes{};
  cudaStream_t producer_stream{};
};
struct AttachmentGeometryView {
  const float *fingertip_points{}, *link_positions{}, *link_quaternions{},
              *tool_position{}, *tool_quaternion{};
  const std::int32_t* fingertip_links{};
  int link_count{};
};
struct AttachmentGeometrySnapshot {
  std::vector<AttachmentGeometryView> views;
  std::shared_ptr<const void> owner;
};
// Measured FK and fingertip geometry only. No images, neural engine or masks.
class AttachmentGeometryRuntime final {
 public:
  AttachmentGeometryRuntime(const std::filesystem::path& geometry, int cameras);
  ~AttachmentGeometryRuntime();
  AttachmentGeometryRuntime(const AttachmentGeometryRuntime&) = delete;
  AttachmentGeometryRuntime& operator=(const AttachmentGeometryRuntime&) = delete;
  int tool_link() const;
  AttachmentGeometrySnapshot capture(const std::vector<AttachmentGeometryInput>& inputs);
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}
