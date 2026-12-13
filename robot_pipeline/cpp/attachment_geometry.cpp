// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/attachment_geometry.h>
#include "binary_io.h"
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
namespace robot_deploy {
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Slot {
  void* pointer{};
  ~Slot() { if (pointer) cudaFree(pointer); }
};
}
class AttachmentGeometryRuntime::Impl {
 public:
  Impl(const std::filesystem::path& geometry, int cameras) : cameras_(cameras) {
    if (cameras != 1) throw std::invalid_argument("Expected exactly one camera");
    std::ifstream file(geometry, std::ios::binary);
    char magic[8]; file.read(magic, 8);
    if (!file || std::memcmp(magic, "HELDCRP1", 8)) throw std::runtime_error("Invalid attachment geometry");
    const auto joints = read_scalar<std::uint32_t>(file, "joint count");
    links_ = read_scalar<std::uint32_t>(file, "link count");
    const auto vertices = read_scalar<std::uint32_t>(file, "vertex count");
    tool_ = read_scalar<std::uint32_t>(file, "tool link");
    if (joints != 7 || links_ < 1 || links_ > 1000 || vertices < 1 || vertices > 1000000 || tool_ < 0 || tool_ >= links_)
      throw std::runtime_error("Invalid attachment geometry dimensions");
    // Keep reading the existing geometry format; only fingertips are needed for voxel seeds.
    const auto xyz = read_vector<float>(file, vertices * 3, "vertices");
    const auto ids = read_vector<int>(file, vertices, "vertex links");
    tips_ = read_vector<float>(file, 6, "fingertips");
    tip_ids_ = read_vector<int>(file, 2, "fingertip links");
    for (float value : xyz) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite geometry");
    for (float value : tips_) if (!std::isfinite(value)) throw std::runtime_error("Nonfinite fingertip");
    for (int id : ids) if (id < 0 || id >= links_) throw std::runtime_error("Invalid vertex link");
    for (int id : tip_ids_) if (id < 0 || id >= links_) throw std::runtime_error("Invalid fingertip link");
    if (file.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Trailing attachment geometry");
    for (auto& slot : slots_) {
      slot = std::make_shared<Slot>();
      check(cudaMalloc(&slot->pointer, cameras_ * (links_ * 7 + 15) * sizeof(float)));
    }
  }
  int tool_link() const { return tool_; }
  AttachmentGeometrySnapshot capture(const std::vector<AttachmentGeometryInput>& inputs) {
    if (inputs.size() != static_cast<std::size_t>(cameras_)) throw std::invalid_argument("Geometry camera count mismatch");
    for (const auto& input : inputs) {
      if (!input.link_positions || !input.link_quaternions || input.position_bytes != links_*3*sizeof(float) || input.quaternion_bytes != links_*4*sizeof(float))
        throw std::invalid_argument("Invalid FK buffer extent");
      for (const void* pointer : {input.link_positions, input.link_quaternions}) {
        cudaPointerAttributes attributes{}; check(cudaPointerGetAttributes(&attributes,pointer));
        if (attributes.type != cudaMemoryTypeDevice) throw std::invalid_argument("FK buffers must be CUDA device allocations");
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::shared_ptr<Slot> slot;
    for (auto& candidate : slots_) if (candidate.use_count() == 1) { slot = candidate; break; }
    if (!slot) throw std::runtime_error("All geometry snapshot slots are leased");
    AttachmentGeometrySnapshot result; result.owner = slot;
    auto* cursor = static_cast<char*>(slot->pointer);
    auto copy = [&](const void* source, std::size_t bytes, cudaMemcpyKind kind) {
      auto* output = cursor; cursor += bytes; check(cudaMemcpy(output, source, bytes, kind));
      return reinterpret_cast<const float*>(output);
    };
    for (const auto& input : inputs) {
      check(cudaStreamSynchronize(input.producer_stream));
      AttachmentGeometryView view; view.link_count = links_;
      view.link_positions = copy(input.link_positions, input.position_bytes, cudaMemcpyDeviceToDevice);
      view.link_quaternions = copy(input.link_quaternions, input.quaternion_bytes, cudaMemcpyDeviceToDevice);
      view.fingertip_points = copy(tips_.data(), 6*sizeof(float), cudaMemcpyHostToDevice);
      view.fingertip_links = reinterpret_cast<const std::int32_t*>(copy(tip_ids_.data(),2*sizeof(int),cudaMemcpyHostToDevice));
      view.tool_position = copy(input.link_positions + tool_*3,3*sizeof(float),cudaMemcpyDeviceToDevice);
      view.tool_quaternion = copy(input.link_quaternions + tool_*4,4*sizeof(float),cudaMemcpyDeviceToDevice);
      result.views.push_back(view);
    }
    return result;
  }
 private:
  int cameras_, links_{}, tool_{};
  std::vector<float> tips_;
  std::vector<int> tip_ids_;
  std::array<std::shared_ptr<Slot>,3> slots_;
  std::mutex mutex_;
};
AttachmentGeometryRuntime::AttachmentGeometryRuntime(const std::filesystem::path& geometry, int cameras) : impl_(std::make_unique<Impl>(geometry,cameras)) {}
AttachmentGeometryRuntime::~AttachmentGeometryRuntime() = default;
int AttachmentGeometryRuntime::tool_link() const { return impl_->tool_link(); }
AttachmentGeometrySnapshot AttachmentGeometryRuntime::capture(const std::vector<AttachmentGeometryInput>& inputs) { return impl_->capture(inputs); }
}
