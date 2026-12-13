// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "scored_instances.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace viz {
namespace {

void cuda_check(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(result);
  throw std::runtime_error(message.str());
}

__global__ void prepare_instances_kernel(
    const float* transforms, const float* scores, int input_count,
    int maximum_instances, float minimum_score, const float* world_from_source,
    float* output_transforms, std::uint8_t* output_colors, int* output_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int count = 0;
  const int limit = min(input_count, maximum_instances);
  for (int source = 0; source < limit; ++source) {
    const float score = scores[source];
    // The public contract requires descending scores, so the rejected tail can
    // be skipped without producing a device-to-host source-index mapping.
    if (minimum_score >= 0.0F && score < minimum_score) break;
    float* output = output_transforms + count * 16;
    const float* input = transforms + source * 16;
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) {
        float value = 0.0F;
        for (int inner = 0; inner < 4; ++inner) {
          value += world_from_source[row * 4 + inner] *
                   input[inner * 4 + column];
        }
        output[row * 4 + column] = value;
      }
    }
    const float clamped_score = fminf(fmaxf(score, 0.0F), 1.0F);
    output_colors[count * 4 + 0] = static_cast<std::uint8_t>(
        45.0F + 60.0F * (1.0F - clamped_score));
    output_colors[count * 4 + 1] = static_cast<std::uint8_t>(
        150.0F + 100.0F * clamped_score);
    output_colors[count * 4 + 2] = 245U;
    output_colors[count * 4 + 3] = 255U;
    ++count;
  }
  if (count > 0) {
    output_colors[0] = 255U;
    output_colors[1] = 215U;
    output_colors[2] = 40U;
    output_colors[3] = 255U;
  }
  *output_count = count;
}

}  // namespace

struct CudaScoredInstances::Impl {
  explicit Impl(std::size_t capacity_value) : capacity(capacity_value) {
    if (capacity == 0U || capacity > 1'000'000U) {
      throw std::invalid_argument("invalid scored instance capacity");
    }
    cuda_check(cudaMalloc(&device_transforms,
                          capacity * 16U * sizeof(float)),
               "allocate scored instance transforms");
    cuda_check(cudaMalloc(&device_colors, capacity * 4U),
               "allocate scored instance colors");
    cuda_check(cudaMalloc(&device_count, sizeof(int)),
               "allocate scored instance count");
    cuda_check(cudaMalloc(&device_world_from_source, 16U * sizeof(float)),
               "allocate scored instance world transform");
    cuda_check(cudaHostAlloc(&host_count, sizeof(int), cudaHostAllocPortable),
               "allocate host scored instance count");
  }

  ~Impl() {
    cudaFreeHost(host_count);
    cudaFree(device_world_from_source);
    cudaFree(device_count);
    cudaFree(device_colors);
    cudaFree(device_transforms);
  }

  std::size_t capacity;
  float* device_transforms = nullptr;
  std::uint8_t* device_colors = nullptr;
  int* device_count = nullptr;
  float* device_world_from_source = nullptr;
  int* host_count = nullptr;
};

CudaScoredInstances::CudaScoredInstances(std::size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

CudaScoredInstances::~CudaScoredInstances() = default;

bool CudaScoredInstances::can_hold(std::size_t count) const noexcept {
  return count <= impl_->capacity;
}

PreparedScoredInstances CudaScoredInstances::prepare(
    ScoredMeshInstanceView view, std::size_t maximum_instances,
    float minimum_score, cudaStream_t stream) {
  if (view.count > impl_->capacity ||
      (view.count > 0U &&
       (view.transforms == nullptr || view.scores == nullptr)) ||
      !std::isfinite(minimum_score)) {
    throw std::invalid_argument("invalid scored mesh instance view");
  }
  const std::size_t limit = std::min(view.count, maximum_instances);
  if (limit == 0U) return {};
  cuda_check(cudaMemcpyAsync(impl_->device_world_from_source,
                             view.world_from_source.data(),
                             16U * sizeof(float), cudaMemcpyHostToDevice,
                             stream),
             "copy scored instance world transform");
  prepare_instances_kernel<<<1, 1, 0, stream>>>(
      view.transforms, view.scores, static_cast<int>(view.count),
      static_cast<int>(limit), minimum_score,
      impl_->device_world_from_source, impl_->device_transforms,
      impl_->device_colors, impl_->device_count);
  cuda_check(cudaGetLastError(), "launch scored instance preparation");
  cuda_check(cudaMemcpyAsync(impl_->host_count, impl_->device_count,
                             sizeof(int), cudaMemcpyDeviceToHost, stream),
             "copy scored instance count");
  cuda_check(cudaStreamSynchronize(stream),
             "synchronize scored instance preparation");
  const int count = std::max(*impl_->host_count, 0);
  PreparedScoredInstances output;
  output.transforms = impl_->device_transforms;
  output.colors = impl_->device_colors;
  output.source_indices.resize(static_cast<std::size_t>(count));
  std::iota(output.source_indices.begin(), output.source_indices.end(), 0);
  return output;
}

}  // namespace viz
