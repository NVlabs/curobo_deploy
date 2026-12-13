// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "box_fitter.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace viz {
namespace {

constexpr int kThreads = 256;
constexpr int kDepthBins = 256;
constexpr int kExtentBins = 64;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kPcaEnterStrength = (1.8F - 1.0F) / (1.8F + 1.0F);
constexpr float kPcaExitStrength = (1.5F - 1.0F) / (1.5F + 1.0F);

void cuda_check(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(result);
  throw std::runtime_error(message.str());
}

__device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__device__ int warp_sum(int value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffU, value, offset);
  }
  return value;
}

__device__ float warp_min(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fminf(value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

__device__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

__device__ void atomic_min_float(float* address, float value) {
  int* bits = reinterpret_cast<int*>(address);
  int previous = *bits;
  while (value < __int_as_float(previous)) {
    const int assumed = previous;
    previous = atomicCAS(bits, assumed, __float_as_int(value));
    if (previous == assumed) break;
  }
}

__device__ void atomic_max_float(float* address, float value) {
  int* bits = reinterpret_cast<int*>(address);
  int previous = *bits;
  while (value > __int_as_float(previous)) {
    const int assumed = previous;
    previous = atomicCAS(bits, assumed, __float_as_int(value));
    if (previous == assumed) break;
  }
}

__device__ int histogram_bin(float value, float lower, float upper, int bins) {
  if (!(upper > lower)) return 0;
  const float scaled = (value - lower) * static_cast<float>(bins) / (upper - lower);
  return max(0, min(bins - 1, static_cast<int>(scaled)));
}

__device__ int quantile_bin(const unsigned int* histogram, int bins,
                            int target_count) {
  int cumulative = 0;
  for (int bin = 0; bin < bins; ++bin) {
    cumulative += static_cast<int>(histogram[bin]);
    if (cumulative >= target_count) return bin;
  }
  return bins - 1;
}

__global__ void fit_boxes_kernel(
    const float* xyz, const float* depth, const std::uint8_t* masks,
    const std::int32_t* mask_indices, std::size_t mask_stride_pixels,
    int pixels, int minimum_points, float minimum_depth, float maximum_depth,
    const float* previous_yaws, const std::uint8_t* previous_active,
    Box3D* boxes, std::uint8_t* valid, int* point_counts, float* yaws,
    std::uint8_t* active) {
  const int object = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int mask_index =
      mask_indices == nullptr ? object : mask_indices[object];
  const std::uint8_t* mask =
      masks + static_cast<std::size_t>(mask_index) * mask_stride_pixels;

  __shared__ unsigned int depth_histogram[kDepthBins];
  __shared__ unsigned int extent_histogram[3 * kExtentBins];
  __shared__ float moments[5];
  __shared__ int accepted_count;
  __shared__ float depth_lower;
  __shared__ float depth_upper;
  __shared__ float yaw;
  __shared__ std::uint8_t pca_active;
  __shared__ float raw_lower[3];
  __shared__ float raw_upper[3];
  __shared__ bool fit_valid;

  depth_histogram[thread] = 0U;
  if (thread == 0) fit_valid = true;
  __syncthreads();

  const float depth_range = maximum_depth - minimum_depth;
  for (int pixel = thread; pixel < pixels; pixel += blockDim.x) {
    const float z = depth[pixel];
    if (mask[pixel] != 0U && isfinite(z) && z >= minimum_depth &&
        z <= maximum_depth) {
      const int bin = histogram_bin(z, minimum_depth, maximum_depth, kDepthBins);
      atomicAdd(&depth_histogram[bin], 1U);
    }
  }
  __syncthreads();

  if (thread == 0) {
    int total = 0;
    for (int bin = 0; bin < kDepthBins; ++bin) {
      total += static_cast<int>(depth_histogram[bin]);
    }
    if (total < minimum_points) {
      fit_valid = false;
    } else {
      const int lower_target = max(1, (total * 5 + 99) / 100);
      const int upper_target = max(1, (total * 95 + 99) / 100);
      const int lower_bin =
          quantile_bin(depth_histogram, kDepthBins, lower_target);
      const int upper_bin =
          quantile_bin(depth_histogram, kDepthBins, upper_target);
      depth_lower = minimum_depth + depth_range *
          static_cast<float>(lower_bin) / static_cast<float>(kDepthBins);
      depth_upper = minimum_depth + depth_range *
          static_cast<float>(upper_bin + 1) / static_cast<float>(kDepthBins);
    }
  }
  __syncthreads();
  if (!fit_valid) {
    if (thread == 0) {
      boxes[object] = Box3D{};
      valid[object] = 0U;
      point_counts[object] = 0;
      yaws[object] = 0.0F;
      active[object] = 0U;
    }
    return;
  }

  if (thread < 5) moments[thread] = 0.0F;
  if (thread == 0) accepted_count = 0;
  __syncthreads();

  float sum_x = 0.0F;
  float sum_y = 0.0F;
  float sum_xx = 0.0F;
  float sum_yy = 0.0F;
  float sum_xy = 0.0F;
  int local_count = 0;
  for (int pixel = thread; pixel < pixels; pixel += blockDim.x) {
    const float z = depth[pixel];
    const float x = xyz[pixel * 3 + 0];
    const float y = xyz[pixel * 3 + 1];
    const float world_z = xyz[pixel * 3 + 2];
    if (mask[pixel] != 0U && isfinite(z) && z >= depth_lower &&
        z <= depth_upper && isfinite(x) && isfinite(y) && isfinite(world_z)) {
      sum_x += x;
      sum_y += y;
      sum_xx += x * x;
      sum_yy += y * y;
      sum_xy += x * y;
      ++local_count;
    }
  }
  sum_x = warp_sum(sum_x);
  sum_y = warp_sum(sum_y);
  sum_xx = warp_sum(sum_xx);
  sum_yy = warp_sum(sum_yy);
  sum_xy = warp_sum(sum_xy);
  local_count = warp_sum(local_count);
  if ((thread & 31) == 0) {
    atomicAdd(&moments[0], sum_x);
    atomicAdd(&moments[1], sum_y);
    atomicAdd(&moments[2], sum_xx);
    atomicAdd(&moments[3], sum_yy);
    atomicAdd(&moments[4], sum_xy);
    atomicAdd(&accepted_count, local_count);
  }
  __syncthreads();

  if (thread == 0) {
    if (accepted_count < minimum_points) {
      fit_valid = false;
    } else {
      const float inverse_count = 1.0F / static_cast<float>(accepted_count);
      const float mean_x = moments[0] * inverse_count;
      const float mean_y = moments[1] * inverse_count;
      const float covariance_xx =
          fmaxf(moments[2] * inverse_count - mean_x * mean_x, 0.0F);
      const float covariance_yy =
          fmaxf(moments[3] * inverse_count - mean_y * mean_y, 0.0F);
      const float covariance_xy =
          moments[4] * inverse_count - mean_x * mean_y;
      const float trace = covariance_xx + covariance_yy;
      const float strength = hypotf(covariance_xx - covariance_yy,
                                    2.0F * covariance_xy);
      const float threshold = previous_active[object] != 0U
                                  ? kPcaExitStrength
                                  : kPcaEnterStrength;
      pca_active = trace > 1.0e-8F && strength > threshold * trace ? 1U : 0U;
      if (pca_active != 0U) {
        yaw = 0.5F * atan2f(2.0F * covariance_xy,
                            covariance_xx - covariance_yy);
        if (previous_active[object] != 0U) {
          yaw += nearbyintf((previous_yaws[object] - yaw) / kPi) * kPi;
        }
      } else {
        yaw = 0.0F;
      }
    }
  }
  __syncthreads();
  if (!fit_valid) {
    if (thread == 0) {
      boxes[object] = Box3D{};
      valid[object] = 0U;
      point_counts[object] = accepted_count;
      yaws[object] = 0.0F;
      active[object] = 0U;
    }
    return;
  }

  if (thread < 3) {
    raw_lower[thread] = CUDART_INF_F;
    raw_upper[thread] = -CUDART_INF_F;
  }
  __syncthreads();

  const float cosine = cosf(yaw);
  const float sine = sinf(yaw);
  float local_lower[3] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
  float local_upper[3] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
  for (int pixel = thread; pixel < pixels; pixel += blockDim.x) {
    const float camera_z = depth[pixel];
    const float x = xyz[pixel * 3 + 0];
    const float y = xyz[pixel * 3 + 1];
    const float z = xyz[pixel * 3 + 2];
    if (mask[pixel] != 0U && isfinite(camera_z) && camera_z >= depth_lower &&
        camera_z <= depth_upper && isfinite(x) && isfinite(y) && isfinite(z)) {
      const float projected[3] = {
          cosine * x + sine * y, -sine * x + cosine * y, z};
      for (int axis = 0; axis < 3; ++axis) {
        local_lower[axis] = fminf(local_lower[axis], projected[axis]);
        local_upper[axis] = fmaxf(local_upper[axis], projected[axis]);
      }
    }
  }
  for (int axis = 0; axis < 3; ++axis) {
    const float minimum = warp_min(local_lower[axis]);
    const float maximum = warp_max(local_upper[axis]);
    if ((thread & 31) == 0) {
      atomic_min_float(&raw_lower[axis], minimum);
      atomic_max_float(&raw_upper[axis], maximum);
    }
  }
  __syncthreads();

  for (int index = thread; index < 3 * kExtentBins; index += blockDim.x) {
    extent_histogram[index] = 0U;
  }
  __syncthreads();
  for (int pixel = thread; pixel < pixels; pixel += blockDim.x) {
    const float camera_z = depth[pixel];
    const float x = xyz[pixel * 3 + 0];
    const float y = xyz[pixel * 3 + 1];
    const float z = xyz[pixel * 3 + 2];
    if (mask[pixel] != 0U && isfinite(camera_z) && camera_z >= depth_lower &&
        camera_z <= depth_upper && isfinite(x) && isfinite(y) && isfinite(z)) {
      const float projected[3] = {
          cosine * x + sine * y, -sine * x + cosine * y, z};
      for (int axis = 0; axis < 3; ++axis) {
        const int bin = histogram_bin(projected[axis], raw_lower[axis],
                                      raw_upper[axis], kExtentBins);
        atomicAdd(&extent_histogram[axis * kExtentBins + bin], 1U);
      }
    }
  }
  __syncthreads();

  if (thread == 0) {
    float lower[3]{};
    float upper[3]{};
    const int lower_target = max(1, (accepted_count * 2 + 99) / 100);
    const int upper_target = max(1, (accepted_count * 98 + 99) / 100);
    for (int axis = 0; axis < 3; ++axis) {
      const unsigned int* histogram =
          &extent_histogram[axis * kExtentBins];
      const int lower_bin = quantile_bin(histogram, kExtentBins, lower_target);
      const int upper_bin = quantile_bin(histogram, kExtentBins, upper_target);
      const float range = raw_upper[axis] - raw_lower[axis];
      lower[axis] = raw_lower[axis] + range *
          static_cast<float>(lower_bin) / static_cast<float>(kExtentBins);
      upper[axis] = raw_lower[axis] + range *
          static_cast<float>(upper_bin + 1) / static_cast<float>(kExtentBins);
      if (!isfinite(lower[axis]) || !isfinite(upper[axis]) ||
          upper[axis] < lower[axis]) {
        fit_valid = false;
      }
    }
    if (!fit_valid) {
      boxes[object] = Box3D{};
      valid[object] = 0U;
      point_counts[object] = accepted_count;
      yaws[object] = 0.0F;
      active[object] = 0U;
      return;
    }

    const float center_projected_x = 0.5F * (lower[0] + upper[0]);
    const float center_projected_y = 0.5F * (lower[1] + upper[1]);
    Box3D box{};
    box.center[0] = cosine * center_projected_x - sine * center_projected_y;
    box.center[1] = sine * center_projected_x + cosine * center_projected_y;
    box.center[2] = 0.5F * (lower[2] + upper[2]);
    for (int axis = 0; axis < 3; ++axis) {
      box.half_extent[axis] =
          0.5F * fmaxf(upper[axis] - lower[axis], 0.005F);
    }
    box.quaternion_xyzw[0] = 0.0F;
    box.quaternion_xyzw[1] = 0.0F;
    box.quaternion_xyzw[2] = sinf(0.5F * yaw);
    box.quaternion_xyzw[3] = cosf(0.5F * yaw);
    boxes[object] = box;
    valid[object] = 1U;
    point_counts[object] = accepted_count;
    yaws[object] = yaw;
    active[object] = pca_active;
  }
}

struct TrackOrientation {
  float yaw = 0.0F;
  bool active = false;
  std::uint64_t last_seen_frame = 0;
};

}  // namespace

struct CudaBoxFitter::Impl {
  explicit Impl(std::size_t maximum_objects) : maximum_objects(maximum_objects) {
    if (maximum_objects == 0U || maximum_objects > 1024U) {
      throw std::invalid_argument("box fitter maximum object count is invalid");
    }
    const std::size_t boxes_bytes = maximum_objects * sizeof(Box3D);
    const std::size_t byte_flags = maximum_objects * sizeof(std::uint8_t);
    const std::size_t integer_bytes = maximum_objects * sizeof(int);
    const std::size_t yaw_bytes = maximum_objects * sizeof(float);
    cuda_check(cudaMalloc(&device_raw_boxes, boxes_bytes), "cudaMalloc raw boxes");
    cuda_check(cudaMalloc(&device_compact_boxes, boxes_bytes),
               "cudaMalloc compact boxes");
    cuda_check(cudaMalloc(&device_colors, maximum_objects * 4U),
               "cudaMalloc box colors");
    cuda_check(cudaMalloc(&device_valid, byte_flags), "cudaMalloc box valid");
    cuda_check(cudaMalloc(&device_counts, integer_bytes), "cudaMalloc box counts");
    cuda_check(cudaMalloc(&device_yaws, yaw_bytes), "cudaMalloc box yaws");
    cuda_check(cudaMalloc(&device_active, byte_flags), "cudaMalloc box active");
    cuda_check(cudaMalloc(&device_previous_yaws, yaw_bytes),
               "cudaMalloc previous yaws");
    cuda_check(cudaMalloc(&device_previous_active, byte_flags),
               "cudaMalloc previous active");
    cuda_check(cudaHostAlloc(&host_raw_boxes, boxes_bytes, cudaHostAllocPortable),
               "cudaHostAlloc raw boxes");
    cuda_check(cudaHostAlloc(&host_valid, byte_flags, cudaHostAllocPortable),
               "cudaHostAlloc box valid");
    cuda_check(cudaHostAlloc(&host_counts, integer_bytes, cudaHostAllocPortable),
               "cudaHostAlloc box counts");
    cuda_check(cudaHostAlloc(&host_yaws, yaw_bytes, cudaHostAllocPortable),
               "cudaHostAlloc box yaws");
    cuda_check(cudaHostAlloc(&host_active, byte_flags, cudaHostAllocPortable),
               "cudaHostAlloc box active");
    cuda_check(cudaHostAlloc(&host_previous_yaws, yaw_bytes,
                             cudaHostAllocPortable),
               "cudaHostAlloc previous yaws");
    cuda_check(cudaHostAlloc(&host_previous_active, byte_flags,
                             cudaHostAllocPortable),
               "cudaHostAlloc previous active");
    cuda_check(cudaHostAlloc(&host_colors, maximum_objects * 4U,
                             cudaHostAllocPortable),
               "cudaHostAlloc box colors");
  }

  ~Impl() {
    cudaFreeHost(host_colors);
    cudaFreeHost(host_previous_active);
    cudaFreeHost(host_previous_yaws);
    cudaFreeHost(host_active);
    cudaFreeHost(host_yaws);
    cudaFreeHost(host_counts);
    cudaFreeHost(host_valid);
    cudaFreeHost(host_raw_boxes);
    cudaFree(device_previous_active);
    cudaFree(device_previous_yaws);
    cudaFree(device_active);
    cudaFree(device_yaws);
    cudaFree(device_counts);
    cudaFree(device_valid);
    cudaFree(device_colors);
    cudaFree(device_compact_boxes);
    cudaFree(device_raw_boxes);
  }

  std::size_t maximum_objects;
  Box3D* device_raw_boxes = nullptr;
  Box3D* device_compact_boxes = nullptr;
  std::uint8_t* device_colors = nullptr;
  std::uint8_t* device_valid = nullptr;
  int* device_counts = nullptr;
  float* device_yaws = nullptr;
  std::uint8_t* device_active = nullptr;
  float* device_previous_yaws = nullptr;
  std::uint8_t* device_previous_active = nullptr;
  Box3D* host_raw_boxes = nullptr;
  std::uint8_t* host_valid = nullptr;
  int* host_counts = nullptr;
  float* host_yaws = nullptr;
  std::uint8_t* host_active = nullptr;
  float* host_previous_yaws = nullptr;
  std::uint8_t* host_previous_active = nullptr;
  std::uint8_t* host_colors = nullptr;
  std::uint64_t frame = 0;
  std::unordered_map<std::int32_t, TrackOrientation> orientations;
};

CudaBoxFitter::CudaBoxFitter(std::size_t maximum_objects)
    : impl_(std::make_unique<Impl>(maximum_objects)) {}

CudaBoxFitter::~CudaBoxFitter() = default;

FittedBoxBatch CudaBoxFitter::fit(DetectionBoxFitView view,
                                  bool semantic_view,
                                  cudaStream_t stream) {
  if (view.count == 0U) return {};
  if (view.count > impl_->maximum_objects || view.xyz == nullptr ||
      view.depth == nullptr || view.masks == nullptr ||
      view.track_ids == nullptr || view.class_ids == nullptr ||
      view.width <= 0 || view.height <= 0 || view.minimum_points <= 0 ||
      !(view.minimum_depth < view.maximum_depth)) {
    throw std::invalid_argument("invalid CUDA detection box fit view");
  }
  const std::size_t count = view.count;
  const int pixels = view.width * view.height;
  const std::size_t mask_stride = view.mask_stride_pixels == 0U
                                      ? static_cast<std::size_t>(pixels)
                                      : view.mask_stride_pixels;
  if (mask_stride < static_cast<std::size_t>(pixels)) {
    throw std::invalid_argument("box fit mask stride is smaller than one image");
  }
  ++impl_->frame;
  for (std::size_t index = 0; index < count; ++index) {
    const auto found = impl_->orientations.find(view.track_ids[index]);
    impl_->host_previous_yaws[index] =
        found == impl_->orientations.end() ? 0.0F : found->second.yaw;
    impl_->host_previous_active[index] =
        found != impl_->orientations.end() && found->second.active ? 1U : 0U;
  }

  cuda_check(cudaMemcpyAsync(impl_->device_previous_yaws,
                             impl_->host_previous_yaws,
                             count * sizeof(float), cudaMemcpyHostToDevice,
                             stream),
             "copy previous box yaws");
  cuda_check(cudaMemcpyAsync(impl_->device_previous_active,
                             impl_->host_previous_active,
                             count * sizeof(std::uint8_t),
                             cudaMemcpyHostToDevice, stream),
             "copy previous PCA state");
  fit_boxes_kernel<<<static_cast<unsigned int>(count), kThreads, 0, stream>>>(
      view.xyz, view.depth, view.masks, view.mask_indices, mask_stride, pixels,
      view.minimum_points, view.minimum_depth, view.maximum_depth,
      impl_->device_previous_yaws,
      impl_->device_previous_active, impl_->device_raw_boxes,
      impl_->device_valid, impl_->device_counts, impl_->device_yaws,
      impl_->device_active);
  cuda_check(cudaGetLastError(), "launch visualization box fitter");

  cuda_check(cudaMemcpyAsync(impl_->host_raw_boxes, impl_->device_raw_boxes,
                             count * sizeof(Box3D), cudaMemcpyDeviceToHost,
                             stream),
             "copy fitted boxes");
  cuda_check(cudaMemcpyAsync(impl_->host_valid, impl_->device_valid,
                             count * sizeof(std::uint8_t),
                             cudaMemcpyDeviceToHost, stream),
             "copy fitted box validity");
  cuda_check(cudaMemcpyAsync(impl_->host_counts, impl_->device_counts,
                             count * sizeof(int), cudaMemcpyDeviceToHost,
                             stream),
             "copy fitted box counts");
  cuda_check(cudaMemcpyAsync(impl_->host_yaws, impl_->device_yaws,
                             count * sizeof(float), cudaMemcpyDeviceToHost,
                             stream),
             "copy fitted box yaws");
  cuda_check(cudaMemcpyAsync(impl_->host_active, impl_->device_active,
                             count * sizeof(std::uint8_t),
                             cudaMemcpyDeviceToHost, stream),
             "copy fitted PCA state");
  cuda_check(cudaStreamSynchronize(stream), "synchronize visualization box fit");

  FittedBoxBatch batch;
  batch.results.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    if (impl_->host_valid[index] == 0U) continue;
    const std::size_t compact_index = batch.results.size();
    cuda_check(cudaMemcpyAsync(impl_->device_compact_boxes + compact_index,
                               impl_->device_raw_boxes + index, sizeof(Box3D),
                               cudaMemcpyDeviceToDevice, stream),
               "compact fitted box");
    batch.results.push_back(DetectionBoxFitResult{
        index, view.track_ids[index], view.class_ids[index],
        impl_->host_counts[index], impl_->host_raw_boxes[index]});
    impl_->orientations[view.track_ids[index]] = TrackOrientation{
        impl_->host_yaws[index], impl_->host_active[index] != 0U, impl_->frame};
    if (semantic_view) {
      std::uint8_t* color = impl_->host_colors + compact_index * 4U;
      color[0] = 0U;
      color[1] = 0U;
      color[2] = 0U;
      color[3] = static_cast<std::uint8_t>(
          view.class_ids[index] == 2
              ? 1
              : (view.class_ids[index] == 1
                     ? view.track_ids[index] % 5 + 9
                     : view.track_ids[index] % 7 + 2));
    } else {
      const std::uint32_t hash = std::uint32_t(view.track_ids[index]) * 1664525U + 1013904223U;
      std::uint8_t* color = impl_->host_colors + compact_index * 4U;
      for (int channel = 0; channel < 3; ++channel)
        color[channel] = std::uint8_t(63.75F + .75F * float((hash >> (8 * channel)) & 255U));
      color[3] = 255U;
    }
  }
  if (!batch.results.empty()) {
    cuda_check(cudaMemcpyAsync(impl_->device_colors, impl_->host_colors,
                               batch.results.size() * 4U,
                               cudaMemcpyHostToDevice, stream),
               "copy fitted box colors");
  }

  if ((impl_->frame & 255U) == 0U) {
    for (auto iterator = impl_->orientations.begin();
         iterator != impl_->orientations.end();) {
      if (impl_->frame - iterator->second.last_seen_frame > 600U) {
        iterator = impl_->orientations.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }
  batch.device_boxes = impl_->device_compact_boxes;
  batch.device_colors = impl_->device_colors;
  return batch;
}

}  // namespace viz
