// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "detection_scene.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace viz {
namespace {

constexpr int kThreads = 256;

void cuda_check(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(result);
  throw std::runtime_error(message.str());
}

struct Candidate {
  std::int32_t source_index;
  std::int32_t track_id;
  std::int32_t class_id;
  std::int32_t x_min;
  std::int32_t y_min;
  std::int32_t x_max;
  std::int32_t y_max;
  float score;
  float mask_threshold;
  float crop_x;
  float crop_y;
  float crop_width;
  float crop_height;
};

struct CandidateStats {
  int raw_pixels;
  int effective_pixels;
  int robot_overlap_pixels;
  int valid_points;
  std::uint8_t active;
  unsigned long long representative_key;
};

struct SceneCounters {
  int valid_depth;
  int robot_mask;
  int robot_points;
  int object_mask;
  int points;
};

__device__ std::uint8_t blend_channel(std::uint8_t image,
                                      std::uint8_t overlay, float alpha) {
  return static_cast<std::uint8_t>(
      fminf(fmaxf(static_cast<float>(image) * (1.0F - alpha) +
                      static_cast<float>(overlay) * alpha,
                  0.0F),
            255.0F));
}

__device__ float bilinear_roi(const float* values, int width, int height,
                              float x, float y) {
  const int x0_unclamped = static_cast<int>(floorf(x));
  const int y0_unclamped = static_cast<int>(floorf(y));
  const int x1_unclamped = x0_unclamped + 1;
  const int y1_unclamped = y0_unclamped + 1;
  const float wx = x - static_cast<float>(x0_unclamped);
  const float wy = y - static_cast<float>(y0_unclamped);
  const int x0 = max(0, min(width - 1, x0_unclamped));
  const int x1 = max(0, min(width - 1, x1_unclamped));
  const int y0 = max(0, min(height - 1, y0_unclamped));
  const int y1 = max(0, min(height - 1, y1_unclamped));
  const float top = values[y0 * width + x0] * (1.0F - wx) +
                    values[y0 * width + x1] * wx;
  const float bottom = values[y1 * width + x0] * (1.0F - wx) +
                       values[y1 * width + x1] * wx;
  return top * (1.0F - wy) + bottom * wy;
}

__global__ void build_geometry_kernel(
    const std::uint8_t* rgb, const float* depth,
    const float* robot_probability, int width, int height,
    int camera_width, int camera_count, const DetectionCamera* cameras,
    float minimum_depth, float maximum_depth, bool robot_visible,
    float robot_threshold, float mask_alpha, float* xyz_camera, float* xyz_world,
    std::uint8_t* valid_depth, std::uint8_t* robot_mask,
    std::uint8_t* image_rgba, SceneCounters* counters) {
  const int pixel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int pixels = width * height;
  if (pixel >= pixels) return;
  const int x = pixel % width;
  const int y = pixel / width;
  const int camera_index = min(x / camera_width, camera_count - 1);
  const int camera_x_pixel = x - camera_index * camera_width;
  const DetectionCamera camera = cameras[camera_index];
  const float z = depth[pixel];
  const bool valid = camera.visible != 0 && isfinite(z) &&
                     z >= minimum_depth && z <= maximum_depth;
  valid_depth[pixel] = valid ? 1U : 0U;
  if (valid) atomicAdd(&counters->valid_depth, 1);

  const float camera_x =
      valid ? (static_cast<float>(camera_x_pixel) - camera.cx) * z / camera.fx
            : 0.0F;
  const float camera_y =
      valid ? (static_cast<float>(y) - camera.cy) * z / camera.fy : 0.0F;
  xyz_camera[pixel * 3 + 0] = camera_x;
  xyz_camera[pixel * 3 + 1] = camera_y;
  xyz_camera[pixel * 3 + 2] = valid ? z : 0.0F;
  xyz_world[pixel * 3 + 0] =
      camera.world_from_camera_cv[0] * camera_x +
      camera.world_from_camera_cv[1] * camera_y +
      camera.world_from_camera_cv[2] * z + camera.world_from_camera_cv[3];
  xyz_world[pixel * 3 + 1] =
      camera.world_from_camera_cv[4] * camera_x +
      camera.world_from_camera_cv[5] * camera_y +
      camera.world_from_camera_cv[6] * z + camera.world_from_camera_cv[7];
  xyz_world[pixel * 3 + 2] =
      camera.world_from_camera_cv[8] * camera_x +
      camera.world_from_camera_cv[9] * camera_y +
      camera.world_from_camera_cv[10] * z + camera.world_from_camera_cv[11];

  const bool robot = robot_visible && robot_probability[pixel] >= robot_threshold;
  robot_mask[pixel] = robot ? 1U : 0U;
  if (robot) atomicAdd(&counters->robot_mask, 1);
  image_rgba[pixel * 4 + 0] =
      robot ? blend_channel(rgb[pixel * 3 + 0], 255U, mask_alpha)
            : rgb[pixel * 3 + 0];
  image_rgba[pixel * 4 + 1] =
      robot ? blend_channel(rgb[pixel * 3 + 1], 70U, mask_alpha)
            : rgb[pixel * 3 + 1];
  image_rgba[pixel * 4 + 2] =
      robot ? blend_channel(rgb[pixel * 3 + 2], 70U, mask_alpha)
            : rgb[pixel * 3 + 2];
  image_rgba[pixel * 4 + 3] = 255U;
}

__global__ void build_masks_kernel(
    const Candidate* candidates, int candidate_count,
    const float* roi_probabilities,
    int detection_capacity, int roi_width,
    int roi_height, int width, int height, const std::uint8_t* valid_depth,
    const std::uint8_t* robot_mask, bool suppress_robot_overlap,
    float maximum_robot_overlap, std::uint8_t* masks,
    CandidateStats* stats) {
  const int candidate_index = static_cast<int>(blockIdx.x);
  if (candidate_index >= candidate_count) return;
  const Candidate candidate = candidates[candidate_index];
  const int pixels = width * height;
  std::uint8_t* mask = masks +
      static_cast<std::size_t>(candidate_index) * static_cast<std::size_t>(pixels);
  const float* roi = roi_probabilities + static_cast<std::size_t>(candidate.source_index) * roi_width * roi_height;
  const int box_width = candidate.x_max - candidate.x_min;
  const int box_height = candidate.y_max - candidate.y_min;
  int raw_count = 0;
  int effective_count = 0;
  int overlap_count = 0;
  int valid_count = 0;
  unsigned long long representative = ~0ULL;
  const int center_x = (candidate.x_min + candidate.x_max) / 2;
  const int center_y = (candidate.y_min + candidate.y_max) / 2;

  for (int local = static_cast<int>(threadIdx.x);
       local < box_width * box_height; local += blockDim.x) {
    const int local_x = local % box_width;
    const int local_y = local / box_width;
    const int x = candidate.x_min + local_x;
    const int y = candidate.y_min + local_y;
    const int pixel = y * width + x;
    const float roi_x =
        (static_cast<float>(x) + 0.5F - candidate.crop_x) *
            roi_width / candidate.crop_width - 0.5F;
    const float roi_y =
        (static_cast<float>(y) + 0.5F - candidate.crop_y) *
            roi_height / candidate.crop_height - 0.5F;
    const bool inside_crop = x + 0.5F >= candidate.crop_x &&
        x + 0.5F < candidate.crop_x + candidate.crop_width &&
        y + 0.5F >= candidate.crop_y &&
        y + 0.5F < candidate.crop_y + candidate.crop_height;
    const bool raw = inside_crop && bilinear_roi(roi, roi_width, roi_height, roi_x, roi_y) >= candidate.mask_threshold;
    const bool overlaps_robot = raw && robot_mask[pixel] != 0U;
    const bool remove_robot = suppress_robot_overlap && candidate.class_id == 0;
    const bool effective = raw && !(remove_robot && overlaps_robot);
    mask[pixel] = effective ? 1U : 0U;
    raw_count += raw ? 1 : 0;
    effective_count += effective ? 1 : 0;
    overlap_count += overlaps_robot ? 1 : 0;
    const bool usable = effective && valid_depth[pixel] != 0U;
    valid_count += usable ? 1 : 0;
    if (usable) {
      const int dx = x - center_x;
      const int dy = y - center_y;
      const unsigned int distance = static_cast<unsigned int>(dx * dx + dy * dy);
      representative = min(
          representative,
          (static_cast<unsigned long long>(distance) << 32U) |
              static_cast<unsigned int>(pixel));
    }
  }

  __shared__ int shared_raw[kThreads];
  __shared__ int shared_effective[kThreads];
  __shared__ int shared_overlap[kThreads];
  __shared__ int shared_valid[kThreads];
  __shared__ unsigned long long shared_representative[kThreads];
  const int thread = static_cast<int>(threadIdx.x);
  shared_raw[thread] = raw_count;
  shared_effective[thread] = effective_count;
  shared_overlap[thread] = overlap_count;
  shared_valid[thread] = valid_count;
  shared_representative[thread] = representative;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset /= 2) {
    if (thread < offset) {
      shared_raw[thread] += shared_raw[thread + offset];
      shared_effective[thread] += shared_effective[thread + offset];
      shared_overlap[thread] += shared_overlap[thread + offset];
      shared_valid[thread] += shared_valid[thread + offset];
      shared_representative[thread] = min(shared_representative[thread],
                                          shared_representative[thread + offset]);
    }
    __syncthreads();
  }
  if (thread == 0) {
    const bool overlap_suppressed = suppress_robot_overlap &&
        candidate.class_id == 0 && shared_raw[0] > 0 &&
        static_cast<float>(shared_overlap[0]) /
                static_cast<float>(shared_raw[0]) >= maximum_robot_overlap;
    stats[candidate_index].raw_pixels = shared_raw[0];
    stats[candidate_index].effective_pixels = shared_effective[0];
    stats[candidate_index].robot_overlap_pixels = shared_overlap[0];
    stats[candidate_index].valid_points = shared_valid[0];
    stats[candidate_index].active =
        shared_raw[0] > 0 && !overlap_suppressed ? 1U : 0U;
    stats[candidate_index].representative_key = shared_representative[0];
  }
  (void)detection_capacity;
}

__global__ void compose_labels_kernel(
    const Candidate* candidates, const CandidateStats* stats,
    int candidate_count, const std::uint8_t* masks, int pixels,
    std::uint32_t* labels, std::uint8_t* semantic_keys,
    SceneCounters* counters) {
  const int pixel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pixel >= pixels) return;
  std::uint32_t label = 0U;
  std::uint8_t key = 0U;
  bool object = false;
  for (int index = 0; index < candidate_count; ++index) {
    if (stats[index].active == 0U ||
        masks[static_cast<std::size_t>(index) * pixels + pixel] == 0U) {
      continue;
    }
    const Candidate candidate = candidates[index];
    label = static_cast<std::uint32_t>(candidate.track_id);
    key = static_cast<std::uint8_t>(
        candidate.track_id % 7 + 2);
    object = object || candidate.class_id == 0;
  }
  labels[pixel] = label;
  semantic_keys[pixel] = key;
  if (object) atomicAdd(&counters->object_mask, 1);
}

__global__ void compact_points_kernel(
    const std::uint8_t* rgb, const float* xyz_world,
    const std::uint8_t* valid_depth, const std::uint8_t* robot_mask,
    const std::uint32_t* labels, const std::uint8_t* semantic_keys,
    int width, int height, int camera_width, int camera_count, int stride,
    bool semantic_view, bool color_by_camera, bool robot_points_only,
    float mask_alpha, float* points,
    std::uint8_t* rgba, int2* point_pixels, SceneCounters* counters) {
  const int pixel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int pixels = width * height;
  if (pixel >= pixels || valid_depth[pixel] == 0U) return;
  if (robot_points_only && robot_mask[pixel] == 0U) return;
  const int x = pixel % width;
  const int y = pixel / width;
  if (x % stride != 0 || y % stride != 0) return;
  const int output = atomicAdd(&counters->points, 1);
  points[output * 3 + 0] = xyz_world[pixel * 3 + 0];
  points[output * 3 + 1] = xyz_world[pixel * 3 + 1];
  points[output * 3 + 2] = xyz_world[pixel * 3 + 2];
  std::uint8_t red = rgb[pixel * 3 + 0];
  std::uint8_t green = rgb[pixel * 3 + 1];
  std::uint8_t blue = rgb[pixel * 3 + 2];
  if (!semantic_view && color_by_camera && camera_count > 1) {
    const int camera_index = min(x / camera_width, camera_count - 1);
    const std::uint8_t tint_red = camera_index == 0 ? 255U : 52U;
    const std::uint8_t tint_green = camera_index == 0 ? 118U : 205U;
    const std::uint8_t tint_blue = camera_index == 0 ? 72U : 235U;
    red = blend_channel(red, tint_red, 0.30F);
    green = blend_channel(green, tint_green, 0.30F);
    blue = blend_channel(blue, tint_blue, 0.30F);
  }
  if (robot_mask[pixel] != 0U) {
    red = 255U;
    green = 70U;
    blue = 70U;
    atomicAdd(&counters->robot_points, 1);
  } else if (!semantic_view && labels[pixel] != 0U && mask_alpha > 0.0F) {
    const std::uint32_t hash = labels[pixel] * 1664525U + 1013904223U;
    const std::uint8_t mask_red = static_cast<std::uint8_t>(
        63.75F + 0.75F * static_cast<float>(hash & 255U));
    const std::uint8_t mask_green = static_cast<std::uint8_t>(
        63.75F + 0.75F * static_cast<float>((hash >> 8U) & 255U));
    const std::uint8_t mask_blue = static_cast<std::uint8_t>(
        63.75F + 0.75F * static_cast<float>((hash >> 16U) & 255U));
    red = blend_channel(red, mask_red, mask_alpha);
    green = blend_channel(green, mask_green, mask_alpha);
    blue = blend_channel(blue, mask_blue, mask_alpha);
  }
  rgba[output * 4 + 0] = red;
  rgba[output * 4 + 1] = green;
  rgba[output * 4 + 2] = blue;
  rgba[output * 4 + 3] = semantic_view
                                  ? (robot_mask[pixel] != 0U
                                         ? 1U
                                         : semantic_keys[pixel])
                                  : 255U;
  point_pixels[output] = make_int2(x, y);
}

__global__ void merge_track_masks_kernel(
    const std::uint8_t* masks, const CandidateStats* stats,
    const int* candidate_track_slots, int candidate_count, int pixels,
    std::uint8_t* track_masks) {
  const int pixel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pixel >= pixels) return;
  for (int candidate = 0; candidate < candidate_count; ++candidate) {
    const int slot = candidate_track_slots[candidate];
    if (slot >= 0 && stats[candidate].active != 0U &&
        masks[static_cast<std::size_t>(candidate) * pixels + pixel] != 0U) {
      track_masks[static_cast<std::size_t>(slot) * pixels + pixel] = 1U;
    }
  }
}

__global__ void compact_boxes_kernel(
    const Candidate* candidates, const int* active_indices, int count,
    Box2D* boxes, std::uint8_t* colors) {
  const int output = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (output >= count) return;
  const Candidate candidate = candidates[active_indices[output]];
  boxes[output] = Box2D{static_cast<float>(candidate.x_min),
                        static_cast<float>(candidate.y_min),
                        static_cast<float>(candidate.x_max),
                        static_cast<float>(candidate.y_max)};
  colors[output * 4 + 0] = 0U;
  colors[output * 4 + 1] = 0U;
  colors[output * 4 + 2] = 0U;
  colors[output * 4 + 3] = static_cast<std::uint8_t>(
      candidate.track_id % 7 + 2);
}

__global__ void gather_points_kernel(
    const float* xyz_camera, const std::uint8_t* valid_depth,
    const std::uint8_t* mask, int pixels, float* output, int* count) {
  const int pixel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pixel >= pixels || valid_depth[pixel] == 0U || mask[pixel] == 0U) return;
  const int destination = atomicAdd(count, 1);
  output[destination * 3 + 0] = xyz_camera[pixel * 3 + 0];
  output[destination * 3 + 1] = xyz_camera[pixel * 3 + 1];
  output[destination * 3 + 2] = xyz_camera[pixel * 3 + 2];
}

__global__ void subsample_points_kernel(const float* input, int input_count,
                                        float* output, int output_count) {
  const int destination =
      static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (destination >= output_count) return;
  const int source = output_count <= 1
                         ? 0
                         : static_cast<int>(
                               static_cast<long long>(destination) *
                               (input_count - 1) / (output_count - 1));
  output[destination * 3 + 0] = input[source * 3 + 0];
  output[destination * 3 + 1] = input[source * 3 + 1];
  output[destination * 3 + 2] = input[source * 3 + 2];
}

int pixel_min(float normalized, int size) {
  if (!std::isfinite(normalized)) return 0;
  return std::clamp(static_cast<int>(std::floor(normalized * size)), 0,
                    size - 1);
}

int pixel_max(float normalized, int size) {
  if (!std::isfinite(normalized)) return 1;
  return std::clamp(static_cast<int>(std::ceil(normalized * size)), 1, size);
}

}  // namespace

struct CudaDetectionScene::Impl {
  Impl(int width_value, int height_value, int capacity_value,
       int roi_width_value, int roi_height_value, int camera_count_value)
      : width(width_value),
        height(height_value),
        capacity(capacity_value),
        roi_width(roi_width_value),
        roi_height(roi_height_value),
        camera_count(camera_count_value),
        maximum_candidates(capacity_value + camera_count_value),
        pixels(width_value * height_value) {
    if (width <= 0 || height <= 0 || capacity <= 0 || capacity > 1024 ||
        roi_width <= 0 || roi_height <= 0 || camera_count <= 0 ||
        width % camera_count != 0) {
      throw std::invalid_argument("invalid detection scene dimensions");
    }
    const std::size_t pixel_count = static_cast<std::size_t>(pixels);
    cuda_check(cudaMalloc(
                   &device_candidates, maximum_candidates * sizeof(Candidate)),
               "allocate scene candidates");
    cuda_check(cudaMalloc(&device_candidate_stats,
                          maximum_candidates * sizeof(CandidateStats)),
               "allocate scene candidate stats");
    cuda_check(cudaMalloc(&device_masks, maximum_candidates * pixel_count),
               "allocate scene masks");
    cuda_check(cudaMalloc(&device_track_masks, maximum_candidates * pixel_count),
               "allocate scene track masks");
    cuda_check(cudaMalloc(&device_xyz_camera, pixel_count * 3U * sizeof(float)),
               "allocate camera points");
    cuda_check(cudaMalloc(&device_xyz_world, pixel_count * 3U * sizeof(float)),
               "allocate world points");
    cuda_check(cudaMalloc(&device_valid_depth, pixel_count),
               "allocate valid depth mask");
    cuda_check(cudaMalloc(&device_robot_mask, pixel_count),
               "allocate robot mask");
    cuda_check(cudaMalloc(&device_image_rgba, pixel_count * 4U),
               "allocate scene image");
    cuda_check(cudaMalloc(&device_labels,
                          pixel_count * sizeof(std::uint32_t)),
               "allocate scene labels");
    cuda_check(cudaMalloc(&device_semantic_keys, pixel_count),
               "allocate scene semantic keys");
    cuda_check(cudaMalloc(&device_points, pixel_count * 3U * sizeof(float)),
               "allocate compact scene points");
    cuda_check(cudaMalloc(&device_point_rgba, pixel_count * 4U),
               "allocate compact scene colors");
    cuda_check(cudaMalloc(&device_point_pixels, pixel_count * sizeof(int2)),
               "allocate compact point pixels");
    cuda_check(cudaMalloc(
                   &device_active_indices, maximum_candidates * sizeof(int)),
               "allocate active detection indices");
    cuda_check(cudaMalloc(&device_candidate_track_slots,
                          maximum_candidates * sizeof(int)),
               "allocate candidate track slots");
    cuda_check(cudaMalloc(
                   &device_boxes_2d, maximum_candidates * sizeof(Box2D)),
               "allocate compact 2D boxes");
    cuda_check(cudaMalloc(&device_box_colors, maximum_candidates * 4U),
               "allocate compact box colors");
    cuda_check(cudaMalloc(&device_cameras,
                          camera_count * sizeof(DetectionCamera)),
               "allocate scene cameras");
    cuda_check(cudaMalloc(&device_counters, sizeof(SceneCounters)),
               "allocate scene counters");
    cuda_check(cudaMalloc(&device_selected_points,
                          pixel_count * 3U * sizeof(float)),
               "allocate selected points");
    cuda_check(cudaMalloc(&device_sampled_points,
                          pixel_count * 3U * sizeof(float)),
               "allocate sampled points");
    cuda_check(cudaMalloc(&device_selected_count, sizeof(int)),
               "allocate selected point count");

    cuda_check(cudaHostAlloc(&host_boxes,
                             capacity * 4U * sizeof(float),
                             cudaHostAllocPortable),
               "allocate host detection boxes");
    cuda_check(cudaHostAlloc(&host_scores, capacity * sizeof(float),
                             cudaHostAllocPortable),
               "allocate host detection scores");
    cuda_check(cudaHostAlloc(&host_valid, capacity * sizeof(std::int32_t),
                             cudaHostAllocPortable),
               "allocate host detection validity");
    cuda_check(cudaHostAlloc(&host_class_ids,
                             capacity * sizeof(std::int32_t),
                             cudaHostAllocPortable),
               "allocate host class IDs");
    cuda_check(cudaHostAlloc(&host_track_ids,
                             capacity * sizeof(std::int32_t),
                             cudaHostAllocPortable),
               "allocate host track IDs");
    cuda_check(cudaHostAlloc(&host_robot_score, sizeof(float),
                             cudaHostAllocPortable),
               "allocate host robot score");
    cuda_check(cudaHostAlloc(&host_candidate_stats,
                             maximum_candidates * sizeof(CandidateStats),
                             cudaHostAllocPortable),
               "allocate host candidate stats");
    cuda_check(cudaHostAlloc(&host_counters, sizeof(SceneCounters),
                             cudaHostAllocPortable),
               "allocate host scene counters");
    cuda_check(cudaHostAlloc(&host_int2, sizeof(int2), cudaHostAllocPortable),
               "allocate host scene pixel");
    cuda_check(cudaHostAlloc(&host_label, sizeof(std::uint32_t),
                             cudaHostAllocPortable),
               "allocate host scene label");
    cuda_check(cudaHostAlloc(&host_flags, 2U, cudaHostAllocPortable),
               "allocate host scene flags");
    cuda_check(cudaHostAlloc(&host_points, 6U * sizeof(float),
                             cudaHostAllocPortable),
               "allocate host selection points");
    cuda_check(cudaHostAlloc(&host_selected_count, sizeof(int),
                             cudaHostAllocPortable),
               "allocate host selected point count");
  }

  ~Impl() {
    cudaFreeHost(host_selected_count);
    cudaFreeHost(host_points);
    cudaFreeHost(host_flags);
    cudaFreeHost(host_label);
    cudaFreeHost(host_int2);
    cudaFreeHost(host_counters);
    cudaFreeHost(host_candidate_stats);
    cudaFreeHost(host_robot_score);
    cudaFreeHost(host_track_ids);
    cudaFreeHost(host_class_ids);
    cudaFreeHost(host_valid);
    cudaFreeHost(host_scores);
    cudaFreeHost(host_boxes);
    cudaFree(device_selected_count);
    cudaFree(device_sampled_points);
    cudaFree(device_selected_points);
    cudaFree(device_counters);
    cudaFree(device_cameras);
    cudaFree(device_box_colors);
    cudaFree(device_boxes_2d);
    cudaFree(device_candidate_track_slots);
    cudaFree(device_active_indices);
    cudaFree(device_point_pixels);
    cudaFree(device_point_rgba);
    cudaFree(device_points);
    cudaFree(device_semantic_keys);
    cudaFree(device_labels);
    cudaFree(device_image_rgba);
    cudaFree(device_robot_mask);
    cudaFree(device_valid_depth);
    cudaFree(device_xyz_world);
    cudaFree(device_xyz_camera);
    cudaFree(device_track_masks);
    cudaFree(device_masks);
    cudaFree(device_candidate_stats);
    cudaFree(device_candidates);
  }

  int width;
  int height;
  int capacity;
  int roi_width;
  int roi_height;
  int camera_count;
  int maximum_candidates;
  int pixels;
  Candidate* device_candidates = nullptr;
  CandidateStats* device_candidate_stats = nullptr;
  std::uint8_t* device_masks = nullptr;
  std::uint8_t* device_track_masks = nullptr;
  float* device_xyz_camera = nullptr;
  float* device_xyz_world = nullptr;
  std::uint8_t* device_valid_depth = nullptr;
  std::uint8_t* device_robot_mask = nullptr;
  std::uint8_t* device_image_rgba = nullptr;
  std::uint32_t* device_labels = nullptr;
  std::uint8_t* device_semantic_keys = nullptr;
  float* device_points = nullptr;
  std::uint8_t* device_point_rgba = nullptr;
  int2* device_point_pixels = nullptr;
  int* device_active_indices = nullptr;
  int* device_candidate_track_slots = nullptr;
  Box2D* device_boxes_2d = nullptr;
  std::uint8_t* device_box_colors = nullptr;
  DetectionCamera* device_cameras = nullptr;
  SceneCounters* device_counters = nullptr;
  float* device_selected_points = nullptr;
  float* device_sampled_points = nullptr;
  int* device_selected_count = nullptr;

  float* host_boxes = nullptr;
  float* host_scores = nullptr;
  std::int32_t* host_valid = nullptr;
  std::int32_t* host_class_ids = nullptr;
  std::int32_t* host_track_ids = nullptr;
  float* host_robot_score = nullptr;
  CandidateStats* host_candidate_stats = nullptr;
  SceneCounters* host_counters = nullptr;
  int2* host_int2 = nullptr;
  std::uint32_t* host_label = nullptr;
  std::uint8_t* host_flags = nullptr;
  float* host_points = nullptr;
  int* host_selected_count = nullptr;

  std::vector<Candidate> candidates;
  std::vector<int> active_candidate_indices;
  std::vector<std::int32_t> box_track_ids;
  std::vector<std::int32_t> box_class_ids;
  DetectionSceneResult last_result;
  cudaStream_t last_stream = nullptr;

  int object_index_for_track(std::int32_t track_id) const {
    for (std::size_t index = 0; index < last_result.objects.size(); ++index) {
      if (last_result.objects[index].track_id == track_id) {
        return static_cast<int>(index);
      }
    }
    return -1;
  }

  std::optional<DetectionSceneSelection> resolve_object(int object_index,
                                                         int preferred_x,
                                                         int preferred_y) {
    if (object_index < 0 ||
        object_index >= static_cast<int>(last_result.objects.size())) {
      return std::nullopt;
    }
    int x = preferred_x;
    int y = preferred_y;
    bool use_preferred = x >= 0 && x < width && y >= 0 && y < height;
    if (use_preferred) {
      const std::int32_t track_id = last_result.objects[object_index].track_id;
      for (std::size_t index = 0; index < last_result.objects.size(); ++index) {
        const DetectionSceneObject& candidate = last_result.objects[index];
        if (candidate.track_id == track_id && x >= candidate.box_2d.x_min &&
            x < candidate.box_2d.x_max && y >= candidate.box_2d.y_min &&
            y < candidate.box_2d.y_max) {
          object_index = static_cast<int>(index);
          break;
        }
      }
    }
    const DetectionSceneObject& object = last_result.objects[object_index];
    if (use_preferred) {
      const int pixel = y * width + x;
      const int candidate = active_candidate_indices[object_index];
      cuda_check(cudaMemcpyAsync(
                     host_flags,
                     device_masks + static_cast<std::size_t>(candidate) * pixels +
                         pixel,
                     1U, cudaMemcpyDeviceToHost, last_stream),
                 "copy selected mask flag");
      cuda_check(cudaMemcpyAsync(host_flags + 1, device_valid_depth + pixel, 1U,
                                 cudaMemcpyDeviceToHost, last_stream),
                 "copy selected depth flag");
      cuda_check(cudaStreamSynchronize(last_stream),
                 "synchronize selected pixel flags");
      use_preferred = host_flags[0] != 0U && host_flags[1] != 0U;
    }
    if (!use_preferred) {
      x = object.representative_x;
      y = object.representative_y;
    }
    if (x < 0 || y < 0) return std::nullopt;
    const int pixel = y * width + x;
    cuda_check(cudaMemcpyAsync(host_points, device_xyz_world + pixel * 3,
                               3U * sizeof(float), cudaMemcpyDeviceToHost,
                               last_stream),
               "copy selected world point");
    cuda_check(cudaMemcpyAsync(host_points + 3, device_xyz_camera + pixel * 3,
                               3U * sizeof(float), cudaMemcpyDeviceToHost,
                               last_stream),
               "copy selected camera point");
    cuda_check(cudaStreamSynchronize(last_stream),
               "synchronize selected point");
    DetectionSceneSelection selection;
    selection.source_index = object.source_index;
    selection.track_id = object.track_id;
    selection.class_id = object.class_id;
    selection.score = object.score;
    selection.image_x = x;
    selection.image_y = y;
    std::copy(host_points, host_points + 3, selection.world_point.begin());
    std::copy(host_points + 3, host_points + 6,
              selection.camera_point.begin());
    return selection;
  }
};

CudaDetectionScene::CudaDetectionScene(int width, int height,
                                       int detection_capacity, int roi_width,
                                       int roi_height, int camera_count)
    : impl_(std::make_unique<Impl>(width, height, detection_capacity,
                                   roi_width, roi_height, camera_count)) {}

CudaDetectionScene::~CudaDetectionScene() = default;

bool CudaDetectionScene::matches(const DetectionSceneView& view) const noexcept {
  return impl_->width == view.width && impl_->height == view.height &&
         impl_->capacity == view.detection_capacity &&
         impl_->roi_width == view.roi_width &&
         impl_->roi_height == view.roi_height &&
         impl_->camera_count == static_cast<int>(view.cameras.size());
}

PreparedDetectionScene CudaDetectionScene::prepare(DetectionSceneView view,
                                                   cudaStream_t stream) {
  if (!matches(view) || view.rgb == nullptr || view.depth == nullptr ||
      view.boxes_xyxy == nullptr || view.scores == nullptr ||
      view.valid == nullptr || view.class_ids == nullptr ||
      view.track_ids == nullptr || view.roi_probabilities == nullptr ||
      view.robot_score == nullptr || view.robot_probability == nullptr ||
      view.cameras.empty() ||
      view.width % static_cast<int>(view.cameras.size()) != 0 ||
      view.detection_capacity % static_cast<int>(view.cameras.size()) != 0 ||
      !(view.minimum_depth < view.maximum_depth) ||
      view.point_stride <= 0 || view.minimum_3d_box_points <= 0) {
    throw std::invalid_argument("invalid CUDA detection scene view");
  }
  for (const DetectionCamera& camera : view.cameras) {
    if (!(camera.fx > 0.0F) || !(camera.fy > 0.0F)) {
      throw std::invalid_argument("invalid detection camera intrinsics");
    }
  }
  impl_->last_stream = stream;
  const int camera_count = static_cast<int>(view.cameras.size());
  const int camera_width = view.width / camera_count;
  const std::size_t capacity = static_cast<std::size_t>(impl_->capacity);
  cuda_check(cudaMemcpyAsync(impl_->host_boxes, view.boxes_xyxy,
                             capacity * 4U * sizeof(float),
                             cudaMemcpyDeviceToHost, stream),
             "copy scene detection boxes");
  cuda_check(cudaMemcpyAsync(impl_->host_scores, view.scores,
                             capacity * sizeof(float), cudaMemcpyDeviceToHost,
                             stream),
             "copy scene detection scores");
  cuda_check(cudaMemcpyAsync(impl_->host_valid, view.valid,
                             capacity * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, stream),
             "copy scene detection validity");
  cuda_check(cudaMemcpyAsync(impl_->host_class_ids, view.class_ids,
                             capacity * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, stream),
             "copy scene class IDs");
  cuda_check(cudaMemcpyAsync(impl_->host_track_ids, view.track_ids,
                             capacity * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, stream),
             "copy scene track IDs");
  cuda_check(cudaMemcpyAsync(impl_->host_robot_score, view.robot_score,
                             sizeof(float), cudaMemcpyDeviceToHost, stream),
             "copy scene robot score");
  cuda_check(cudaStreamSynchronize(stream),
             "synchronize scene control metadata");

  DetectionSceneStats scene_stats;
  scene_stats.robot_visible =
      *impl_->host_robot_score >= view.robot_score_threshold;
  impl_->candidates.clear();
  impl_->candidates.reserve(impl_->maximum_candidates);
  for (int index = 0; index < impl_->capacity; ++index) {
    if (impl_->host_valid[index] == 0 || impl_->host_track_ids[index] < 1) {
      continue;
    }
    ++scene_stats.decoded_detections;
    const int class_id = impl_->host_class_ids[index];
    scene_stats.decoded_objects += class_id == 0 ? 1 : 0;
    const float score = impl_->host_scores[index];
    if (class_id != 0 || !view.show_objects || score < view.object_score_threshold ||
        (view.show_selected_track_only && view.focused_track_id >= 0 &&
         impl_->host_track_ids[index] != view.focused_track_id)) continue;
    const float* box = impl_->host_boxes + index * 4;
    const int camera = index / (impl_->capacity / camera_count);
    const int x_min = std::max(camera * camera_width,
                              pixel_min(box[0], impl_->width));
    const int y_min = pixel_min(box[1], impl_->height);
    const int x_max = std::min((camera + 1) * camera_width,
                              pixel_max(box[2], impl_->width));
    const int y_max = pixel_max(box[3], impl_->height);
    if (x_max <= x_min || y_max <= y_min) continue;
    impl_->candidates.push_back(Candidate{
        index, impl_->host_track_ids[index], class_id, x_min, y_min, x_max,
        y_max, score, view.object_mask_threshold,
        box[0] * impl_->width, box[1] * impl_->height,
        (box[2] - box[0]) * impl_->width,
        (box[3] - box[1]) * impl_->height});
  }

  const int candidate_count = static_cast<int>(impl_->candidates.size());
  if (candidate_count > 0) {
    cuda_check(cudaMemcpyAsync(impl_->device_candidates,
                               impl_->candidates.data(),
                               impl_->candidates.size() * sizeof(Candidate),
                               cudaMemcpyHostToDevice, stream),
               "copy scene candidates");
  }
  cuda_check(cudaMemcpyAsync(impl_->device_cameras, view.cameras.data(),
                             view.cameras.size() * sizeof(DetectionCamera),
                             cudaMemcpyHostToDevice, stream),
             "copy scene cameras");
  cuda_check(cudaMemsetAsync(impl_->device_masks, 0,
                             impl_->maximum_candidates *
                                 static_cast<std::size_t>(impl_->pixels),
                             stream),
             "clear scene masks");
  cuda_check(cudaMemsetAsync(impl_->device_counters, 0,
                             sizeof(SceneCounters), stream),
             "clear scene counters");
  const int blocks = (impl_->pixels + kThreads - 1) / kThreads;
  build_geometry_kernel<<<blocks, kThreads, 0, stream>>>(
      view.rgb, view.depth, view.robot_probability, impl_->width, impl_->height,
      camera_width, camera_count, impl_->device_cameras, view.minimum_depth,
      view.maximum_depth, scene_stats.robot_visible, view.robot_mask_threshold, view.mask_alpha, impl_->device_xyz_camera,
      impl_->device_xyz_world, impl_->device_valid_depth,
      impl_->device_robot_mask, impl_->device_image_rgba,
      impl_->device_counters);
  cuda_check(cudaGetLastError(), "launch scene geometry kernel");
  if (candidate_count > 0) {
    build_masks_kernel<<<candidate_count, kThreads, 0, stream>>>(
        impl_->device_candidates, candidate_count, view.roi_probabilities,
        impl_->capacity, impl_->roi_width, impl_->roi_height, impl_->width,
        impl_->height, impl_->device_valid_depth, impl_->device_robot_mask,
        view.suppress_robot_overlap_objects,
        view.maximum_object_robot_overlap, impl_->device_masks,
        impl_->device_candidate_stats);
    cuda_check(cudaGetLastError(), "launch scene mask kernel");
  }
  compose_labels_kernel<<<blocks, kThreads, 0, stream>>>(
      impl_->device_candidates, impl_->device_candidate_stats, candidate_count,
      impl_->device_masks, impl_->pixels, impl_->device_labels,
      impl_->device_semantic_keys, impl_->device_counters);
  cuda_check(cudaGetLastError(), "launch scene label kernel");
  compact_points_kernel<<<blocks, kThreads, 0, stream>>>(
      view.rgb, impl_->device_xyz_world, impl_->device_valid_depth,
      impl_->device_robot_mask, impl_->device_labels,
      impl_->device_semantic_keys, impl_->width, impl_->height,
      camera_width, camera_count, view.point_stride, view.semantic_view,
      view.color_by_camera, view.robot_points_only, view.mask_alpha,
      impl_->device_points, impl_->device_point_rgba,
      impl_->device_point_pixels, impl_->device_counters);
  cuda_check(cudaGetLastError(), "launch scene point kernel");
  if (candidate_count > 0) {
    cuda_check(cudaMemcpyAsync(impl_->host_candidate_stats,
                               impl_->device_candidate_stats,
                               candidate_count * sizeof(CandidateStats),
                               cudaMemcpyDeviceToHost, stream),
               "copy scene candidate stats");
  }
  cuda_check(cudaMemcpyAsync(impl_->host_counters, impl_->device_counters,
                             sizeof(SceneCounters), cudaMemcpyDeviceToHost,
                             stream),
             "copy scene counters");
  cuda_check(cudaStreamSynchronize(stream),
             "synchronize native scene preparation");

  scene_stats.valid_depth_count = impl_->host_counters->valid_depth;
  scene_stats.robot_mask_pixels = impl_->host_counters->robot_mask;
  scene_stats.robot_point_count = impl_->host_counters->robot_points;
  scene_stats.object_mask_pixels = impl_->host_counters->object_mask;
  scene_stats.point_count = impl_->host_counters->points;
  DetectionSceneResult result;
  result.stats = scene_stats;
  impl_->active_candidate_indices.clear();
  impl_->box_track_ids.clear();
  impl_->box_class_ids.clear();
  struct TrackGroup {
    std::int32_t track_id;
    std::int32_t class_id;
    int point_count = 0;
    std::vector<int> candidate_indices;
  };
  std::vector<TrackGroup> track_groups;
  for (int index = 0; index < candidate_count; ++index) {
    const CandidateStats& stats = impl_->host_candidate_stats[index];
    if (stats.active == 0U) continue;
    const Candidate& candidate = impl_->candidates[index];
    DetectionSceneObject object;
    object.source_index = candidate.source_index;
    object.camera_index =
        ((candidate.x_min + candidate.x_max) / 2) / camera_width;
    object.track_id = candidate.track_id;
    object.class_id = candidate.class_id;
    object.score = candidate.score;
    object.box_2d = Box2D{static_cast<float>(candidate.x_min),
                          static_cast<float>(candidate.y_min),
                          static_cast<float>(candidate.x_max),
                          static_cast<float>(candidate.y_max)};
    object.mask_pixels = stats.effective_pixels;
    object.point_count = stats.valid_points;
    if (stats.representative_key != ~0ULL) {
      const int pixel = static_cast<int>(
          static_cast<unsigned int>(stats.representative_key & 0xffffffffULL));
      object.representative_x = pixel % impl_->width;
      object.representative_y = pixel / impl_->width;
    }
    result.objects.push_back(object);
    impl_->active_candidate_indices.push_back(index);
    result.stats.visible_objects += candidate.class_id == 0 ? 1 : 0;
    result.stats.focus_visible = result.stats.focus_visible ||
        (view.focused_track_id >= 0 &&
         candidate.track_id == view.focused_track_id);
    const auto group = std::find_if(
        track_groups.begin(), track_groups.end(),
        [&candidate](const TrackGroup& value) {
          return value.track_id == candidate.track_id &&
                 value.class_id == candidate.class_id;
        });
    if (group == track_groups.end()) {
      track_groups.push_back(TrackGroup{
          candidate.track_id, candidate.class_id, stats.valid_points, {index}});
    } else {
      group->point_count += stats.valid_points;
      group->candidate_indices.push_back(index);
    }
  }
  std::vector<int> candidate_track_slots(candidate_count, -1);
  for (const TrackGroup& group : track_groups) {
    result.stats.visible_object_ids += group.class_id == 0 ? 1 : 0;
    if (!view.draw_3d_boxes ||
        group.point_count < view.minimum_3d_box_points) {
      continue;
    }
    const int slot = static_cast<int>(impl_->box_track_ids.size());
    impl_->box_track_ids.push_back(group.track_id);
    impl_->box_class_ids.push_back(group.class_id);
    for (const int candidate_index : group.candidate_indices) {
      candidate_track_slots[candidate_index] = slot;
    }
  }
  impl_->last_result = result;
  if (!impl_->active_candidate_indices.empty()) {
    cuda_check(cudaMemcpyAsync(
                   impl_->device_active_indices,
                   impl_->active_candidate_indices.data(),
                   impl_->active_candidate_indices.size() * sizeof(int),
                   cudaMemcpyHostToDevice, stream),
               "copy active scene indices");
    const int active_count =
        static_cast<int>(impl_->active_candidate_indices.size());
    compact_boxes_kernel<<<(active_count + kThreads - 1) / kThreads,
                            kThreads, 0, stream>>>(
        impl_->device_candidates, impl_->device_active_indices, active_count,
        impl_->device_boxes_2d, impl_->device_box_colors);
    cuda_check(cudaGetLastError(), "launch compact 2D box kernel");
  }
  if (!impl_->box_track_ids.empty()) {
    cuda_check(cudaMemsetAsync(
                   impl_->device_track_masks, 0,
                   impl_->box_track_ids.size() *
                       static_cast<std::size_t>(impl_->pixels),
                   stream),
               "clear scene track masks");
    cuda_check(cudaMemcpyAsync(
                   impl_->device_candidate_track_slots,
                   candidate_track_slots.data(),
                   candidate_track_slots.size() * sizeof(int),
                   cudaMemcpyHostToDevice, stream),
               "copy candidate track slots");
    merge_track_masks_kernel<<<blocks, kThreads, 0, stream>>>(
        impl_->device_masks, impl_->device_candidate_stats,
        impl_->device_candidate_track_slots, candidate_count, impl_->pixels,
        impl_->device_track_masks);
    cuda_check(cudaGetLastError(), "launch scene track mask merge");
  }

  PreparedDetectionScene prepared;
  prepared.result = result;
  prepared.point_xyz = impl_->device_points;
  prepared.point_rgba = impl_->device_point_rgba;
  prepared.image_rgba = impl_->device_image_rgba;
  prepared.label_map = impl_->device_labels;
  prepared.boxes_2d = impl_->device_boxes_2d;
  prepared.box_colors = impl_->device_box_colors;
  prepared.point_count = static_cast<std::size_t>(scene_stats.point_count);
  prepared.box_count = result.objects.size();
  prepared.width = impl_->width;
  prepared.height = impl_->height;
  prepared.box_fit.xyz = impl_->device_xyz_world;
  prepared.box_fit.depth = view.depth;
  prepared.box_fit.masks = impl_->device_track_masks;
  prepared.box_fit.mask_indices = nullptr;
  prepared.box_fit.mask_stride_pixels = static_cast<std::size_t>(impl_->pixels);
  prepared.box_fit.track_ids = impl_->box_track_ids.data();
  prepared.box_fit.class_ids = impl_->box_class_ids.data();
  prepared.box_fit.count = impl_->box_track_ids.size();
  prepared.box_fit.width = impl_->width;
  prepared.box_fit.height = impl_->height;
  prepared.box_fit.minimum_points = view.minimum_3d_box_points;
  prepared.box_fit.minimum_depth = view.minimum_depth;
  prepared.box_fit.maximum_depth = view.maximum_depth;
  return prepared;
}

void CudaDetectionScene::set_box_results(
    const std::vector<DetectionBoxFitResult>& boxes) {
  for (DetectionSceneObject& object : impl_->last_result.objects) {
    object.box_3d_index = -1;
    object.box_3d = Box3D{};
  }
  for (std::size_t box_index = 0; box_index < boxes.size(); ++box_index) {
    const DetectionBoxFitResult& box = boxes[box_index];
    for (DetectionSceneObject& object : impl_->last_result.objects) {
      if (object.track_id != box.track_id || object.class_id != box.class_id) {
        continue;
      }
      object.box_3d_index = static_cast<int>(box_index);
      object.box_3d = box.box;
      object.point_count = box.point_count;
    }
  }
}

const DetectionSceneResult& CudaDetectionScene::result() const noexcept {
  return impl_->last_result;
}

std::optional<DetectionSceneSelection> CudaDetectionScene::resolve_selection(
    Selection selection) {
  int object_index = -1;
  int preferred_x = selection.image_x;
  int preferred_y = selection.image_y;
  if (selection.type == SelectionType::Point) {
    if (selection.index >=
        static_cast<std::uint32_t>(impl_->last_result.stats.point_count)) {
      return std::nullopt;
    }
    cuda_check(cudaMemcpyAsync(
                   impl_->host_int2,
                   impl_->device_point_pixels + selection.index, sizeof(int2),
                   cudaMemcpyDeviceToHost, impl_->last_stream),
               "copy selected point pixel");
    cuda_check(cudaStreamSynchronize(impl_->last_stream),
               "synchronize selected point pixel");
    preferred_x = impl_->host_int2->x;
    preferred_y = impl_->host_int2->y;
    const int pixel = preferred_y * impl_->width + preferred_x;
    cuda_check(cudaMemcpyAsync(impl_->host_label,
                               impl_->device_labels + pixel,
                               sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                               impl_->last_stream),
               "copy selected point label");
    cuda_check(cudaStreamSynchronize(impl_->last_stream),
               "synchronize selected point label");
    object_index = impl_->object_index_for_track(
        static_cast<std::int32_t>(*impl_->host_label));
  } else if (selection.type == SelectionType::Mask2D) {
    object_index = impl_->object_index_for_track(
        static_cast<std::int32_t>(selection.index));
  } else if (selection.type == SelectionType::Box2D) {
    object_index = selection.index < impl_->last_result.objects.size()
                       ? static_cast<int>(selection.index)
                       : -1;
  } else if (selection.type == SelectionType::Box3D) {
    for (std::size_t index = 0; index < impl_->last_result.objects.size(); ++index) {
      if (impl_->last_result.objects[index].box_3d_index ==
          static_cast<int>(selection.index)) {
        object_index = static_cast<int>(index);
        break;
      }
    }
  }
  return impl_->resolve_object(object_index, preferred_x, preferred_y);
}

std::optional<DetectionSceneSelection> CudaDetectionScene::resolve_pixel(
    int x, int y) {
  if (x < 0 || x >= impl_->width || y < 0 || y >= impl_->height) {
    return std::nullopt;
  }
  const int pixel = y * impl_->width + x;
  cuda_check(cudaMemcpyAsync(impl_->host_label, impl_->device_labels + pixel,
                             sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                             impl_->last_stream),
             "copy scene pixel label");
  cuda_check(cudaStreamSynchronize(impl_->last_stream),
             "synchronize scene pixel label");
  return impl_->resolve_object(
      impl_->object_index_for_track(static_cast<std::int32_t>(*impl_->host_label)),
      x, y);
}

std::optional<DetectionSceneSelection> CudaDetectionScene::resolve_track(
    std::int32_t track_id) {
  return impl_->resolve_object(impl_->object_index_for_track(track_id), -1, -1);
}

DevicePointView CudaDetectionScene::points_camera(
    std::int32_t track_id, std::size_t maximum_points, cudaStream_t stream) {
  if (maximum_points == 0U) {
    throw std::invalid_argument("maximum selected point count must be positive");
  }
  const int object_index = impl_->object_index_for_track(track_id);
  if (object_index < 0) return {};
  const int candidate_index = impl_->active_candidate_indices[object_index];
  const std::uint8_t* mask = impl_->device_masks +
      static_cast<std::size_t>(candidate_index) * impl_->pixels;
  cuda_check(cudaMemsetAsync(impl_->device_selected_count, 0, sizeof(int), stream),
             "clear selected point count");
  const int blocks = (impl_->pixels + kThreads - 1) / kThreads;
  gather_points_kernel<<<blocks, kThreads, 0, stream>>>(
      impl_->device_xyz_camera, impl_->device_valid_depth, mask, impl_->pixels,
      impl_->device_selected_points, impl_->device_selected_count);
  cuda_check(cudaGetLastError(), "launch selected point gather");
  cuda_check(cudaMemcpyAsync(impl_->host_selected_count,
                             impl_->device_selected_count, sizeof(int),
                             cudaMemcpyDeviceToHost, stream),
             "copy selected point count");
  cuda_check(cudaStreamSynchronize(stream),
             "synchronize selected point gather");
  const std::size_t count = static_cast<std::size_t>(
      std::max(*impl_->host_selected_count, 0));
  if (count <= maximum_points) {
    return DevicePointView{impl_->device_selected_points, count};
  }
  const int output_count = static_cast<int>(maximum_points);
  subsample_points_kernel<<<(output_count + kThreads - 1) / kThreads,
                            kThreads, 0, stream>>>(
      impl_->device_selected_points, static_cast<int>(count),
      impl_->device_sampled_points, output_count);
  cuda_check(cudaGetLastError(), "launch selected point subsample");
  return DevicePointView{impl_->device_sampled_points, maximum_points};
}

}  // namespace viz
