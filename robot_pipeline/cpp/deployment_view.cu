// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "deployment_view.h"
#include <cuda_runtime.h>
namespace robot_deploy {
__device__ int rotated_index(int x, int y, int width, int height, int rotation) {
  if (rotation == 1) return x * height + height - 1 - y;
  if (rotation == 2) return (height - 1 - y) * width + width - 1 - x;
  if (rotation == 3) return (width - 1 - x) * height + y;
  return y * width + x;
}
__global__ void rgba_kernel(const std::uint8_t* rgb, std::uint8_t* rgba,
                            std::uint8_t* clockwise, int width, int height, int rotation) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height) return;
  const int rotated = rotated_index(i % width, i / width, width, height, rotation);
  for (int c = 0; c < 3; ++c) {
    rgba[4 * i + c] = rgb[3 * i + c];
    clockwise[4 * rotated + c] = rgb[3 * i + c];
  }
  rgba[4 * i + 3] = 255;
  clockwise[4 * rotated + 3] = 255;
}
void copy_view_rgba(const std::uint8_t* rgb, std::uint8_t* rgba, std::uint8_t* clockwise,
                    int width, int height, int rotation, cudaStream_t stream) {
  rgba_kernel<<<(width * height + 255) / 256, 256, 0, stream>>>(rgb, rgba, clockwise, width, height, rotation);
}
// Labels use 0 for background, 1 for robot, and track ID + 2 for objects.
// Coordinates are rotated with RGB, so Viz picking returns the native track ID.
__global__ void mask_kernel(MappingSegmentationInput input, PerceptionSettings settings,
                            ViewSettings view,
                            std::uint32_t* mask, int camera, int cameras, int width, int height, int rotation) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height) return;
  const int x = i % width, y = i / width;
  const int composite = y * (width * cameras) + camera * width + x;
  const float px = (float(x + camera * width) + .5F) / (width * cameras);
  const float py = (float(y) + .5F) / height;
  std::uint32_t label = 0;
  float best = 0;
  for (int slot = camera * (input.detection_capacity / cameras);
       slot < (camera + 1) * (input.detection_capacity / cameras); ++slot) {
    const int kind = input.class_ids[slot];
    if (!input.valid[slot] || input.track_ids[slot] < 0 ||
        kind != 0 || !view.show_objects || input.scores[slot] < settings.object_score) continue;
    const float* box = input.boxes_xyxy + slot * 4;
    if (px < box[0] || px > box[2] || py < box[1] || py > box[3]) continue;
    const float u = fminf(1.F, fmaxf(0.F, (px - box[0]) / fmaxf(box[2] - box[0], 1.e-6F)));
    const float v = fminf(1.F, fmaxf(0.F, (py - box[1]) / fmaxf(box[3] - box[1], 1.e-6F)));
    const int rx = min(input.roi_size - 1, int(u * input.roi_size));
    const int ry = min(input.roi_size - 1, int(v * input.roi_size));
    const float p = input.roi_probabilities[(slot * input.roi_size + ry) * input.roi_size + rx];
    if (p > best && p > settings.object_mask) {
      best = p; label = std::uint32_t(input.track_ids[slot]) + 2U;
    }
  }
  if (view.show_robot && input.robot_score[0] >= settings.robot_score &&
      input.robot_probability[composite] > settings.robot_mask) label = 1;
  const int rotated = rotated_index(x, y, width, height, rotation);
  mask[rotated] = label;
}
void copy_view_mask(MappingSegmentationInput input, PerceptionSettings settings,
                    ViewSettings view,
                    std::uint32_t* mask, int camera, int cameras, int rotation, cudaStream_t stream) {
  constexpr int width = 1280, height = 720;
  mask_kernel<<<(width * height + 255) / 256, 256, 0, stream>>>(
      input, settings, view, mask, camera, cameras, width, height, rotation);
}
__global__ void boxes_kernel(MappingSegmentationInput input, PerceptionSettings settings,
                            ViewSettings view, const float* detections, const float* robot,
                            float* boxes, std::uint8_t* colors, int camera, int cameras, int rotation) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = input.detection_capacity / cameras;
  if (i >= count + 1) return;
  const float* box;
  bool show;
  if (i < count) {
    const int slot = camera * count + i, kind = input.class_ids[slot];
    show = input.valid[slot] && kind == 0 && view.show_objects && input.scores[slot] >= settings.object_score;
    box = detections + slot * 4;
    const std::uint32_t hash = std::uint32_t(input.track_ids[slot]) * 1664525U + 1013904223U;
    for (int c = 0; c < 3; ++c)
      colors[i * 4 + c] = std::uint8_t(63.75F + .75F * float((hash >> (8 * c)) & 255U));
  } else if (i == count) {
    box = robot + camera * 4;
    show = false;  // The robot is shown as a mask, without a detection box.
    colors[i * 4] = 239; colors[i * 4 + 1] = 68; colors[i * 4 + 2] = 68;
  }
  // Fusion uses composite coordinates for object boxes; robot boxes stay camera local.
  const bool composite = i != count;
  float x0 = composite ? box[0] * cameras - camera : box[0], y0 = box[1];
  float x1 = composite ? box[2] * cameras - camera : box[2], y1 = box[3];
  for (int turn = 0; turn < rotation; ++turn) {
    const float next_x0 = 1.F - y1, next_x1 = 1.F - y0;
    y0 = x0; y1 = x1; x0 = next_x0; x1 = next_x1;
  }
  const float width = rotation % 2 ? 720.F : 1280.F;
  const float height = rotation % 2 ? 1280.F : 720.F;
  boxes[i * 4] = x0 * width;
  boxes[i * 4 + 1] = y0 * height;
  boxes[i * 4 + 2] = x1 * width;
  boxes[i * 4 + 3] = y1 * height;
  colors[i * 4 + 3] = show ? 255 : 0;
  if (!show) for (int c = 0; c < 4; ++c) boxes[i * 4 + c] = 2.F;
}
void copy_view_boxes(MappingSegmentationInput input, PerceptionSettings settings, ViewSettings view,
                     const float* detections, const float* robot, float* boxes, std::uint8_t* colors,
                     int camera, int cameras, int rotation, cudaStream_t stream) {
  const int count = input.detection_capacity / cameras + 1;
  boxes_kernel<<<(count + 127) / 128, 128, 0, stream>>>(input, settings, view, detections, robot, boxes, colors, camera, cameras, rotation);
}
}  // namespace robot_deploy
