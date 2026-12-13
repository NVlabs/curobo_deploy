// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CUDA display regression: no camera or controller connection.
#include "deployment_view.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void require(bool value) {
  if (!value) throw std::runtime_error("Mapping display assertion failed");
}
template<class T> T* allocate(int count) {
  T* pointer;
  check(cudaMallocManaged(&pointer, count * sizeof(T)));
  std::fill(pointer, pointer + count, T{});
  return pointer;
}

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "GPU unavailable; mapping display check skipped\n";
    return 77;
  }
  SceneFieldsMapperDeviceView map{};
  map.block_size = map.instance_grid_size = map.feature_block_grid_size = 8;
  map.block_voxels = map.instance_grid_voxels = map.feature_grid_voxels = map.color_grid_voxels = 512;
  map.feature_dim = 4;
  map.voxel_size = .1F;
  for (int axis = 0; axis < 3; ++axis) map.grid_shape[axis] = 8;
  auto coords = allocate<std::int32_t>(3), indices = allocate<std::int32_t>(3);
  auto ownership = allocate<std::uint16_t>(512);
  auto features = allocate<__half>(512 * 4), weights = allocate<__half>(512);
  auto colors = allocate<__half>(512 * 4), semantics = allocate<__half>(3 * 4);
  auto rgba = allocate<std::uint8_t>(3 * 4), slots = allocate<std::uint8_t>(3);
  auto centers = allocate<float>(9), voxels = allocate<float>(12);
  auto track_ids = allocate<std::int32_t>(256);
  track_ids[3] = 17;
  map.block_coords = reinterpret_cast<std::uint64_t>(coords);
  map.block_instance_state = reinterpret_cast<std::uint64_t>(ownership);
  map.block_features = reinterpret_cast<std::uint64_t>(features);
  map.block_feature_weight = reinterpret_cast<std::uint64_t>(weights);
  map.block_grid_rgb = reinterpret_cast<std::uint64_t>(colors);
  const int labels[] = {1, 0, 2};
  for (int i = 0; i < 3; ++i) {
    centers[i * 3] = -.35F + i * .1F;
    centers[i * 3 + 1] = centers[i * 3 + 2] = -.35F;
    ownership[i] = i == 2 ? 3 : 0;
    weights[i] = colors[i * 4 + 3] = __float2half(1.F);
    features[i * 4 + labels[i]] = __float2half(1.F);
    for (int channel = 0; channel < 3; ++channel) colors[i * 4 + channel] = __float2half(.25F);
  }
  robot_deploy::launch_pack_mapping_voxels(centers, indices, 3, map, track_ids, 5, 0,
                                           voxels, rgba, semantics, slots, nullptr);
  check(cudaDeviceSynchronize());
  require(rgba[3] == 0 && voxels[3] == 0.F);  // Robot is represented by the URDF.
  for (int channel = 0; channel < 3; ++channel) require(rgba[4 + channel] == 64);
  require(rgba[7] == 255 && rgba[11] == 255);
  require(rgba[8] != 64 || rgba[9] != 64 || rgba[10] != 64);
  const std::uint32_t instance_hash = 17U * 1664525U + 1013904223U;
  for (int c = 0; c < 3; ++c)
    require(rgba[8 + c] == std::uint8_t(63.75F + .75F * float((instance_hash >> (8 * c)) & 255U)));
  for (int i = 0; i < 3; ++i) {
    require(voxels[i * 4 + 3] == (i == 0 ? 0.F : map.voxel_size));
    require(slots[i] == ownership[i]);
    for (int channel = 0; channel < 4; ++channel) {
      const float expected = channel == labels[i] ? 1.F : 0.F;
      require(__half2float(features[i * 4 + channel]) == expected);
      require(__half2float(semantics[i * 4 + channel]) == expected);
    }
  }
  // Slot reuse cannot change a surviving track's color.
  ownership[2] = 4;
  track_ids[4] = 17;
  robot_deploy::launch_pack_mapping_voxels(centers, indices, 3, map, track_ids, 5, 0,
                                           voxels, rgba, semantics, slots, nullptr);
  check(cudaDeviceSynchronize());
  for (int c = 0; c < 3; ++c)
    require(rgba[8 + c] == std::uint8_t(63.75F + .75F * float((instance_hash >> (8 * c)) & 255U)));

  // Recoloring never revives robot geometry, changes map semantics, or changes
  // instance ownership. Mixed mode keeps the scene RGB and objects distinct.
  for (int mode = 0; mode <= 5; ++mode) {
    robot_deploy::launch_pack_mapping_voxels(centers, indices, 3, map, track_ids, mode, 0,
                                             voxels, rgba, semantics, slots, nullptr);
    check(cudaDeviceSynchronize());
    require(voxels[3] == 0.F && rgba[3] == 0);
    require(voxels[7] == map.voxel_size && voxels[11] == map.voxel_size);
    require(slots[2] == 4 && ownership[2] == 4);
    for (int i = 0; i < 3; ++i)
      for (int c = 0; c < 4; ++c) {
        const float expected = c == labels[i] ? 1.F : 0.F;
        require(__half2float(features[i * 4 + c]) == expected);
        require(__half2float(semantics[i * 4 + c]) == expected);
      }
    if (mode == 0) for (int c = 0; c < 3; ++c) require(rgba[8 + c] == 64);
    if (mode == 5) {
      for (int c = 0; c < 3; ++c) {
        require(rgba[4 + c] == 64);
        require(rgba[8 + c] == std::uint8_t(63.75F + .75F * float((instance_hash >> (8 * c)) & 255U)));
      }
    }
  }

  // RGB boxes use detector boxes, rotated pixels, and the same track colors.
  auto detector_boxes = allocate<float>(8), roi_boxes = allocate<float>(8);
  auto scores = allocate<float>(2), other_box = allocate<float>(8), screen_boxes = allocate<float>(16);
  auto valid = allocate<std::int32_t>(2), classes = allocate<std::int32_t>(2), tracks = allocate<std::int32_t>(2);
  auto screen_colors = allocate<std::uint8_t>(16);
  const float detections[]{.1F, .2F, .3F, .4F, .6F, .5F, .8F, .7F};
  std::copy(detections, detections + 8, detector_boxes);
  scores[0] = scores[1] = 1;
  valid[0] = valid[1] = 1;
  tracks[0] = 17; tracks[1] = 18;
  robot_deploy::MappingSegmentationInput input{};
  input.boxes_xyxy = roi_boxes; input.scores = scores; input.valid = valid;
  input.class_ids = classes; input.track_ids = tracks; input.detection_capacity = 2;
  input.robot_score = scores;
  robot_deploy::ViewSettings view{};
  view.show_robot = true;
  robot_deploy::copy_view_boxes(input, {}, view, detector_boxes, other_box,
                                 screen_boxes, screen_colors, 0, 1, 1, nullptr);
  check(cudaDeviceSynchronize());
  require(std::abs(screen_boxes[0] - .6F * 720.F) < .001F);
  require(std::abs(screen_boxes[1] - .1F * 1280.F) < .001F);
  require(std::abs(screen_boxes[2] - .8F * 720.F) < .001F);
  require(std::abs(screen_boxes[3] - .3F * 1280.F) < .001F);
  for (int c = 0; c < 3; ++c) require(screen_colors[c] == rgba[8 + c]);
  require(!std::equal(screen_colors, screen_colors + 3, screen_colors + 4));
  require(screen_colors[2 * 4 + 3] == 0);  // Robot mask stays enabled, box hidden.
  robot_deploy::copy_view_boxes(input, {}, view, detector_boxes, other_box,
                                 screen_boxes, screen_colors, 1, 2, 1, nullptr);
  check(cudaDeviceSynchronize());
  require(std::abs(screen_boxes[0] - .3F * 720.F) < .001F);
  require(std::abs(screen_boxes[1] - .2F * 1280.F) < .001F);
  require(std::abs(screen_boxes[3] - .6F * 1280.F) < .001F);
  // A full instance registry must not recycle the track leased by a planner
  // or held payload when perception continues during long operations.
  auto last_seen = allocate<std::int32_t>(256), allocated = allocate<std::int32_t>(1);
  auto recycled = allocate<std::uint8_t>(256), detection_slots = allocate<std::uint8_t>(2);
  for (int slot = 1; slot < 256; ++slot) { track_ids[slot] = slot; last_seen[slot] = 10; }
  last_seen[3] = 0; tracks[0] = 999; tracks[1] = 1000; allocated[0] = 1;
  map.num_allocated = reinterpret_cast<std::uint64_t>(allocated); map.max_blocks = 1;
  robot_deploy::launch_update_instance_registry(input, 100, track_ids, last_seen,
      detection_slots, recycled, map, nullptr, 3);
  check(cudaDeviceSynchronize());
  require(track_ids[3] == 3 && recycled[3] == 0);
  require(detection_slots[0] != 3 && detection_slots[1] != 3);
  for (void* pointer : std::initializer_list<void*>{last_seen, allocated, recycled, detection_slots}) check(cudaFree(pointer));
  for (void* pointer : std::initializer_list<void*>{coords, indices, ownership, features, weights,
      colors, semantics, rgba, slots, centers, voxels, track_ids, detector_boxes, roi_boxes,
      scores, other_box, screen_boxes, valid, classes, tracks, screen_colors}) check(cudaFree(pointer));
  std::cout << "PASS: hidden robot cells; RGB scene; stable object colors; pixel RGB boxes; semantic and ownership preservation\n";
}
