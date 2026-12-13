// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline GPU checks: no camera, controller, or robot commands.
#include "deployment_view.h"
#include "image_orientation.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace robot_deploy;

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  try {
    std::vector<void*> allocations;
    auto allocate = [&]<class T>(int count) {
      T* p = nullptr;
      require(cudaMallocManaged(&p, count * sizeof(T)) == cudaSuccess, "allocation failed");
      allocations.push_back(p);
      std::fill(p, p + count, T{});
      return p;
    };
    auto* rgb = allocate.operator()<std::uint8_t>(18);
    auto* rgba = allocate.operator()<std::uint8_t>(24);
    auto* rotated = allocate.operator()<std::uint8_t>(24);
    for (int i = 0; i < 18; ++i) rgb[i] = i;
    auto* probability = allocate.operator()<float>(1280 * 720);
    probability[82 * 1280 + 37] = 1.F;
    auto* mask = allocate.operator()<std::uint32_t>(1280 * 720);
    auto* score = allocate.operator()<float>(1); *score = 1.F;
    auto* valid = allocate.operator()<std::int32_t>(1); *valid = 1;
    auto* kind = allocate.operator()<std::int32_t>(1);
    auto* track = allocate.operator()<std::int32_t>(1); *track = 5;
    auto* detection = allocate.operator()<float>(4);
    detection[0] = .1F; detection[1] = .2F; detection[2] = .4F; detection[3] = .6F;
    auto* boxes = allocate.operator()<float>(8);
    auto* colors = allocate.operator()<std::uint8_t>(8);
    MappingSegmentationInput input{};
    input.detection_capacity = 1;
    input.valid = valid; input.class_ids = kind; input.track_ids = track;
    input.scores = score; input.robot_score = score; input.robot_probability = probability;
    PerceptionSettings settings{};
    ViewSettings view{}; view.show_objects = false; view.show_robot = true;
    const float xy[][2] = {{0, -1}, {-1, 0}, {0, 1}, {1, 0}};
    const float expected_boxes[][4] = {{.1F,.2F,.4F,.6F}, {.4F,.1F,.8F,.4F},
                                      {.6F,.4F,.9F,.8F}, {.2F,.6F,.6F,.9F}};
    for (int q = 0; q < 4; ++q) {
      const auto [x,y] = std::array<float,2>{xy[q][0], xy[q][1]};
      const std::array<float,16> pose{y,-x,0,.03F, 0,0,-1,.73F, x,y,0,.6F, 0,0,0,1};
      require(image_rotation_quarters(pose) == q, "gravity orientation mismatch");
      copy_view_rgba(rgb, rgba, rotated, 3, 2, q, nullptr);
      view.show_objects = false;
      copy_view_mask(input, settings, view, mask, 0, 1, q, nullptr);
      view.show_objects = true;
      copy_view_boxes(input, settings, view, detection, detection, boxes, colors, 0, 1, q, nullptr);
      require(cudaDeviceSynchronize() == cudaSuccess, "kernel failed");
      for (int sy = 0; sy < 2; ++sy) for (int sx = 0; sx < 3; ++sx) {
        const int index[] = {sy*3+sx, sx*2+1-sy, (1-sy)*3+2-sx, (2-sx)*2+sy};
        for (int c = 0; c < 3; ++c) {
          require(rotated[4*index[q]+c] == rgb[3*(sy*3+sx)+c], "RGB rotation mismatch");
          require(rgba[4*(sy*3+sx)+c] == rgb[3*(sy*3+sx)+c], "native RGB modified");
        }
        require(rotated[4*index[q]+3] == 255, "alpha mismatch");
      }
      const int index[] = {82*1280+37, 37*720+719-82, (719-82)*1280+1279-37, (1279-37)*720+82};
      int labeled = 0;
      for (int i = 0; i < 1280*720; ++i) labeled += mask[i] != 0;
      require(labeled == 1 && mask[index[q]] == 1, "mask rotation mismatch");
      for (int c = 0; c < 4; ++c) {
        const int extent = (c % 2 == 0) ? (q % 2 ? 720 : 1280) : (q % 2 ? 1280 : 720);
        require(std::abs(boxes[c] - expected_boxes[q][c]*extent) < .001F, "box rotation mismatch");
      }
      require(colors[3] == 255, "object box hidden");
    }
    for (void* p : allocations) cudaFree(p);
    std::cout << "PASS: four gravity orientations, RGB, masks, boxes; no hardware opened\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
