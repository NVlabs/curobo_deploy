// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone offline CUDA check, including the production implementation.
#include "postprocess.cu"  // Compile with SceneFields cpp_runtime/neural/src in the include path.
#include <cassert>
#include <cstdio>

__global__ void check_regions(int* results) {
  // Concave L, inclusive edges. Four corners, not just the box center.
  float region[robot_deploy::kRegionRowSize] = {1, 6, 0,0, 1,0, 1,.4F, .4F,.4F, .4F,1, 0,1};
  const float boxes[][4] = {{.1F,.1F,.3F,.9F}, {.6F,.6F,.9F,.9F},
                            {0,0,.4F,1}, {.1F,.1F,.8F,.8F}, {0,0,1,.4F}};
  for (int i=0; i<5; ++i) results[i] = robot_deploy::box_in_region(boxes[i], region);
  region[0] = 0;
  results[5] = robot_deploy::box_in_region(boxes[1], region);
  // Clockwise winding gives identical results.
  region[0] = 1;
  for (int i=0; i<3; ++i) for (int c=0; c<2; ++c) {
    const float tmp = region[2+2*i+c];
    region[2+2*i+c] = region[2+2*(5-i)+c];
    region[2+2*(5-i)+c] = tmp;
  }
  for (int i=0; i<5; ++i) results[6+i] = robot_deploy::box_in_region(boxes[i], region);
}

int main() {
  int* device = nullptr;
  assert(cudaMalloc(&device, 11*sizeof(int)) == cudaSuccess);
  check_regions<<<1,1>>>(device);
  int host[11];
  assert(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess);
  const int expected[] = {1,0,1,0,1,1,1,0,1,0,1};
  for (int i=0; i<11; ++i) assert(host[i] == expected[i]);
  assert(cudaFree(device) == cudaSuccess);
  std::puts("Polygon CUDA containment: 11 cases passed");
}
