// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "viz/viewer.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace viz {

struct DetectionBoxFitView {
  const float* xyz = nullptr;             // [height, width, 3], world-space
  const float* depth = nullptr;           // [height, width], camera depth
  const std::uint8_t* masks = nullptr;    // packed mask storage, zero/one
  const std::int32_t* mask_indices = nullptr;
  std::size_t mask_stride_pixels = 0;
  const std::int32_t* track_ids = nullptr;  // host-resident [count]
  const std::int32_t* class_ids = nullptr;  // host-resident [count]
  std::size_t count = 0;
  int width = 0;
  int height = 0;
  int minimum_points = 32;
  float minimum_depth = 0.2F;
  float maximum_depth = 8.0F;
};

struct DetectionBoxFitResult {
  std::size_t source_index = 0;
  std::int32_t track_id = 0;
  std::int32_t class_id = 0;
  int point_count = 0;
  Box3D box{};
};

struct FittedBoxBatch {
  const Box3D* device_boxes = nullptr;
  const std::uint8_t* device_colors = nullptr;
  std::vector<DetectionBoxFitResult> results;
};

class CudaBoxFitter {
 public:
  explicit CudaBoxFitter(std::size_t maximum_objects);
  ~CudaBoxFitter();

  CudaBoxFitter(const CudaBoxFitter&) = delete;
  CudaBoxFitter& operator=(const CudaBoxFitter&) = delete;

  FittedBoxBatch fit(DetectionBoxFitView view, bool semantic_view,
                     cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace viz
