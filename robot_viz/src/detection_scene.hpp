// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "box_fitter.hpp"
#include "viz/viewer.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace viz {

struct PreparedDetectionScene {
  DetectionSceneResult result;
  const float* point_xyz = nullptr;
  const std::uint8_t* point_rgba = nullptr;
  const std::uint8_t* image_rgba = nullptr;
  const std::uint32_t* label_map = nullptr;
  const Box2D* boxes_2d = nullptr;
  const std::uint8_t* box_colors = nullptr;
  std::size_t point_count = 0;
  std::size_t box_count = 0;
  int width = 0;
  int height = 0;
  DetectionBoxFitView box_fit{};
};

class CudaDetectionScene {
 public:
  CudaDetectionScene(int width, int height, int detection_capacity,
                     int roi_width, int roi_height, int camera_count);
  ~CudaDetectionScene();

  CudaDetectionScene(const CudaDetectionScene&) = delete;
  CudaDetectionScene& operator=(const CudaDetectionScene&) = delete;

  bool matches(const DetectionSceneView& view) const noexcept;
  PreparedDetectionScene prepare(DetectionSceneView view,
                                 cudaStream_t stream);
  void set_box_results(const std::vector<DetectionBoxFitResult>& boxes);
  const DetectionSceneResult& result() const noexcept;

  std::optional<DetectionSceneSelection> resolve_selection(
      Selection selection);
  std::optional<DetectionSceneSelection> resolve_pixel(int x, int y);
  std::optional<DetectionSceneSelection> resolve_track(
      std::int32_t track_id);
  DevicePointView points_camera(std::int32_t track_id,
                                std::size_t maximum_points,
                                cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace viz
