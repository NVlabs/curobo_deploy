// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace viz::detail {

// A robot is one immutable triangle atlas whose vertices are assigned to link
// indices. Link-local visual offsets are baked into vertices when the atlas is
// created. Runtime updates therefore contain only world-from-link matrices.
struct RobotGeometryView {
  const float* vertices = nullptr;        // tightly packed [vertex_count, 3]
  const std::uint32_t* triangle_indices = nullptr;  // [triangle_count, 3]
  const std::uint32_t* vertex_link_indices = nullptr;  // [vertex_count]
  const std::uint8_t* vertex_rgba = nullptr;  // optional [vertex_count, 4]
  std::size_t vertex_count = 0;
  std::size_t triangle_count = 0;
  std::size_t link_count = 0;
};

struct RobotStateView {
  const float* link_transforms = nullptr;  // row-major [link_count, 4, 4]
  std::size_t link_count = 0;
};

struct RobotTrajectoryView {
  const float* link_transforms = nullptr;  // row-major [step_count, link_count, 4, 4]
  std::size_t step_count = 0;
  std::size_t link_count = 0;
  float alpha = 0.12F;
};

}  // namespace viz::detail
