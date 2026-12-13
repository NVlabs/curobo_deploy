// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace viz::detail {
// Solve column-major world-to-clip * world = NDC at the pixel center.
inline std::optional<std::array<float, 3>> unproject(
    const std::array<float, 16>& mvp, int x, int y_bottom, float depth,
    int width, int height) {
  if (width <= 0 || height <= 0 || x < 0 || x >= width || y_bottom < 0 ||
      y_bottom >= height || !std::isfinite(depth) || depth < 0 || depth >= 1)
    return std::nullopt;
  double a[4][5]{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) a[r][c] = mvp[c * 4 + r];
  a[0][4] = 2.0 * (x + 0.5) / width - 1.0;
  a[1][4] = 2.0 * (y_bottom + 0.5) / height - 1.0;
  a[2][4] = 2.0 * depth - 1.0;
  a[3][4] = 1.0;
  for (int c = 0; c < 4; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 4; ++r)
      if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
    if (std::abs(a[pivot][c]) < 1e-12) return std::nullopt;
    for (int k = 0; k < 5; ++k) std::swap(a[c][k], a[pivot][k]);
    const double divisor = a[c][c];
    for (int k = c; k < 5; ++k) a[c][k] /= divisor;
    for (int r = 0; r < 4; ++r) {
      if (r == c) continue;
      const double scale = a[r][c];
      for (int k = c; k < 5; ++k) a[r][k] -= scale * a[c][k];
    }
  }
  if (std::abs(a[3][4]) < 1e-12) return std::nullopt;
  std::array<float, 3> result{};
  for (int r = 0; r < 3; ++r) {
    result[r] = static_cast<float>(a[r][4] / a[3][4]);
    if (!std::isfinite(result[r])) return std::nullopt;
  }
  return result;
}
}  // namespace viz::detail
