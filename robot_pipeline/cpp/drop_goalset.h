// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace robot_deploy {

// Fixed deterministic samples: nominal pose plus base-frame XYZ offsets and
// tool-local axis-angle rotations. The total angular displacement is <= 5 deg.
inline std::vector<std::array<float, 16>> drop_pose_candidates(
    const std::array<float, 16>& center) {
  auto halton = [](int index, int base) {
    float result = 0.0F, factor = 1.0F;
    while (index > 0) {
      factor /= static_cast<float>(base);
      result += factor * static_cast<float>(index % base);
      index /= base;
    }
    return result;
  };
  std::vector<std::array<float, 16>> result(100, center);
  constexpr float ANGLE = 0.0872664626F;
  for (int i = 1; i < 100; ++i) {
    auto& pose = result[i];
    for (int j = 0; j < 3; ++j) {
      constexpr int BASES[] = {2, 3, 5};
      pose[j * 4 + 3] += .02F * (2.0F * halton(i, BASES[j]) - 1.0F);
    }
    const float z = 2.0F * halton(i, 7) - 1.0F;
    const float azimuth = 6.283185307F * halton(i, 11);
    const float radial = std::sqrt(1.0F - z * z);
    const float axis[] = {radial * std::cos(azimuth), radial * std::sin(azimuth), z};
    const float angle = ANGLE * halton(i, 13);
    const float c = std::cos(angle), s = std::sin(angle);
    const float skew[3][3] = {{0, -axis[2], axis[1]}, {axis[2], 0, -axis[0]},
                              {-axis[1], axis[0], 0}};
    float rotation[3][3]{};
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 3; ++col)
        rotation[row][col] = (row == col ? c : 0.0F) +
            (1.0F - c) * axis[row] * axis[col] + s * skew[row][col];
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 3; ++col) {
        pose[row * 4 + col] = 0;
        for (int k = 0; k < 3; ++k)
          pose[row * 4 + col] += center[row * 4 + k] * rotation[k][col];
      }
  }
  return result;
}

}  // namespace robot_deploy
