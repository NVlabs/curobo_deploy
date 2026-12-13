// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>

namespace robot_deploy {
// Project base -Z (gravity) into OpenCV camera XY and turn it toward image down.
// A vertical optical axis has no preferred roll, so keep the native landscape.
inline int image_rotation_quarters(const std::array<float, 16>& robot_from_camera) {
  const float x = -robot_from_camera[8], y = -robot_from_camera[9];
  const float down[] = {y, x, -y, -x};
  int best = 0;
  for (int i = 1; i < 4; ++i) if (down[i] > down[best]) best = i;
  return best;
}
}  // namespace robot_deploy
