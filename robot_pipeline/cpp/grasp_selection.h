// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdexcept>
#include <string>

namespace robot_deploy {

// Point extraction filters by one instance slot. Its returned track ID is the
// identity of that point cloud; Auto may adopt it instead of its initial hint.
inline int resolve_grasp_object(int requested, int selected, int instance_slot,
                                int sampled_points, bool automatic) {
  if (selected < 0 || instance_slot <= 0)
    throw std::invalid_argument("Point extraction returned no valid object instance");
  if (sampled_points < 100)
    throw std::invalid_argument("Object " + std::to_string(selected) + " has " +
        std::to_string(sampled_points) + " grasp input points; at least 100 required");
  if (!automatic && selected != requested)
    throw std::invalid_argument("Manual selection requested object " +
        std::to_string(requested) + "; point extraction returned object " +
        std::to_string(selected));
  return selected;
}

}  // namespace robot_deploy
