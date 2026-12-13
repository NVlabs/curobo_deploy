// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "viz/viewer.hpp"

#include <stdexcept>

namespace viz::detail {

[[noreturn]] inline void curobo_unavailable() {
  throw std::runtime_error(
      "Robot kinematics requires a viewer built with VIZ_WITH_CUROBO=ON; "
      "rebuild robot-viz with cuRobo support.");
}

inline void require_curobo() {
  if (!has_curobo()) curobo_unavailable();
}

}  // namespace viz::detail
