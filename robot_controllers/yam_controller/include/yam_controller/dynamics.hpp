// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <memory>

#include "robot_control/dynamics.hpp"
#include "yam_controller/types.hpp"

namespace yam {

using DynamicsModel = robot_control::DynamicsModel<kDof>;

std::unique_ptr<DynamicsModel> makeZeroDynamics();
std::unique_ptr<DynamicsModel> makeFixedRneaDynamics(
    const std::array<double, 3>& payload_center_of_mass_m);
robot_control::AttachedPayload defaultAttachedPayload(
    const std::array<double, 3>& payload_center_of_mass_m = {}) noexcept;

}  // namespace yam
