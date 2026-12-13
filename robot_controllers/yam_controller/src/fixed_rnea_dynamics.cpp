// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/dynamics.hpp"

#include "yam_controller/yam_model_generated.hpp"

#include <array>
#include <memory>

namespace yam {

std::unique_ptr<DynamicsModel> makeZeroDynamics() {
    return std::make_unique<robot_control::ZeroDynamics<kDof>>();
}

robot_control::AttachedPayload defaultAttachedPayload(
    const std::array<double, 3>& payload_center_of_mass_m) noexcept {
    return robot_control::AttachedPayload{
        .parent_link = generated::kPayloadParent,
        .parent_to_payload = {
            .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            .translation = {0.0, 0.0, 0.0},
        },
        .inertia = {
            .mass_kg = 0.0,
            .center_of_mass_m = payload_center_of_mass_m,
            .inertia_kg_m2 = {},
        },
    };
}

std::unique_ptr<DynamicsModel> makeFixedRneaDynamics(
    const std::array<double, 3>& payload_center_of_mass_m) {
    auto result = std::make_unique<robot_control::FixedRneaDynamics<kDof>>(
        robot_control::ModelView{
            .links = generated::kLinks,
            .degrees_of_freedom = generated::kJointNames.size(),
        },
        defaultAttachedPayload(payload_center_of_mass_m));
    if (!result->valid()) {
        return nullptr;
    }
    return result;
}

}  // namespace yam
