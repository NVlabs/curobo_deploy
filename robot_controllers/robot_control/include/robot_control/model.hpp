// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace robot_control {

enum class JointMotion : std::uint8_t {
    kFixed = 0,
    kRevolute = 1,
    kPrismatic = 2,
};

struct RigidTransform {
    std::array<double, 9> rotation{};
    std::array<double, 3> translation{};
};

struct InertialProperties {
    double mass_kg{0.0};
    std::array<double, 3> center_of_mass_m{};
    // [ixx, iyy, izz, ixy, ixz, iyz] about the center of mass and expressed
    // in the link frame.
    std::array<double, 6> inertia_kg_m2{};
};

struct LinkModel {
    const char* name{nullptr};
    std::int32_t parent{-1};
    std::int32_t joint_index{-1};
    JointMotion motion{JointMotion::kFixed};
    std::array<double, 3> joint_axis{0.0, 0.0, 1.0};
    double joint_multiplier{1.0};
    double joint_offset{0.0};
    RigidTransform parent_to_link{};
    InertialProperties inertia{};
};

using LinkId = std::size_t;
inline constexpr LinkId kInvalidLinkId = static_cast<LinkId>(-1);

struct AttachedPayload {
    LinkId parent_link{kInvalidLinkId};
    RigidTransform parent_to_payload{
        .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        .translation = {0.0, 0.0, 0.0},
    };
    InertialProperties inertia{};
};

struct ModelView {
    std::span<const LinkModel> links;
    std::size_t degrees_of_freedom{0};
};

}  // namespace robot_control
