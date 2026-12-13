// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_control/dynamics.hpp"
#include "robot_control/model.hpp"

#include <array>
#include <cassert>
#include <cmath>

int main() {
    constexpr robot_control::LinkModel link{
        .name = "pendulum",
        .parent = -1,
        .joint_index = 0,
        .motion = robot_control::JointMotion::kRevolute,
        .joint_axis = {0.0, 1.0, 0.0},
        .joint_multiplier = 1.0,
        .joint_offset = 0.0,
        .parent_to_link = {
            .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            .translation = {0.0, 0.0, 0.0},
        },
        .inertia = {
            .mass_kg = 2.0,
            .center_of_mass_m = {0.5, 0.0, 0.0},
            .inertia_kg_m2 = {1e-6, 2.0 / 12.0, 1e-6, 0.0, 0.0, 0.0},
        },
    };
    constexpr std::array links{link};
    robot_control::FixedRneaDynamics<1> dynamics(
        robot_control::ModelView{
            .links = links,
            .degrees_of_freedom = 1,
        },
        robot_control::AttachedPayload{
            .parent_link = 0,
            .inertia = {.center_of_mass_m = {0.0, 0.0, 0.0}},
        });
    assert(dynamics.valid());

    robot_control::JointVector<1> q{0.0};
    robot_control::JointVector<1> zero{0.0};
    robot_control::JointVector<1> torque{};
    assert(dynamics.inverseDynamics(q, zero, zero, torque));
    assert(std::abs(torque[0] + 9.81) < 1e-10);

    q[0] = -3.14159265358979323846 / 2.0;
    assert(dynamics.gravity(q, torque));
    assert(std::abs(torque[0]) < 1e-10);

    q[0] = 0.0;
    robot_control::JointVector<1> acceleration{1.0};
    assert(dynamics.inverseDynamics(q, zero, acceleration, torque));
    assert(std::abs(torque[0] - (-9.81 + 2.0 / 3.0)) < 1e-10);
    assert(dynamics.updateLinkMass("pendulum", 1.0));
    assert(!dynamics.updateLinkMass("missing", 1.0));

    constexpr robot_control::LinkModel massless_joint{
        .name = "joint_link",
        .parent = -1,
        .joint_index = 0,
        .motion = robot_control::JointMotion::kRevolute,
        .joint_axis = {0.0, 1.0, 0.0},
        .joint_multiplier = 1.0,
        .joint_offset = 0.0,
        .parent_to_link = {
            .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            .translation = {0.0, 0.0, 0.0},
        },
    };
    constexpr robot_control::LinkModel offset_link{
        .name = "offset_link",
        .parent = 0,
        .joint_index = -1,
        .motion = robot_control::JointMotion::kFixed,
        .joint_axis = {0.0, 0.0, 1.0},
        .joint_multiplier = 1.0,
        .joint_offset = 0.0,
        .parent_to_link = {
            .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            .translation = {1.0, 0.0, 0.0},
        },
    };
    constexpr std::array payload_links{massless_joint, offset_link};
    robot_control::AttachedPayload attachment{
        .parent_link = 0,
        .inertia = {.mass_kg = 1.0},
    };
    robot_control::FixedRneaDynamics<1> relocatable(
        robot_control::ModelView{.links = payload_links, .degrees_of_freedom = 1},
        attachment);
    assert(relocatable.valid());
    robot_control::LinkId offset_id = robot_control::kInvalidLinkId;
    assert(relocatable.findLink("offset_link", offset_id));
    assert(offset_id == 1);
    q[0] = 0.0;
    assert(relocatable.gravity(q, torque));
    assert(std::abs(torque[0]) < 1e-12);
    attachment.parent_link = 1;
    assert(relocatable.updateAttachedPayload(attachment));
    assert(relocatable.gravity(q, torque));
    assert(std::abs(std::abs(torque[0]) - 9.81) < 1e-10);
    return 0;
}
