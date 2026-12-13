// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/dynamics.hpp"
#include "yam_controller/types.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>

namespace {

double squaredArmNorm(const yam::JointVector& vector) {
    double result = 0.0;
    for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
        result += vector[joint] * vector[joint];
    }
    return result;
}

}  // namespace

int main() {
    auto dynamics = yam::makeFixedRneaDynamics(std::array<double, 3>{0.0, 0.0, 0.08});

    const yam::JointVector position{0.2, 0.8, 1.0, -0.3, 0.25, -0.4, -0.03};
    yam::JointVector gravity_zero{};
    yam::JointVector gravity_one{};
    yam::JointVector gravity_two{};
    auto payload = yam::defaultAttachedPayload({0.0, 0.0, 0.08});
    payload.inertia.mass_kg = 0.0;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->gravity(position, gravity_zero));
    payload.inertia.mass_kg = 1.0;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->gravity(position, gravity_one));
    payload.inertia.mass_kg = 2.0;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->gravity(position, gravity_two));

    assert(squaredArmNorm(gravity_zero) > 1e-6);
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        assert(std::isfinite(gravity_zero[joint]));
        assert(std::isfinite(gravity_one[joint]));
        const double first_payload = gravity_one[joint] - gravity_zero[joint];
        const double second_payload = gravity_two[joint] - gravity_zero[joint];
        assert(std::abs(second_payload - 2.0 * first_payload) < 1e-10);
    }

    yam::JointVector zero{};
    yam::JointVector inverse{};
    payload.inertia.mass_kg = 1.0;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->inverseDynamics(position, zero, zero, inverse));
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        assert(std::abs(inverse[joint] - gravity_one[joint]) < 1e-12);
    }

    const yam::JointVector velocity{0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.01};
    const yam::JointVector acceleration{0.5, -0.25, 0.1, -0.2, 0.3, 0.15, -0.05};
    payload.inertia.mass_kg = 0.75;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->inverseDynamics(position, velocity, acceleration, inverse));
    for (double value : inverse) {
        assert(std::isfinite(value));
    }

    yam::JointVector before_mass_update{};
    yam::JointVector after_mass_update{};
    payload.inertia.mass_kg = 0.0;
    assert(dynamics->updateAttachedPayload(payload));
    assert(dynamics->gravity(position, before_mass_update));
    assert(dynamics->updateLinkMass("link2", 2.0));
    assert(dynamics->gravity(position, after_mass_update));
    assert(squaredArmNorm(after_mass_update) != squaredArmNorm(before_mass_update));
    assert(!dynamics->updateLinkMass("missing_link", 1.0));
    assert(!dynamics->updateLinkMass("link2", -1.0));

    yam::JointVector invalid_position = position;
    invalid_position[2] = std::nan("");
    assert(!dynamics->gravity(invalid_position, inverse));
    payload.inertia.mass_kg = -0.1;
    assert(!dynamics->updateAttachedPayload(payload));
    return 0;
}
