// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/gripper_contact_limiter.hpp"
#include "yam_controller/velocity_filter.hpp"

#include <cassert>
#include <cmath>

int main() {
    yam::VelocityFilter<32> filter(4, 0.005);
    yam::JointVector velocity{0.004, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    yam::JointVector filtered = filter.update(velocity);
    assert(filtered[0] == 0.0);
    assert(filtered[1] == 1.0);

    velocity[1] = 2.0;
    filtered = filter.update(velocity);
    assert(std::abs(filtered[1] - 1.25) < 1e-12);
    filter.reset();
    filtered = filter.update(velocity);
    assert(filtered[1] == 2.0);

    yam::VelocityFeedbackSelector<8> selector(8, 1.0, 0.5, 3);
    yam::VelocitySelection selected{};
    constexpr std::uint64_t kPeriodNs = 4'000'000;
    for (std::size_t sample = 0; sample < 8; ++sample) {
        const double time_s = static_cast<double>(sample) * 0.004;
        selected = selector.update(
            6.0 * time_s, -4.0, sample * kPeriodNs);
    }
    assert(selected.position_derived_valid);
    assert(selected.using_position_derived);
    assert(std::abs(selected.position_derived_velocity - 6.0) < 1e-10);
    assert(std::abs(selected.velocity - 6.0) < 1e-10);

    // Three consecutive agreeing readings are required before returning to
    // the firmware velocity source.
    for (std::size_t sample = 8; sample < 10; ++sample) {
        const double time_s = static_cast<double>(sample) * 0.004;
        selected = selector.update(
            6.0 * time_s, 6.0, sample * kPeriodNs);
        assert(selected.using_position_derived);
    }
    selected = selector.update(0.24, 6.0, 10 * kPeriodNs);
    assert(!selected.using_position_derived);
    assert(selected.velocity == 6.0);

    yam::GripperContactLimiter limiter(5.0, 0.0001);
    assert(limiter.apply(-0.04, -0.02, 2.0) == -0.04);
    const double held = limiter.apply(-0.04, -0.02, -5.1);
    assert(limiter.limited());
    assert(std::abs(held - (-0.0201)) < 1e-12);
    assert(std::abs(limiter.apply(-0.04, -0.021, -2.0) - (-0.0211)) < 1e-12);
    assert(limiter.apply(-0.01, -0.021, -2.0) == -0.01);
    assert(!limiter.limited());

    yam::GripperContactLimiter disabled(0.0, 0.0001);
    assert(disabled.apply(-0.04, -0.02, -10.0) == -0.04);
    assert(!disabled.limited());

    yam::VelocitySafetyMonitor safety;
    for (std::uint64_t i = 0; i < 8; ++i) {
        // Aliased firmware velocity at rest must not cause a false trip.
        assert(std::abs(safety.update(0.0, -4.0, i * kPeriodNs, 1.5)) <= 1.5);
    }
    safety.reset();
    double checked = 0.0;
    for (std::uint64_t i = 0; i < 4; ++i) {
        checked = safety.update(2.0 * static_cast<double>(i) * .004,
                                2.0, i * kPeriodNs, 1.5);
    }
    assert(checked > 1.5); // Ordinary overspeed: two fresh confirmed samples.
    safety.reset();
    for (std::uint64_t i = 0; i < 3; ++i) {
        checked = safety.update(4.0 * static_cast<double>(i) * .004,
                                -1.0, i * kPeriodNs, 1.5);
    }
    assert(checked >= 3.0); // Extreme motion despite aliased firmware velocity.
    assert(safety.update(.032, -1.0, 2 * kPeriodNs, 1.5) == checked);
    safety.reset();
    for (std::uint64_t i = 0; i < 8; ++i) {
        const double position = (i % 2 == 0 ? .0002 : -.0002);
        assert(std::abs(safety.update(position, 0.0, i * kPeriodNs, 1.5)) <= 1.5);
    }
    return 0;
}
