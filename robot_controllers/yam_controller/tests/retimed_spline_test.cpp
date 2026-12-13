// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/retimed_spline.hpp"

#include <cassert>
#include <cmath>
#include <limits>

int main() {
    auto config = yam::ControllerConfig::yamDefaults();
    yam::RetimedSplineCommandV2 command;
    command.num_spatial_controls = 8;
    command.start_monotonic_ns = 1'000'000'000ULL;
    command.valid_until_monotonic_ns = 20'000'000'000ULL;
    command.gripper_position = -0.01;
    for (auto& x : command.timing_controls) x = 0.04;  // ds/dt = 0.2.
    for (std::size_t k = 4; k < 8; ++k) command.spatial_controls[k][0] = 0.02;
    yam::KinematicState held;
    held.position[6] = command.gripper_position;
    const auto result = yam::buildRetimedSpline(command, held, config);
    assert(result.ok);
    assert(std::abs(result.trajectory.durationS() - 5.0) < 1e-10);
    const auto before = result.trajectory.evaluateSeconds(-1.0);
    const auto after = result.trajectory.evaluateSeconds(6.0);
    assert(before.position[0] == 0.0 && before.velocity[0] == 0.0);
    assert(std::abs(after.position[0] - 0.02) < 1e-12 && after.velocity[0] == 0.0);
    for (double t = .01; t < 4.99; t += .037) {
        const double h = 1e-5;
        const auto q = result.trajectory.evaluateSeconds(t);
        const auto a = result.trajectory.evaluateSeconds(t - h);
        const auto b = result.trajectory.evaluateSeconds(t + h);
        assert(std::abs((b.position[0] - a.position[0]) / (2*h) - q.velocity[0]) < 1e-8);
        assert(std::abs((b.velocity[0] - a.velocity[0]) / (2*h) - q.acceleration[0]) < 1e-7);
        assert(q.position[6] == command.gripper_position && q.velocity[6] == 0.0);
    }
    command.speed_scale = .5;
    const auto slow = yam::buildRetimedSpline(command, held, config);
    assert(slow.ok && std::abs(slow.trajectory.durationS() - 10.0) < 1e-10);
    const auto fast_state = result.trajectory.evaluateSeconds(2.0);
    const auto slow_state = slow.trajectory.evaluateSeconds(4.0);
    assert(std::abs(fast_state.position[0] - slow_state.position[0]) < 1e-12);
    assert(std::abs(fast_state.velocity[0] * .5 - slow_state.velocity[0]) < 1e-12);
    assert(std::abs(fast_state.acceleration[0] * .25 - slow_state.acceleration[0]) < 1e-12);
    const auto jf = result.trajectory.jerkSeconds(2.0);
    const auto js = slow.trajectory.jerkSeconds(4.0);
    assert(std::abs(jf[0] * .125 - js[0]) < 1e-12);
    command.timing_controls[12] = 0.0;
    assert(!yam::buildRetimedSpline(command, held, config).ok);
    command.timing_controls[12] = std::numeric_limits<double>::quiet_NaN();
    assert(!yam::buildRetimedSpline(command, held, config).ok);
    command.timing_controls[12] = .04;
    command.valid_until_monotonic_ns = 2'000'000'000ULL;
    assert(!yam::buildRetimedSpline(command, held, config).ok);
    command.valid_until_monotonic_ns = 20'000'000'000ULL;
    command.spatial_controls[1][0] = .01;
    assert(!yam::buildRetimedSpline(command, held, config).ok);
    command.spatial_controls[1][0] = 0.0;
    command.spatial_controls[4][0] = 10.0;
    assert(!yam::buildRetimedSpline(command, held, config).ok);
    command.spatial_controls[4][0] = .02;
    // Nonuniform timing and its first two derivatives affect v/a/jerk.
    for (std::size_t k = 0; k < yam::kTimingControls; ++k) {
        command.timing_controls[k] = .03 + .02 * static_cast<double>(k) / 31;
    }
    const auto variable = yam::buildRetimedSpline(command, held, config);
    assert(variable.ok);
    auto invalid = command;
    invalid.format_version = 2;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    invalid = command;
    invalid.num_spatial_controls = yam::kMaxSpatialControls + 1;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    invalid = command;
    invalid.num_timing_controls = 31;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    invalid = command;
    invalid.speed_scale = 0;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    invalid = command;
    invalid.timing_controls[0] = -1;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    auto stale = held;
    stale.position[0] = .01;
    assert(!yam::buildRetimedSpline(command, stale, config).ok);
    stale = held;
    stale.velocity[0] = .01;
    assert(!yam::buildRetimedSpline(command, stale, config).ok);
    invalid = command;
    invalid.gripper_position = -.02;
    assert(!yam::buildRetimedSpline(invalid, held, config).ok);
    auto tight = config;
    tight.limits[0].max_velocity = 1e-5;
    assert(!yam::buildRetimedSpline(command, held, tight).ok);
    tight = config;
    tight.limits[0].max_acceleration = 1e-5;
    assert(!yam::buildRetimedSpline(command, held, tight).ok);
    tight = config;
    tight.limits[0].max_jerk = 1e-5;
    assert(!yam::buildRetimedSpline(command, held, tight).ok);
    for (double t = .1; t < variable.trajectory.durationS() - .1; t += .09) {
        const double h = 1e-5;
        const auto a = variable.trajectory.evaluateSeconds(t-h);
        const auto b = variable.trajectory.evaluateSeconds(t+h);
        const auto q = variable.trajectory.evaluateSeconds(t);
        assert(std::abs((b.position[0]-a.position[0])/(2*h)-q.velocity[0]) < 1e-7);
        assert(std::abs((b.acceleration[0]-a.acceleration[0])/(2*h)-variable.trajectory.jerkSeconds(t)[0]) < 1e-6);
    }
}
