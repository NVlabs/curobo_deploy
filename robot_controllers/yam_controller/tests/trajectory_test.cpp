// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"
#include "yam_controller/trajectory.hpp"
#include "yam_controller/types.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

yam::CubicBSplineCommandV2 makeCommand(double speed_scale = 1.0) {
    yam::CubicBSplineCommandV2 command;
    command.sequence = 1;
    command.generated_monotonic_ns = 1'000'000'000ULL;
    command.start_monotonic_ns = 1'100'000'000ULL;
    command.valid_until_monotonic_ns = 10'000'000'000ULL;
    command.num_control_points = 5;
    command.control_mode = yam::ControlMode::kTrackCubic;
    command.knot_dt_s = 0.5;
    command.speed_scale = speed_scale;
    for (std::size_t point = 0; point < command.num_control_points; ++point) {
        command.control_points[point][0] = 0.05 * static_cast<double>(point);
    }
    return command;
}

yam::SampledTrajectoryCommandV2 makeSampledCommand(double speed_scale = 1.0) {
    yam::SampledTrajectoryCommandV2 command;
    command.sequence = 2;
    command.generated_monotonic_ns = 1'000'000'000ULL;
    command.start_monotonic_ns = 1'100'000'000ULL;
    command.valid_until_monotonic_ns = 10'000'000'000ULL;
    command.num_samples = 4;
    command.speed_scale = speed_scale;
    constexpr std::array<double, 4> time{0.0, 0.2, 0.5, 1.0};
    constexpr double goal = 0.1;
    for (std::size_t sample = 0; sample < time.size(); ++sample) {
        const double t = time[sample];
        const double t2 = t * t;
        const double t3 = t2 * t;
        const double t4 = t3 * t;
        const double t5 = t4 * t;
        command.position[sample][0] =
            goal * (10.0 * t3 - 15.0 * t4 + 6.0 * t5);
        command.velocity[sample][0] =
            goal * (30.0 * t2 - 60.0 * t3 + 30.0 * t4);
        command.acceleration[sample][0] =
            goal * (60.0 * t - 180.0 * t2 + 120.0 * t3);
        if (sample > 0) {
            command.segment_dt_s[sample - 1] =
                time[sample] - time[sample - 1];
        }
    }
    return command;
}

}  // namespace

int main() {
    const yam::ControllerConfig config = yam::ControllerConfig::yamDefaults();
    const yam::TrajectoryBuilder builder(config);
    const yam::KinematicState start{};
    assert(config.limits[0].max_jerk == 750.0);
    assert(config.limits[6].max_jerk == 500.0);
    assert(config.limits[0].max_velocity == 2.0);
    assert(config.limits[6].max_velocity == .2);

    // Sampled gripper commands use the same velocity cap as cubic targets.
    for (bool opening : {false, true}) {
        auto command = makeSampledCommand();
        command.num_samples = 2;
        command.segment_dt_s[0] = .01;
        yam::KinematicState initial;
        initial.position[6] = opening ? 0. : -.045;
        for (int sample = 0; sample < 2; ++sample) {
            for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
                command.position[sample][joint] = 0.;
                command.velocity[sample][joint] = 0.;
                command.acceleration[sample][joint] = 0.;
            }
        }
        command.position[0][6] = initial.position[6];
        command.position[1][6] = opening ? -.045 : 0.;
        const auto result = builder.build(command, initial);
        assert(result.ok && result.trajectory.durationS() > .01);
        const auto& segment = result.trajectory.segments[0];
        for (int i = 0; i <= 1000; ++i) {
            const auto state = segment.evaluate(segment.duration_s * i / 1000.);
            assert(std::abs(state.velocity[6]) <= .2 + 1.e-10);
        }
        assert(std::abs(segment.evaluate(segment.duration_s).position[6] -
                        command.position[1][6]) < 1.e-10);
    }

    // Each derivative limit can trigger uniform retiming, without changing
    // any point on the path (including between nonuniform sample intervals).
    for (int limiting_derivative = 0; limiting_derivative < 4; ++limiting_derivative) {
        auto limits = config;
        limits.limits[0].max_velocity = limiting_derivative == 0 || limiting_derivative == 3 ? .1 : 100.;
        limits.limits[0].max_acceleration = limiting_derivative == 1 || limiting_derivative == 3 ? .3 : 100.;
        limits.limits[0].max_jerk = limiting_derivative >= 2 ? 3. : 100.;
        const auto source = builder.build(makeSampledCommand(), start);
        const auto retimed = yam::TrajectoryBuilder(limits).build(makeSampledCommand(), start);
        assert(source.ok && retimed.ok);
        const double scale = retimed.trajectory.durationS() / source.trajectory.durationS();
        assert(scale > 1.0);
        for (std::size_t s = 0; s < source.trajectory.segment_count; ++s) {
            const auto& a = source.trajectory.segments[s];
            const auto& b = retimed.trajectory.segments[s];
            assert(std::abs(b.duration_s - a.duration_s * scale) < 1.e-12);
            for (int i = 0; i <= 1000; ++i) {
                const double t = a.duration_s * i / 1000.;
                const auto before = a.evaluate(t);
                const auto after = b.evaluate(t * scale);
                assert(std::abs(before.position[0] - after.position[0]) < 1.e-12);
                assert(std::abs(before.velocity[0] / scale - after.velocity[0]) < 1.e-12);
                assert(std::abs(before.acceleration[0] / (scale * scale) - after.acceleration[0]) < 1.e-12);
                assert(std::abs(after.velocity[0]) <= limits.limits[0].max_velocity);
                assert(std::abs(after.acceleration[0]) <= limits.limits[0].max_acceleration);
                const double time = t * scale;
                const double jerk = 6*b.coefficient[3][0] + 24*b.coefficient[4][0]*time +
                    60*b.coefficient[5][0]*time*time;
                assert(std::abs(jerk) <= limits.limits[0].max_jerk);
            }
        }
        auto expired = makeSampledCommand();
        expired.valid_until_monotonic_ns = expired.start_monotonic_ns + 1'010'000'000ULL;
        const auto rejected = yam::TrajectoryBuilder(limits).build(expired, start);
        assert(!rejected.ok && rejected.message.find("validity") != std::string::npos);
    }

    // Never silently stretch a moving boundary: its outgoing velocity and
    // acceleration must remain unchanged for online MPC handoffs.
    for (bool acceleration_boundary : {false, true}) {
        auto fast = makeSampledCommand();
        fast.num_samples = 2;
        fast.segment_dt_s[0] = .001;
        fast.position[1][0] = .1;
        fast.velocity[1][0] = fast.acceleration[1][0] = 0.;
        yam::KinematicState moving;
        if (acceleration_boundary) {
            moving.acceleration[0] = fast.acceleration[0][0] = .1;
        } else {
            moving.velocity[0] = fast.velocity[0][0] = .1;
        }
        assert(!builder.build(fast, moving).ok);
        fast.velocity[0][0] = fast.acceleration[0][0] = 0.;
        const auto stopped = builder.build(fast, start);
        assert(stopped.ok && stopped.trajectory.durationS() > .001);
    }

    // Simple joint-target mode: seven clamped controls on a straight joint
    // path. From rest the native quintics preserve that path, with C2 ends.
    auto joint_target = makeCommand();
    joint_target.num_control_points = 7;
    const yam::JointVector goal{0.10, 0.15, 0.12, 0.05, -0.05, 0.08, 0.0};
    for (std::size_t point = 0; point < 7; ++point) {
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            joint_target.control_points[point][joint] = point < 3 ? 0.0 : goal[joint];
        }
    }
    const auto target_move = builder.build(joint_target, start);
    assert(target_move.ok);
    assert(std::abs(target_move.trajectory.durationS() - 2.0) < 1e-10);
    double previous_progress = 0.0;
    for (std::uint64_t tick = 0; tick <= 500; ++tick) {
        const auto sample = target_move.trajectory.evaluateAt(
            joint_target.start_monotonic_ns + tick * 4'000'000ULL);
        const double progress = sample.position[0] / goal[0];
        assert(progress >= previous_progress - 1e-10);
        assert(progress >= -1e-10 && progress <= 1.0 + 1e-10);
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            assert(std::abs(sample.position[joint] - progress * goal[joint]) < 1e-10);
            if (tick == 0 || tick == 500) {
                assert(std::abs(sample.velocity[joint]) < 1e-10);
                assert(std::abs(sample.acceleration[joint]) < 1e-10);
            }
        }
        previous_progress = progress;
    }

    const auto nominal = builder.build(makeCommand(), start);
    if (!nominal.ok) {
        std::cerr << nominal.message << '\n';
    }
    assert(nominal.ok);
    assert(nominal.trajectory.segment_count == 2);

    const yam::KinematicState initial = nominal.trajectory.evaluateAt(
        nominal.trajectory.start_monotonic_ns);
    assert(std::abs(initial.position[0]) < 1e-12);
    assert(std::abs(initial.velocity[0]) < 1e-12);

    const yam::KinematicState terminal = nominal.trajectory.evaluateAt(
        nominal.trajectory.start_monotonic_ns +
        static_cast<std::uint64_t>(nominal.trajectory.durationS() * 1.0e9));
    assert(std::abs(terminal.position[0] - 0.2) < 1e-9);
    assert(std::abs(terminal.velocity[0]) < 1e-9);
    assert(std::abs(terminal.acceleration[0]) < 1e-9);

    const auto half_speed = builder.build(makeCommand(0.5), start);
    assert(half_speed.ok);
    assert(half_speed.trajectory.durationS() >= 1.9 * nominal.trajectory.durationS());

    auto unsafe = makeCommand();
    unsafe.control_points[2][0] = config.limits[0].soft_max + .01;
    const auto rejected = builder.build(unsafe, start);
    assert(!rejected.ok);

    // Sampled q/qd/qdd reconstruct the source quintic exactly, including
    // nonuniform sample spacing. Speed scaling changes time, not geometry.
    const auto sampled = builder.build(makeSampledCommand(), start);
    assert(sampled.ok);
    assert(sampled.trajectory.segment_count == 3);
    for (std::uint64_t tick = 0; tick <= 100; ++tick) {
        const double t = static_cast<double>(tick) / 100.0;
        const double expected = 0.1 *
            (10.0 * std::pow(t, 3) - 15.0 * std::pow(t, 4) +
             6.0 * std::pow(t, 5));
        const auto state_at_t = sampled.trajectory.evaluateAt(
            sampled.trajectory.start_monotonic_ns + tick * 10'000'000ULL);
        assert(std::abs(state_at_t.position[0] - expected) < 1e-9);
    }
    const auto sampled_half_speed = builder.build(makeSampledCommand(0.5), start);
    assert(sampled_half_speed.ok);
    assert(std::abs(sampled_half_speed.trajectory.durationS() - 2.0) < 1e-10);
    const auto half_midpoint = sampled_half_speed.trajectory.evaluateAt(
        sampled_half_speed.trajectory.start_monotonic_ns + 1'000'000'000ULL);
    assert(std::abs(half_midpoint.position[0] - 0.05) < 1e-9);
    auto accelerated_start = makeSampledCommand();
    accelerated_start.acceleration[0][0] = 0.001;
    const auto accelerated = builder.build(accelerated_start, start);
    assert(accelerated.ok);
    assert(std::abs(accelerated.trajectory.evaluateAt(
        accelerated.trajectory.start_monotonic_ns).acceleration[0]) < 1e-12);
    // Numerical mismatch is tolerated for admission, never introduced as an
    // acceleration discontinuity. Larger incoming mismatches are rejected.
    accelerated_start.acceleration[0][0] = 0.201;
    assert(!builder.build(accelerated_start, start).ok);
    {
    auto replacement = makeSampledCommand();
    replacement.num_samples = 2;
    replacement.start_monotonic_ns = sampled.trajectory.start_monotonic_ns + 500'000'000ULL;
    replacement.segment_dt_s[0] = 0.5;
    const auto outgoing = sampled.trajectory.evaluateAt(replacement.start_monotonic_ns);
    for(std::size_t j=0;j<yam::kDof;++j) {
        replacement.position[0][j] = outgoing.position[j];
        replacement.velocity[0][j] = outgoing.velocity[j];
        replacement.acceleration[0][j] = outgoing.acceleration[j];
        replacement.position[1][j] = makeSampledCommand().position[3][j];
        replacement.velocity[1][j] = 0.0;
        replacement.acceleration[1][j] = 0.0;
    }
    const auto replaced = builder.build(replacement, outgoing);
    assert(replaced.ok);
    for(int tick=0;tick<=50;++tick) {
        const auto ns = replacement.start_monotonic_ns + tick*10'000'000ULL;
        const auto a = sampled.trajectory.evaluateAt(ns);
        const auto b = replaced.trajectory.evaluateAt(ns);
        assert(std::abs(a.position[0]-b.position[0])<1e-9);
        assert(std::abs(a.velocity[0]-b.velocity[0])<1e-9);
        assert(std::abs(a.acceleration[0]-b.acceleration[0])<1e-9);
    }
    }
    auto moving_endpoint = makeSampledCommand();
    moving_endpoint.velocity[moving_endpoint.num_samples - 1][0] = 0.1;
    assert(!builder.build(moving_endpoint, start).ok);

    // Full permitted travel is valid when spread across safe knot intervals.
    // Exercise every joint, including wrist joint 6 and the prismatic gripper.
    auto full_range = makeSampledCommand();
    full_range.num_samples = 9;
    full_range.valid_until_monotonic_ns = 120'000'000'000ULL;
    yam::KinematicState range_start;
    for (std::size_t sample = 0; sample < full_range.num_samples; ++sample) {
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            const auto& limit = config.limits[joint];
            const double fraction = .01 + .98 * static_cast<double>(sample) / 8.;
            full_range.position[sample][joint] = limit.soft_min +
                fraction * (limit.soft_max - limit.soft_min);
            full_range.velocity[sample][joint] = 0;
            full_range.acceleration[sample][joint] = 0;
            if (sample == 0) range_start.position[joint] = full_range.position[0][joint];
        }
        if (sample > 0) full_range.segment_dt_s[sample-1] = 3.;
    }
    const auto full_move = builder.build(full_range, range_start);
    if (!full_move.ok) std::cerr << full_move.message << '\n';
    assert(full_move.ok);
    assert(full_range.position[8][5] - full_range.position[0][5] > 3.);
    auto rebased_full_move = full_move.trajectory;
    auto refreshed_start = range_start;
    refreshed_start.position[5] += .001;
    assert(builder.rebaseStartRealtime(rebased_full_move,
        full_range.start_monotonic_ns + 4'000'000ULL, refreshed_start));
    assert(std::abs(rebased_full_move.segments[7].evaluate(3.).position[5] -
                    full_range.position[8][5]) < 1e-9);

    auto local_jump = full_range;
    local_jump.position[1][5] = range_start.position[5] + 1.6;
    const auto jump_rejected = builder.build(local_jump, range_start);
    assert(!jump_rejected.ok && jump_rejected.message.find("knot-to-knot") != std::string::npos);
    auto too_fast = full_range;
    too_fast.segment_dt_s[0] = .001;
    const auto fast_rejected = builder.build(too_fast, range_start);
    assert(!fast_rejected.ok && fast_rejected.message.find("validity") != std::string::npos);
    auto outside_limits = full_range;
    outside_limits.position[8][5] = config.limits[5].soft_max + .01;
    assert(!builder.build(outside_limits, range_start).ok);
    auto stale_start = range_start;
    stale_start.position[5] += .4;
    const auto stale_rejected = builder.build(full_range, stale_start);
    assert(!stale_rejected.ok && stale_rejected.message.find("start-position") != std::string::npos);

    // The continuous segment bound also rejects excursions between close knots.
    auto overshoot_config = config;
    overshoot_config.limits[0].max_segment_displacement = .2;
    overshoot_config.limits[0].max_velocity = 100;
    overshoot_config.limits[0].max_acceleration = 100;
    overshoot_config.limits[0].max_jerk = 1000;
    auto overshoot = makeSampledCommand();
    overshoot.num_samples = 2;
    overshoot.position[1][0] = .1;
    overshoot.velocity[0][0] = 1.;
    overshoot.velocity[1][0] = overshoot.acceleration[1][0] = 0.;
    overshoot.segment_dt_s[0] = 2.;
    yam::KinematicState overshoot_start;
    overshoot_start.velocity[0] = 1.;
    const auto overshoot_rejected = yam::TrajectoryBuilder(overshoot_config).build(overshoot, overshoot_start);
    assert(!overshoot_rejected.ok && overshoot_rejected.message.find("segment displacement") != std::string::npos);

    // Cubic B-splines use the same per-interval rule, including RT rebasing.
    auto long_spline = makeCommand();
    long_spline.num_control_points = 17;
    long_spline.knot_dt_s = 2.;
    long_spline.valid_until_monotonic_ns = 120'000'000'000ULL;
    yam::KinematicState spline_start;
    spline_start.position[0] = -3.;
    for (std::size_t point = 0; point < long_spline.num_control_points; ++point)
        long_spline.control_points[point][0] = point < 3 ? -3. :
            (point >= 14 ? 3. : -3. + .5 * static_cast<double>(point - 2));
    const auto long_spline_move = builder.build(long_spline, spline_start);
    if (!long_spline_move.ok) std::cerr << long_spline_move.message << '\n';
    assert(long_spline_move.ok);
    auto rebased_spline = long_spline_move.trajectory;
    assert(builder.rebaseStartRealtime(rebased_spline, long_spline.start_monotonic_ns,
                                      spline_start));

    const auto stop = builder.makeStop(4, 1'000'000'000ULL, start);
    assert(stop.ok);
    const yam::KinematicState stopped = stop.trajectory.evaluateAt(
        stop.trajectory.start_monotonic_ns + 1'000'000'000ULL);
    assert(std::abs(stopped.velocity[0]) < 1e-12);

    // An execution overspeed can brake without relaxing incoming trajectories.
    for (const double speed : {3.2, -3.2, 4.9}) {
        yam::KinematicState moving{};
        moving.position[0] = speed > 0 ? -1.0 : 1.0;
        moving.position[6] = -.02;
        moving.velocity[0] = speed;
        const auto brake = builder.makeStop(9, 1'000'000'000ULL, moving);
        assert(brake.ok);
        double previous_speed = std::abs(speed);
        for (int i = 0; i <= 1000; ++i) {
            const auto sample = brake.trajectory.evaluateAt(1'000'000'000ULL +
                static_cast<std::uint64_t>(brake.trajectory.durationS() * 1e9 * i / 1000));
            assert(std::abs(sample.velocity[0]) <= previous_speed + 1e-9);
            assert(std::abs(sample.acceleration[0]) <= config.limits[0].max_acceleration + 1e-9);
            assert(sample.position[0] >= config.limits[0].soft_min);
            assert(sample.position[0] <= config.limits[0].soft_max);
            previous_speed = std::abs(sample.velocity[0]);
        }
        assert(previous_speed < 1e-8);
        moving.position[0] = speed > 0 ? config.limits[0].soft_max : config.limits[0].soft_min;
        assert(!builder.makeStop(10, 1'000'000'000ULL, moving).ok);
    }

    // A mid-flight handoff preserves all three derivatives, not just q.
    const auto handoff = nominal.trajectory.evaluateAt(
        nominal.trajectory.start_monotonic_ns + 300'000'000ULL);
    auto replacement_command = makeCommand();
    const auto replacement = builder.build(replacement_command, handoff);
    assert(replacement.ok);
    const auto replacement_start = replacement.trajectory.evaluateAt(
        replacement.trajectory.start_monotonic_ns);
    for (std::size_t j = 0; j < yam::kDof; ++j) {
        assert(std::abs(replacement_start.position[j] - handoff.position[j]) < 1e-10);
        assert(std::abs(replacement_start.velocity[j] - handoff.velocity[j]) < 1e-10);
        assert(std::abs(replacement_start.acceleration[j] - handoff.acceleration[j]) < 1e-10);
    }
    auto bridge = replacement.trajectory;
    auto moved = handoff;
    moved.position[0] += .01;
    moved.velocity[0] = .05;
    moved.acceleration[0] = 0;
    const auto bridge_start_ns = bridge.start_monotonic_ns + 4'000'000ULL;
    assert(builder.rebaseStartRealtime(bridge, bridge_start_ns, moved));
    assert(std::abs(bridge.evaluateAt(bridge_start_ns).position[0] - moved.position[0]) < 1e-12);
    assert(std::abs(bridge.evaluateAt(bridge_start_ns).velocity[0] - .05) < 1e-12);
    const auto endpoint_before = replacement.trajectory.segments[0].evaluate(
        replacement.trajectory.segments[0].duration_s);
    const auto endpoint_after = bridge.segments[0].evaluate(bridge.segments[0].duration_s);
    assert(std::abs(endpoint_after.position[0] - endpoint_before.position[0]) < 1e-10);
    assert(std::abs(endpoint_after.velocity[0] - endpoint_before.velocity[0]) < 1e-10);
    assert(std::abs(endpoint_after.acceleration[0] - endpoint_before.acceleration[0]) < 1e-10);
    moved.position[0] = config.limits[0].hard_max;
    assert(!builder.rebaseStartRealtime(bridge, bridge_start_ns, moved));

    // Zero speed means a validated stop, without discarding start velocity.
    yam::KinematicState moving;
    moving.velocity[0] = .1;
    const auto zero_speed = builder.build(makeCommand(0), moving);
    assert(zero_speed.ok);
    assert(std::abs(zero_speed.trajectory.evaluateAt(
        zero_speed.trajectory.start_monotonic_ns).velocity[0] - .1) < 1e-12);
    return 0;
}
