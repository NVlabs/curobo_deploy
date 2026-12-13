// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/trajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace yam {
namespace {

constexpr double kNanosecondsPerSecond = 1.0e9;

bool finite(double value) { return std::isfinite(value); }

double binomial(int n, int k) {
    if (k < 0 || k > n) {
        return 0.0;
    }
    if (k == 0 || k == n) {
        return 1.0;
    }
    double result = 1.0;
    const int stop = std::min(k, n - k);
    for (int i = 1; i <= stop; ++i) {
        result *= static_cast<double>(n - stop + i) / static_cast<double>(i);
    }
    return result;
}

template <std::size_t N>
std::array<double, N> powerToBernstein(const std::array<double, N>& power) {
    constexpr int degree = static_cast<int>(N) - 1;
    std::array<double, N> bernstein{};
    for (int i = 0; i <= degree; ++i) {
        for (int k = 0; k <= i; ++k) {
            bernstein[static_cast<std::size_t>(i)] +=
                power[static_cast<std::size_t>(k)] * binomial(i, k) /
                binomial(degree, k);
        }
    }
    return bernstein;
}

template <std::size_t N>
std::pair<double, double> bounds(const std::array<double, N>& values) {
    const auto [minimum, maximum] = std::minmax_element(values.begin(), values.end());
    return {*minimum, *maximum};
}

QuinticSegment makeHermiteSegment(
    double start_offset_s,
    double duration_s,
    const KinematicState& start,
    const KinematicState& end) {
    QuinticSegment segment;
    segment.start_offset_s = start_offset_s;
    segment.duration_s = duration_s;
    const double t2 = duration_s * duration_s;
    const double t3 = t2 * duration_s;
    const double t4 = t3 * duration_s;
    const double t5 = t4 * duration_s;

    for (std::size_t joint = 0; joint < kDof; ++joint) {
        const double p0 = start.position[joint];
        const double v0 = start.velocity[joint];
        const double a0 = start.acceleration[joint];
        const double p1 = end.position[joint];
        const double v1 = end.velocity[joint];
        const double a1 = end.acceleration[joint];

        segment.coefficient[0][joint] = p0;
        segment.coefficient[1][joint] = v0;
        segment.coefficient[2][joint] = 0.5 * a0;
        segment.coefficient[3][joint] =
            (20.0 * (p1 - p0) - (8.0 * v1 + 12.0 * v0) * duration_s -
             (3.0 * a0 - a1) * t2) /
            (2.0 * t3);
        segment.coefficient[4][joint] =
            (30.0 * (p0 - p1) + (14.0 * v1 + 16.0 * v0) * duration_s +
             (3.0 * a0 - 2.0 * a1) * t2) /
            (2.0 * t4);
        segment.coefficient[5][joint] =
            (12.0 * (p1 - p0) - (6.0 * v1 + 6.0 * v0) * duration_s -
             (a0 - a1) * t2) /
            (2.0 * t5);
    }
    return segment;
}

class BSpline {
public:
    BSpline(std::vector<JointVector> control_points, double knot_dt_s, int degree)
        : control_points_(std::move(control_points)), degree_(degree) {
        knots_.resize(control_points_.size() + static_cast<std::size_t>(degree_) + 1);
        duration_s_ =
            static_cast<double>(control_points_.size() - static_cast<std::size_t>(degree_)) *
            knot_dt_s;
        for (std::size_t i = 0; i < knots_.size(); ++i) {
            if (i <= static_cast<std::size_t>(degree_)) {
                knots_[i] = 0.0;
            } else if (i >= control_points_.size()) {
                knots_[i] = duration_s_;
            } else {
                knots_[i] =
                    static_cast<double>(i - static_cast<std::size_t>(degree_)) * knot_dt_s;
            }
        }
    }

    [[nodiscard]] double durationS() const { return duration_s_; }

    [[nodiscard]] JointVector evaluate(double time_s, int derivative_order = 0) const {
        std::vector<JointVector> points = control_points_;
        std::vector<double> knots = knots_;
        int degree = degree_;

        for (int order = 0; order < derivative_order; ++order) {
            if (degree == 0 || points.size() < 2) {
                return {};
            }
            std::vector<JointVector> derivative(points.size() - 1);
            for (std::size_t i = 0; i + 1 < points.size(); ++i) {
                const double denominator =
                    knots[i + static_cast<std::size_t>(degree) + 1] - knots[i + 1];
                const double scale = denominator > 0.0
                    ? static_cast<double>(degree) / denominator
                    : 0.0;
                for (std::size_t joint = 0; joint < kDof; ++joint) {
                    derivative[i][joint] = scale * (points[i + 1][joint] - points[i][joint]);
                }
            }
            points = std::move(derivative);
            knots = std::vector<double>(knots.begin() + 1, knots.end() - 1);
            --degree;
        }
        return deBoor(points, knots, degree, std::clamp(time_s, 0.0, duration_s_));
    }

private:
    static JointVector deBoor(
        std::span<const JointVector> points,
        std::span<const double> knots,
        int degree,
        double time_s) {
        if (time_s >= knots[points.size()]) {
            return points.back();
        }

        std::size_t span = static_cast<std::size_t>(degree);
        while (span + 1 < points.size() && time_s >= knots[span + 1]) {
            ++span;
        }

        std::array<JointVector, 4> work{};
        for (int j = 0; j <= degree; ++j) {
            work[static_cast<std::size_t>(j)] =
                points[span - static_cast<std::size_t>(degree) + static_cast<std::size_t>(j)];
        }

        for (int recursion = 1; recursion <= degree; ++recursion) {
            for (int j = degree; j >= recursion; --j) {
                const std::size_t knot_index =
                    span - static_cast<std::size_t>(degree) + static_cast<std::size_t>(j);
                const double denominator =
                    knots[knot_index + static_cast<std::size_t>(degree - recursion + 1)] -
                    knots[knot_index];
                const double alpha = denominator > 0.0
                    ? (time_s - knots[knot_index]) / denominator
                    : 0.0;
                for (std::size_t joint = 0; joint < kDof; ++joint) {
                    work[static_cast<std::size_t>(j)][joint] =
                        (1.0 - alpha) * work[static_cast<std::size_t>(j - 1)][joint] +
                        alpha * work[static_cast<std::size_t>(j)][joint];
                }
            }
        }
        return work[static_cast<std::size_t>(degree)];
    }

    std::vector<JointVector> control_points_;
    std::vector<double> knots_;
    int degree_{3};
    double duration_s_{0.0};
};

bool validateSegment(
    const QuinticSegment& segment,
    const ControllerConfig& config,
    std::string* error,
    double* required_time_scale = nullptr) {
    const auto failValidation = [error](const char* reason, std::size_t joint) {
        if (error != nullptr) {
            *error = std::string(reason) + std::to_string(joint + 1);
        }
        return false;
    };
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        std::array<double, 6> position_power{};
        std::array<double, 5> velocity_power{};
        std::array<double, 4> acceleration_power{};
        std::array<double, 3> jerk_power{};

        double duration_power = 1.0;
        for (std::size_t degree = 0; degree < 6; ++degree) {
            position_power[degree] = segment.coefficient[degree][joint] * duration_power;
            duration_power *= segment.duration_s;
        }
        duration_power = 1.0;
        for (std::size_t degree = 1; degree < 6; ++degree) {
            velocity_power[degree - 1] =
                static_cast<double>(degree) * segment.coefficient[degree][joint] * duration_power;
            duration_power *= segment.duration_s;
        }
        duration_power = 1.0;
        for (std::size_t degree = 2; degree < 6; ++degree) {
            acceleration_power[degree - 2] =
                static_cast<double>(degree * (degree - 1)) *
                segment.coefficient[degree][joint] * duration_power;
            duration_power *= segment.duration_s;
        }
        duration_power = 1.0;
        for (std::size_t degree = 3; degree < 6; ++degree) {
            jerk_power[degree - 3] =
                static_cast<double>(degree * (degree - 1) * (degree - 2)) *
                segment.coefficient[degree][joint] * duration_power;
            duration_power *= segment.duration_s;
        }

        const auto position_bounds = bounds(powerToBernstein(position_power));
        const auto velocity_bounds = bounds(powerToBernstein(velocity_power));
        const auto acceleration_bounds = bounds(powerToBernstein(acceleration_power));
        const auto jerk_bounds = bounds(powerToBernstein(jerk_power));
        const JointLimits& limit = config.limits[joint];

        const auto absolute_bound = [](const std::pair<double, double>& value) {
            return std::max(std::abs(value.first), std::abs(value.second));
        };
        for (const auto& bound : {position_bounds, velocity_bounds, acceleration_bounds, jerk_bounds}) {
            if (!finite(bound.first) || !finite(bound.second)) {
                return failValidation("non-finite quintic bound at joint ", joint);
            }
        }
        if (position_bounds.first < limit.soft_min || position_bounds.second > limit.soft_max) {
            return failValidation("quintic position exceeds soft limit at joint ", joint);
        }
        // Geometry violations cannot be repaired by slowing the same path.
        if (std::max(
                std::abs(position_bounds.first - segment.coefficient[0][joint]),
                std::abs(position_bounds.second - segment.coefficient[0][joint])) >
            limit.max_segment_displacement) {
            return failValidation("quintic segment displacement exceeds admissible bound at joint ", joint);
        }
        if (required_time_scale != nullptr) {
            if (!finite(limit.max_velocity) || limit.max_velocity <= 0.0 ||
                !finite(limit.max_acceleration) || limit.max_acceleration <= 0.0 ||
                !finite(limit.max_jerk) || limit.max_jerk <= 0.0) {
                return failValidation("invalid derivative limit at joint ", joint);
            }
            *required_time_scale = std::max({*required_time_scale,
                absolute_bound(velocity_bounds) / limit.max_velocity,
                std::sqrt(absolute_bound(acceleration_bounds) / limit.max_acceleration),
                std::cbrt(absolute_bound(jerk_bounds) / limit.max_jerk)});
        } else if (absolute_bound(velocity_bounds) > limit.max_velocity) {
            return failValidation("quintic velocity exceeds limit at joint ", joint);
        } else if (absolute_bound(acceleration_bounds) > limit.max_acceleration) {
            return failValidation("quintic acceleration exceeds limit at joint ", joint);
        } else if (absolute_bound(jerk_bounds) > limit.max_jerk) {
            return failValidation("quintic jerk exceeds limit at joint ", joint);
        }
    }
    return true;
}

TrajectoryBuildResult fail(std::string message) {
    return TrajectoryBuildResult{
        .ok = false,
        .fault = FaultCode::kInvalidCommand,
        .message = std::move(message),
        .trajectory = {},
    };
}

}  // namespace

KinematicState QuinticSegment::evaluate(double local_time_s) const noexcept {
    const double time_s = std::clamp(local_time_s, 0.0, duration_s);
    KinematicState result;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        const double c0 = coefficient[0][joint];
        const double c1 = coefficient[1][joint];
        const double c2 = coefficient[2][joint];
        const double c3 = coefficient[3][joint];
        const double c4 = coefficient[4][joint];
        const double c5 = coefficient[5][joint];
        result.position[joint] =
            c0 + time_s * (c1 + time_s * (c2 + time_s * (c3 + time_s * (c4 + time_s * c5))));
        result.velocity[joint] =
            c1 + time_s * (2.0 * c2 + time_s * (3.0 * c3 + time_s * (4.0 * c4 + time_s * 5.0 * c5)));
        result.acceleration[joint] =
            2.0 * c2 + time_s * (6.0 * c3 + time_s * (12.0 * c4 + time_s * 20.0 * c5));
    }
    return result;
}

double QuinticTrajectory::durationS() const noexcept {
    if (segment_count == 0) {
        return 0.0;
    }
    const QuinticSegment& last = segments[segment_count - 1];
    return last.start_offset_s + last.duration_s;
}

KinematicState QuinticTrajectory::evaluateAt(std::uint64_t monotonic_ns) const noexcept {
    if (segment_count == 0) {
        return {};
    }
    const double elapsed_s = monotonic_ns <= start_monotonic_ns
        ? 0.0
        : static_cast<double>(monotonic_ns - start_monotonic_ns) / kNanosecondsPerSecond;
    for (std::size_t i = 0; i < segment_count; ++i) {
        const QuinticSegment& segment = segments[i];
        if (elapsed_s <= segment.start_offset_s + segment.duration_s || i + 1 == segment_count) {
            return segment.evaluate(elapsed_s - segment.start_offset_s);
        }
    }
    return segments[segment_count - 1].evaluate(segments[segment_count - 1].duration_s);
}

TrajectoryBuildResult TrajectoryBuilder::build(
    const CubicBSplineCommandV2& command,
    const KinematicState& predicted_start) const {
    if (command.abi_version != kAbiVersion || command.num_joints != kDof) {
        return fail("ABI version or joint count mismatch");
    }
    if (command.control_mode != ControlMode::kTrackCubic) {
        return fail("trajectory builder requires kTrackCubic mode");
    }
    if (command.num_control_points < 4 || command.num_control_points > kMaxControlPoints) {
        return fail("cubic spline requires 4..20 control points");
    }
    if (!finite(command.knot_dt_s) || command.knot_dt_s <= 0.0) {
        return fail("knot_dt_s must be finite and positive");
    }
    if (!finite(command.speed_scale) || command.speed_scale < 0.0 || command.speed_scale > 1.0) {
        return fail("speed_scale must be in [0, 1]");
    }
    if (!finite(command.payload_mass_kg) || command.payload_mass_kg < config_.payload_min_kg ||
        command.payload_mass_kg > config_.payload_max_kg) {
        return fail("payload mass is outside configured bounds");
    }
    if (command.start_monotonic_ns >= command.valid_until_monotonic_ns) {
        return fail("trajectory validity interval is empty");
    }

    std::vector<JointVector> points(command.num_control_points);
    for (std::size_t point = 0; point < command.num_control_points; ++point) {
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            const double value = command.control_points[point][joint];
            if (!finite(value)) {
                return fail("control point contains a non-finite value");
            }
            const JointLimits& limit = config_.limits[joint];
            if (value < limit.soft_min || value > limit.soft_max) {
                return fail("control point exceeds soft limit at joint " + std::to_string(joint + 1));
            }
            // Control points are not time samples. Validate displacement on the
            // reconstructed knot intervals below, not relative to the whole path start.
            points[point][joint] = value;
        }
    }

    const BSpline spline(std::move(points), command.knot_dt_s, 3);
    const JointVector source_start_position = spline.evaluate(0.0, 0);
    const JointVector source_start_velocity = spline.evaluate(0.0, 1);
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        if (std::abs(source_start_position[joint] - predicted_start.position[joint]) >
            config_.limits[joint].max_start_position_error) {
            return fail("start-position mismatch exceeds admissible bound at joint " +
                std::to_string(joint + 1));
        }
        if (std::abs(source_start_velocity[joint] - predicted_start.velocity[joint]) >
            config_.limits[joint].max_start_velocity_error) {
            return fail("start-velocity mismatch exceeds admissible bound at joint " +
                std::to_string(joint + 1));
        }
    }

    QuinticTrajectory trajectory;
    trajectory.source_sequence = command.sequence;
    trajectory.start_monotonic_ns = command.start_monotonic_ns;
    trajectory.valid_until_monotonic_ns = command.valid_until_monotonic_ns;

    if (command.speed_scale == 0.0) {
        if (!makeStopRealtime(command.sequence, command.start_monotonic_ns,
                              predicted_start, trajectory) ||
            trajectory.valid_until_monotonic_ns > command.valid_until_monotonic_ns) {
            return fail("zero-speed command cannot stop within limits and validity");
        }
        trajectory.valid_until_monotonic_ns = command.valid_until_monotonic_ns;
        return {.ok = true, .fault = FaultCode::kNone, .message = {}, .trajectory = trajectory};
    }

    // First find the fastest admissible controller-generated quintic. Apply
    // speed_scale to that result so 0.5 means half of the safe nominal speed,
    // even when the cubic-to-quintic handoff itself requires retiming.
    double dilation = 1.0;
    constexpr int samples_per_span = 8;
    const std::size_t span_count = command.num_control_points - 3;
    for (std::size_t span = 0; span < span_count; ++span) {
        for (int sample = 0; sample <= samples_per_span; ++sample) {
            const double alpha = static_cast<double>(sample) / samples_per_span;
            const double source_time =
                (static_cast<double>(span) + alpha) * command.knot_dt_s;
            const JointVector velocity = spline.evaluate(source_time, 1);
            const JointVector acceleration = spline.evaluate(source_time, 2);
            const JointVector jerk = spline.evaluate(source_time, 3);
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                const JointLimits& limit = config_.limits[joint];
                dilation = std::max(dilation, std::abs(velocity[joint]) / limit.max_velocity);
                dilation = std::max(
                    dilation, std::sqrt(std::abs(acceleration[joint]) / limit.max_acceleration));
                dilation = std::max(
                    dilation, std::cbrt(std::abs(jerk[joint]) / limit.max_jerk));
            }
        }
    }

    const double validity_s =
        static_cast<double>(command.valid_until_monotonic_ns - command.start_monotonic_ns) /
        kNanosecondsPerSecond;
    std::string last_validation_error;
    bool speed_scale_applied = command.speed_scale == 1.0;
    constexpr int max_retiming_attempts = 32;
    constexpr double retiming_growth = 1.25;
    for (int attempt = 0; attempt < max_retiming_attempts; ++attempt) {
        const double segment_duration_s = command.knot_dt_s * dilation;
        const double total_duration_s = spline.durationS() * dilation;
        if (total_duration_s > validity_s) {
            const std::string reason = last_validation_error.empty()
                ? "retimed trajectory does not fit validity interval"
                : last_validation_error + " after retiming to validity limit";
            return fail(reason);
        }

        trajectory.segment_count = span_count;
        KinematicState segment_start = predicted_start;
        bool valid_trajectory = true;
        for (std::size_t span = 0; span < span_count; ++span) {
            const double source_end_s = static_cast<double>(span + 1) * command.knot_dt_s;
            KinematicState segment_end;
            segment_end.position = spline.evaluate(source_end_s, 0);
            segment_end.velocity = spline.evaluate(source_end_s, 1);
            segment_end.acceleration = spline.evaluate(source_end_s, 2);
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                segment_end.velocity[joint] /= dilation;
                segment_end.acceleration[joint] /= dilation * dilation;
            }
            // Completion transitions into a static hold. Make that handoff
            // C2 as well, rather than truncating nonzero endpoint derivatives.
            if (span + 1 == span_count) {
                segment_end.velocity.fill(0.0);
                segment_end.acceleration.fill(0.0);
            }

            trajectory.segments[span] = makeHermiteSegment(
                static_cast<double>(span) * segment_duration_s,
                segment_duration_s,
                segment_start,
                segment_end);
            if (!validateSegment(
                    trajectory.segments[span],
                    config_,
                    &last_validation_error)) {
                valid_trajectory = false;
                break;
            }
            segment_start = segment_end;
        }
        if (valid_trajectory) {
            if (!speed_scale_applied) {
                dilation /= command.speed_scale;
                speed_scale_applied = true;
                continue;
            }
            return {
                .ok = true,
                .fault = FaultCode::kNone,
                .message = {},
                .trajectory = trajectory,
            };
        }
        dilation *= retiming_growth;
    }
    return fail("unable to construct admissible quintic: " + last_validation_error);
}

TrajectoryBuildResult TrajectoryBuilder::build(
    const SampledTrajectoryCommandV2& command,
    const KinematicState& predicted_start) const {
    if (command.abi_version != kAbiVersion || command.num_joints != kDof) {
        return fail("ABI version or joint count mismatch");
    }
    if (command.control_mode != ControlMode::kTrackCubic) {
        return fail("sampled trajectory requires tracking mode");
    }
    if (command.num_samples < 2 || command.num_samples > kMaxTrajectorySamples) {
        return fail("sampled trajectory requires 2..81 samples");
    }
    if (!finite(command.speed_scale) || command.speed_scale <= 0.0 ||
        command.speed_scale > 1.0) {
        return fail("speed_scale must be in (0, 1]");
    }
    if (!finite(command.payload_mass_kg) || command.payload_mass_kg < config_.payload_min_kg ||
        command.payload_mass_kg > config_.payload_max_kg) {
        return fail("payload mass is outside configured bounds");
    }
    if (command.start_monotonic_ns >= command.valid_until_monotonic_ns) {
        return fail("trajectory validity interval is empty");
    }

    double duration_s = 0.0;
    for (std::size_t segment = 0; segment + 1 < command.num_samples; ++segment) {
        const double source_dt = command.segment_dt_s[segment];
        if (!finite(source_dt) || source_dt <= 0.0) {
            return fail("sampled trajectory segment dt must be finite and positive");
        }
        duration_s += source_dt / command.speed_scale;
    }
    const double validity_s =
        static_cast<double>(command.valid_until_monotonic_ns - command.start_monotonic_ns) /
        kNanosecondsPerSecond;
    if (!finite(duration_s) || duration_s > validity_s) {
        return fail("sampled trajectory does not fit validity interval");
    }

    const double velocity_scale = command.speed_scale;
    const double acceleration_scale = velocity_scale * velocity_scale;
    for (std::size_t sample = 0; sample < command.num_samples; ++sample) {
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            const double position = command.position[sample][joint];
            const double velocity = command.velocity[sample][joint] * velocity_scale;
            const double acceleration =
                command.acceleration[sample][joint] * acceleration_scale;
            if (!finite(position) || !finite(velocity) || !finite(acceleration)) {
                return fail("sampled trajectory contains a non-finite state");
            }
            const JointLimits& limit = config_.limits[joint];
            if (position < limit.soft_min || position > limit.soft_max) {
                return fail("sampled trajectory exceeds soft limit at joint " +
                    std::to_string(joint + 1));
            }
            if (sample > 0 && std::abs(position - command.position[sample - 1][joint]) >
                limit.max_segment_displacement) {
                return fail("sampled knot-to-knot displacement exceeds admissible bound at joint " +
                    std::to_string(joint + 1));
            }
        }
    }
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        if (std::abs(command.position[0][joint] - predicted_start.position[joint]) >
            config_.limits[joint].max_start_position_error) {
            return fail("sampled start-position mismatch at joint " +
                std::to_string(joint + 1));
        }
        if (std::abs(command.velocity[0][joint] * velocity_scale -
                     predicted_start.velocity[joint]) >
            config_.limits[joint].max_start_velocity_error) {
            return fail("sampled start-velocity mismatch at joint " +
                std::to_string(joint + 1));
        }
        if (std::abs(command.acceleration[0][joint] * acceleration_scale -
                     predicted_start.acceleration[joint]) > 0.2) {
            return fail("sampled start-acceleration mismatch at joint " +
                std::to_string(joint + 1));
        }
    }

    constexpr double terminal_velocity_tolerance = 1.0e-3;
    constexpr double terminal_acceleration_tolerance = 1.0e-2;
    const std::size_t final_sample = command.num_samples - 1;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        if (std::abs(command.velocity[final_sample][joint] * velocity_scale) >
                terminal_velocity_tolerance ||
            std::abs(command.acceleration[final_sample][joint] * acceleration_scale) >
                terminal_acceleration_tolerance) {
            return fail("sampled trajectory must terminate at rest");
        }
    }

    QuinticTrajectory trajectory;
    trajectory.source_sequence = command.sequence;
    trajectory.start_monotonic_ns = command.start_monotonic_ns;
    trajectory.valid_until_monotonic_ns = command.valid_until_monotonic_ns;
    trajectory.segment_count = command.num_samples - 1;
    KinematicState segment_start = predicted_start;
    // Anchor q/v/a to the outgoing commanded spline, including online MPC
    // replacements. Acceleration comes from that spline, never noisy feedback.
    double offset_s = 0.0;
    double required_time_scale = 1.0;
    bool can_retime = std::all_of(
        predicted_start.velocity.begin(), predicted_start.velocity.end(),
        [](double value) { return value == 0.0; }) && std::all_of(
        predicted_start.acceleration.begin(), predicted_start.acceleration.end(),
        [](double value) { return value == 0.0; });
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        can_retime = can_retime &&
            std::abs(command.position[0][joint] - predicted_start.position[joint]) <= 1.e-6;
    }
    for (std::size_t segment = 0; segment < trajectory.segment_count; ++segment) {
        KinematicState segment_end;
        const std::size_t sample = segment + 1;
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            segment_end.position[joint] = command.position[sample][joint];
            segment_end.velocity[joint] = command.velocity[sample][joint] * velocity_scale;
            segment_end.acceleration[joint] =
                command.acceleration[sample][joint] * acceleration_scale;
        }
        if (sample == final_sample) {
            segment_end.velocity.fill(0.0);
            segment_end.acceleration.fill(0.0);
        }
        const double segment_duration =
            command.segment_dt_s[segment] / command.speed_scale;
        trajectory.segments[segment] = makeHermiteSegment(
            offset_s, segment_duration, segment_start, segment_end);
        std::string validation_error;
        if (!validateSegment(
                trajectory.segments[segment], config_,
                &validation_error, can_retime ? &required_time_scale : nullptr)) {
            return fail("sampled trajectory " + validation_error);
        }
        offset_s += segment_duration;
        segment_start = segment_end;
    }
    if (required_time_scale > 1.0) {
        // Uniform time stretching preserves the entire admitted joint-space
        // path. Only rest-to-rest commands can change timing without breaking
        // the outgoing commanded q/v/a boundary. Never stretch MPC handoffs.
        const double scale = required_time_scale * 1.001;
        if (!finite(scale) || !finite(duration_s * scale) || duration_s * scale > validity_s) {
            return fail("retimed sampled trajectory does not fit validity interval");
        }
        for (std::size_t index = 0; index < trajectory.segment_count; ++index) {
            auto& segment = trajectory.segments[index];
            segment.start_offset_s *= scale;
            segment.duration_s *= scale;
            double power = 1.0;
            for (std::size_t degree = 1; degree < segment.coefficient.size(); ++degree) {
                power *= scale;
                for (double& coefficient : segment.coefficient[degree]) coefficient /= power;
            }
            std::string error;
            if (!validateSegment(segment, config_, &error)) {
                return fail("retimed sampled trajectory " + error);
            }
        }
    }
    return {
        .ok = true,
        .fault = FaultCode::kNone,
        .message = {},
        .trajectory = trajectory,
    };
}

bool TrajectoryBuilder::rebaseStartRealtime(
    QuinticTrajectory& trajectory, std::uint64_t start_ns,
    const KinematicState& start) const noexcept {
    if (trajectory.empty() || start_ns > trajectory.valid_until_monotonic_ns ||
        trajectory.durationS() > static_cast<double>(
            trajectory.valid_until_monotonic_ns - start_ns) * 1e-9) {
        return false;
    }
    const auto& original = trajectory.segments[0];
    const auto bridge = makeHermiteSegment(0.0, original.duration_s, start,
                                          original.evaluate(original.duration_s));
    if (!validateSegment(bridge, config_, nullptr)) return false;
    for (std::size_t segment = 1; segment < trajectory.segment_count; ++segment) {
        if (!validateSegment(trajectory.segments[segment], config_, nullptr)) {
            return false;
        }
    }
    trajectory.segments[0] = bridge;
    trajectory.start_monotonic_ns = start_ns;
    return true;
}

TrajectoryBuildResult TrajectoryBuilder::makeStop(
    std::uint64_t sequence,
    std::uint64_t start_monotonic_ns,
    const KinematicState& start) const {
    QuinticTrajectory trajectory;
    if (!makeStopRealtime(sequence, start_monotonic_ns, start, trajectory)) {
        return fail("unable to construct safe stop within configured limits");
    }
    return {.ok = true, .fault = FaultCode::kNone, .message = {}, .trajectory = trajectory};
}

bool TrajectoryBuilder::makeStopRealtime(
    std::uint64_t sequence,
    std::uint64_t start_monotonic_ns,
    const KinematicState& start,
    QuinticTrajectory& trajectory) const noexcept {
    KinematicState end = start;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        end.position[joint] += 0.5 * start.velocity[joint] * config_.stop_duration_s;
        end.position[joint] = std::clamp(
            end.position[joint], config_.limits[joint].soft_min, config_.limits[joint].soft_max);
        end.velocity[joint] = 0.0;
        end.acceleration[joint] = 0.0;
    }

    trajectory = {};
    trajectory.source_sequence = sequence;
    trajectory.start_monotonic_ns = start_monotonic_ns;
    trajectory.valid_until_monotonic_ns = start_monotonic_ns +
        static_cast<std::uint64_t>(config_.stop_duration_s * kNanosecondsPerSecond);
    trajectory.segment_count = 1;
    trajectory.segments[0] = makeHermiteSegment(0.0, config_.stop_duration_s, start, end);

    if (validateSegment(trajectory.segments[0], config_, nullptr)) return true;

    // Braking may start above the command velocity limit. Permit only that
    // initial speed, with monotonic deceleration; command validation is unchanged.
    // Increase duration to satisfy acceleration and jerk, never clamp the end
    // position (which could create a reversal). An infeasible stop still fails.
    double duration = config_.stop_duration_s;
    ControllerConfig braking = config_;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        const auto& limit = config_.limits[joint];
        const double speed = std::abs(start.velocity[joint]);
        if (!finite(speed) || !finite(start.position[joint]) ||
            start.acceleration[joint] != 0.0 || limit.max_acceleration <= 0.0 ||
            limit.max_jerk <= 0.0 ||
            (joint < kArmDof ? speed >= config_.hardVelocityLimit(joint)
                             : speed > limit.max_velocity)) return false;
        duration = std::max(duration, 1.5 * speed / limit.max_acceleration);
        duration = std::max(duration, std::sqrt(6.0 * speed / limit.max_jerk));
        braking.limits[joint].max_velocity = std::max(limit.max_velocity, speed) + 1e-10;
    }
    duration *= 1.000001;  // Numerical margin for the polynomial bounds.
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        end.position[joint] = start.position[joint] + 0.5 * start.velocity[joint] * duration;
    }
    const auto curve = makeHermiteSegment(0.0, duration, start, end);
    // Subdivision tightens Bernstein bounds and retains per-knot displacement
    // checks without allocating in the realtime thread.
    constexpr std::size_t pieces = 8;
    trajectory.segment_count = pieces;
    trajectory.valid_until_monotonic_ns = start_monotonic_ns +
        static_cast<std::uint64_t>(duration * kNanosecondsPerSecond);
    for (std::size_t i = 0; i < pieces; ++i) {
        const double t0 = duration * static_cast<double>(i) / pieces;
        const double t1 = duration * static_cast<double>(i + 1) / pieces;
        trajectory.segments[i] = makeHermiteSegment(
            t0, t1 - t0, curve.evaluate(t0), curve.evaluate(t1));
        if (!validateSegment(trajectory.segments[i], braking, nullptr)) return false;
    }
    return true;
}

}  // namespace yam
