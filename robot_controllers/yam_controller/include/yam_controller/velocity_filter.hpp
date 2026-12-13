// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "yam_controller/types.hpp"

namespace yam {

// Independent fast safety path: three fresh position samples (8 ms at
// 250 Hz), with two-sample persistence for ordinary overspeed. An extreme
// position-confirmed speed trips immediately. Disagreeing firmware velocity
// is treated as aliased; it cannot suppress position-confirmed overspeed.
class VelocitySafetyMonitor {
public:
    void reset() noexcept { *this = {}; }

    double update(double position, double reported, std::uint64_t timestamp_ns,
                  double limit, double hard_limit = 0.0) noexcept {
        if (!std::isfinite(position) || !std::isfinite(reported)) {
            return reported; // Non-finite feedback remains a hardware fault.
        }
        if (count_ != 0 && timestamp_ns <= timestamps_[count_ - 1]) {
            return checked_velocity_; // Cached feedback is not a new sample.
        }
        if (count_ != 0 && timestamp_ns - timestamps_[count_ - 1] < 1'000'000ULL) {
            return checked_velocity_; // Do not differentiate sub-ms retries.
        }
        if (count_ != 0 && timestamp_ns - timestamps_[count_ - 1] > 20'000'000ULL) {
            count_ = 0;
            violations_ = 0;
        }
        if (count_ == 3) {
            positions_[0] = positions_[1]; positions_[1] = positions_[2];
            timestamps_[0] = timestamps_[1]; timestamps_[1] = timestamps_[2];
            count_ = 2;
        }
        positions_[count_] = position;
        timestamps_[count_++] = timestamp_ns;
        if (count_ < 3) {
            checked_velocity_ = std::clamp(reported, -limit, limit);
            return checked_velocity_;
        }
        double candidate = reported;
        bool position_confirmed = false;
        if (count_ == 3) {
            const double derived = (positions_[2] - positions_[0]) /
                (static_cast<double>(timestamps_[2] - timestamps_[0]) * 1e-9);
            const bool agrees = std::abs(derived - reported) <= 0.5;
            candidate = agrees && std::abs(reported) > std::abs(derived)
                ? reported : derived;
            position_confirmed = std::abs(derived) > limit;
        }
        if (std::abs(candidate) > limit) {
            violations_ = std::min(violations_ + 1U, 2U);
        } else {
            violations_ = 0;
        }
        checked_velocity_ = (violations_ >= 2 ||
            (position_confirmed && std::abs(candidate) >=
                (hard_limit > 0.0 ? hard_limit : 2.0 * limit)))
            ? candidate : std::clamp(candidate, -limit, limit);
        return checked_velocity_;
    }

private:
    std::array<double, 3> positions_{};
    std::array<std::uint64_t, 3> timestamps_{};
    std::size_t count_{0};
    unsigned violations_{0};
    double checked_velocity_{0.0};
};

// Allocation-free moving average matching the validated Python controller.
// The first sample seeds the full window, avoiding an artificial startup dip.
template <std::size_t MaxWindow>
class VelocityFilter {
    static_assert(MaxWindow > 0);

public:
    VelocityFilter(std::size_t window, double deadband) noexcept
        : window_(std::clamp<std::size_t>(window, 1, MaxWindow)),
          deadband_(std::max(0.0, deadband)) {}

    void reset() noexcept {
        initialized_ = false;
        index_ = 0;
        sum_.fill(0.0);
        history_ = {};
    }

    [[nodiscard]] JointVector update(const JointVector& raw) noexcept {
        if (!initialized_) {
            for (std::size_t slot = 0; slot < window_; ++slot) {
                history_[slot] = raw;
            }
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                sum_[joint] = raw[joint] * static_cast<double>(window_);
            }
            initialized_ = true;
        } else {
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                sum_[joint] -= history_[index_][joint];
                history_[index_][joint] = raw[joint];
                sum_[joint] += raw[joint];
            }
            index_ = (index_ + 1) % window_;
        }

        JointVector filtered{};
        const double inverse_window = 1.0 / static_cast<double>(window_);
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            filtered[joint] = sum_[joint] * inverse_window;
            if (std::abs(filtered[joint]) < deadband_) {
                filtered[joint] = 0.0;
            }
        }
        return filtered;
    }

    [[nodiscard]] std::size_t window() const noexcept { return window_; }

private:
    std::array<JointVector, MaxWindow> history_{};
    JointVector sum_{};
    std::size_t window_{1};
    std::size_t index_{0};
    double deadband_{0.0};
    bool initialized_{false};
};

struct VelocitySelection {
    double velocity{0.0};
    double position_derived_velocity{0.0};
    bool position_derived_valid{false};
    bool using_position_derived{false};
};

// Selects a windowed position slope when the firmware's quantized velocity
// field aliases outside its configured range. Least-squares regression over
// real feedback timestamps is substantially less noisy than a one-step finite
// difference. Hysteresis prevents the selected source from chattering.
template <std::size_t MaxWindow>
class VelocityFeedbackSelector {
    static_assert(MaxWindow >= 3);

public:
    VelocityFeedbackSelector(
        std::size_t window,
        double enter_disagreement,
        double exit_disagreement,
        std::size_t exit_samples) noexcept
        : window_(std::clamp<std::size_t>(window, 3, MaxWindow)),
          enter_disagreement_(std::max(0.0, enter_disagreement)),
          exit_disagreement_(std::clamp(
              exit_disagreement, 0.0, enter_disagreement_)),
          exit_samples_(std::max<std::size_t>(exit_samples, 1)) {}

    void reset() noexcept {
        positions_.fill(0.0);
        timestamps_ns_.fill(0);
        count_ = 0;
        next_ = 0;
        recovery_count_ = 0;
        using_position_derived_ = false;
    }

    [[nodiscard]] VelocitySelection update(
        double position,
        double reported_velocity,
        std::uint64_t timestamp_ns) noexcept {
        positions_[next_] = position;
        timestamps_ns_[next_] = timestamp_ns;
        next_ = (next_ + 1) % window_;
        count_ = std::min(count_ + 1, window_);

        VelocitySelection result{
            .velocity = reported_velocity,
            .position_derived_velocity = 0.0,
            .position_derived_valid = false,
            .using_position_derived = false,
        };
        if (count_ < 3) {
            return result;
        }

        const std::size_t oldest = count_ == window_ ? next_ : 0;
        const std::uint64_t origin_ns = timestamps_ns_[oldest];
        double mean_time_s = 0.0;
        double mean_position = 0.0;
        for (std::size_t sample = 0; sample < count_; ++sample) {
            const std::size_t index = (oldest + sample) % window_;
            mean_time_s += static_cast<double>(timestamps_ns_[index] - origin_ns) * 1e-9;
            mean_position += positions_[index];
        }
        mean_time_s /= static_cast<double>(count_);
        mean_position /= static_cast<double>(count_);

        double covariance = 0.0;
        double time_variance = 0.0;
        for (std::size_t sample = 0; sample < count_; ++sample) {
            const std::size_t index = (oldest + sample) % window_;
            const double time_s =
                static_cast<double>(timestamps_ns_[index] - origin_ns) * 1e-9;
            const double centered_time = time_s - mean_time_s;
            covariance += centered_time * (positions_[index] - mean_position);
            time_variance += centered_time * centered_time;
        }
        if (time_variance <= 1e-15) {
            return result;
        }

        const double derived_velocity = covariance / time_variance;
        if (!std::isfinite(derived_velocity)) {
            return result;
        }
        result.position_derived_velocity = derived_velocity;
        result.position_derived_valid = true;

        const double disagreement = std::abs(reported_velocity - derived_velocity);
        if (!std::isfinite(reported_velocity) ||
            (!using_position_derived_ && disagreement > enter_disagreement_)) {
            using_position_derived_ = true;
            recovery_count_ = 0;
        } else if (using_position_derived_) {
            if (disagreement < exit_disagreement_) {
                ++recovery_count_;
                if (recovery_count_ >= exit_samples_) {
                    using_position_derived_ = false;
                    recovery_count_ = 0;
                }
            } else {
                recovery_count_ = 0;
            }
        }

        result.using_position_derived = using_position_derived_;
        if (using_position_derived_) {
            result.velocity = derived_velocity;
        }
        return result;
    }

private:
    std::array<double, MaxWindow> positions_{};
    std::array<std::uint64_t, MaxWindow> timestamps_ns_{};
    std::size_t window_{MaxWindow};
    std::size_t count_{0};
    std::size_t next_{0};
    std::size_t recovery_count_{0};
    double enter_disagreement_{1.0};
    double exit_disagreement_{0.5};
    std::size_t exit_samples_{3};
    bool using_position_derived_{false};
};

}  // namespace yam
