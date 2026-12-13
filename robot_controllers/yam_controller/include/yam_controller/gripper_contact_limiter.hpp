// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>

namespace yam {

// Latches on contact in either direction and holds near the measured
// position. A command reversal releases the latch once contact effort falls
// below the threshold.
class GripperContactLimiter {
public:
    GripperContactLimiter(double effort_threshold, double hold_offset) noexcept
        : effort_threshold_(effort_threshold), hold_offset_(hold_offset) {}

    void reset() noexcept {
        limited_ = false;
        limited_direction_ = 0;
    }

    [[nodiscard]] double apply(
        double target_position,
        double measured_position,
        double measured_effort) noexcept {
        if (effort_threshold_ <= 0.0) {
            reset();
            return target_position;
        }
        const int target_direction = sign(target_position - measured_position);
        if (std::abs(measured_effort) > effort_threshold_) {
            limited_ = true;
            limited_direction_ = target_direction;
        }
        if (limited_ && target_direction != 0 && target_direction != limited_direction_) {
            limited_ = false;
        }
        if (limited_) {
            return measured_position +
                static_cast<double>(sign(measured_effort)) * hold_offset_;
        }
        return target_position;
    }

    [[nodiscard]] bool limited() const noexcept { return limited_; }

private:
    static int sign(double value) noexcept {
        return (value > 0.0) - (value < 0.0);
    }

    double effort_threshold_{0.0};
    double hold_offset_{0.0};
    bool limited_{false};
    int limited_direction_{0};
};

}  // namespace yam
