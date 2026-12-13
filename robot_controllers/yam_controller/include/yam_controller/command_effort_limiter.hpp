// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "yam_controller/robot_io.hpp"

namespace yam {

// Limit the complete MIT command, not just feedforward. Only saturated joints
// have their per-tick Kp, Kd and feedforward scaled together; references and
// configured gains are unchanged. Re-estimate with raw feedback and the
// backend's actual coordinate conversion/packing after each bounded pass.
// This bounds the estimate at this sample, not motor torque between samples.
// Callers must retain the final safety check and suppress an invalid result.
inline JointVector limitCommandEffort(
    const RobotIo& io, const JointSample& sample, const JointVector& limits,
    JointCommand& command) noexcept {
    JointVector effort = io.estimateCommandEffort(command, sample);
    constexpr int kMaxPasses = 4;
    constexpr double kQuantizationHeadroom = 0.99;
    for (int pass = 0; pass < kMaxPasses; ++pass) {
        bool changed = false;
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            if (!std::isfinite(limits[joint]) || limits[joint] <= 0.0) {
                effort[joint] = std::numeric_limits<double>::quiet_NaN();
                return effort;
            }
            if (!std::isfinite(effort[joint])) {
                // Do not turn invalid arithmetic/configuration into a command.
                return effort;
            }
            if (std::abs(effort[joint]) <= limits[joint]) {
                continue;
            }
            const double scale =
                kQuantizationHeadroom * limits[joint] / std::abs(effort[joint]);
            command.kp[joint] *= scale;
            command.kd[joint] *= scale;
            command.feedforward[joint] *= scale;
            changed = true;
        }
        if (!changed) {
            break;
        }
        effort = io.estimateCommandEffort(command, sample);
    }
    // Clipped protocol fields can make gain scaling non-linear. If a finite
    // request still exceeds its limit, send its bounded total as feedforward
    // for this joint/tick, with PD disabled so it cannot add extra torque.
    // Normal (including normally saturated) commands keep motor-side PD.
    bool fallback = false;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        if (std::isfinite(effort[joint]) &&
            std::abs(effort[joint]) > limits[joint]) {
            command.kp[joint] = 0.0;
            command.kd[joint] = 0.0;
            command.feedforward[joint] = std::clamp(
                effort[joint], -kQuantizationHeadroom * limits[joint],
                kQuantizationHeadroom * limits[joint]);
            fallback = true;
        }
    }
    return fallback ? io.estimateCommandEffort(command, sample) : effort;
}

}  // namespace yam
