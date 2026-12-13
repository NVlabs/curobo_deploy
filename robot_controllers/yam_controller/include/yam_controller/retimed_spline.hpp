// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "yam_controller/trajectory.hpp"

namespace yam {

// Built on the socket thread. Tick evaluation has bounded work and no allocation.
struct RetimedSplineTrajectory {
    static constexpr std::size_t kTimeIntervals = 511;
    std::uint64_t start_monotonic_ns{0};
    std::size_t spans{0};
    double speed_scale{1.0};
    double gripper_position{0.0};
    bool stationary{false};
    std::array<std::array<JointVector, 4>, kMaxSpatialControls - 3> spatial{};
    std::array<std::array<double, 4>, 29> timing{};
    std::array<double, kTimeIntervals + 1> time{};

    [[nodiscard]] double durationS() const noexcept;
    [[nodiscard]] KinematicState evaluateAt(std::uint64_t now_ns) const noexcept;
    [[nodiscard]] KinematicState evaluateSeconds(double elapsed_s) const noexcept;
    [[nodiscard]] JointVector jerkSeconds(double elapsed_s) const noexcept;
    [[nodiscard]] std::array<double, 3> timingAt(double s) const noexcept;
    [[nodiscard]] double integrate(double left, double right) const noexcept;
    [[nodiscard]] double parameter(double elapsed_s) const noexcept;
};

struct RetimedSplineBuildResult {
    bool ok{false};
    std::string message;
    RetimedSplineTrajectory trajectory{};
};

[[nodiscard]] RetimedSplineBuildResult buildRetimedSpline(
    const RetimedSplineCommandV2& command, const KinematicState& held,
    const ControllerConfig& config);

}  // namespace yam
