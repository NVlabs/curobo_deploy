// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "yam_controller/config.hpp"
#include "yam_controller/types.hpp"

namespace yam {

struct KinematicState {
    JointVector position{};
    JointVector velocity{};
    JointVector acceleration{};
};

struct QuinticSegment {
    double start_offset_s{0.0};
    double duration_s{0.0};
    std::array<JointVector, 6> coefficient{};

    [[nodiscard]] KinematicState evaluate(double local_time_s) const noexcept;
};

struct QuinticTrajectory {
    std::uint64_t source_sequence{0};
    std::uint64_t start_monotonic_ns{0};
    std::uint64_t valid_until_monotonic_ns{0};
    std::size_t segment_count{0};
    std::array<QuinticSegment, kMaxQuinticSegments> segments{};

    [[nodiscard]] double durationS() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return segment_count == 0; }
    [[nodiscard]] KinematicState evaluateAt(std::uint64_t monotonic_ns) const noexcept;
};

struct TrajectoryBuildResult {
    bool ok{false};
    FaultCode fault{FaultCode::kInvalidCommand};
    std::string message;
    QuinticTrajectory trajectory{};
};

class TrajectoryBuilder {
public:
    explicit TrajectoryBuilder(ControllerConfig config) : config_(config) {}

    [[nodiscard]] TrajectoryBuildResult build(
        const CubicBSplineCommandV2& command,
        const KinematicState& predicted_start) const;

    [[nodiscard]] TrajectoryBuildResult build(
        const SampledTrajectoryCommandV2& command,
        const KinematicState& predicted_start) const;

    [[nodiscard]] TrajectoryBuildResult makeStop(
        std::uint64_t sequence,
        std::uint64_t start_monotonic_ns,
        const KinematicState& start) const;

    // Allocation-free stop construction for the real-time safety path.
    [[nodiscard]] bool makeStopRealtime(
        std::uint64_t sequence,
        std::uint64_t start_monotonic_ns,
        const KinematicState& start,
        QuinticTrajectory& trajectory) const noexcept;

    // Re-anchor the first transition segment to fresh freedrive motion.
    // Validation is bounded and allocation-free; an unsafe bridge is rejected.
    [[nodiscard]] bool rebaseStartRealtime(
        QuinticTrajectory& trajectory, std::uint64_t start_ns,
        const KinematicState& start) const noexcept;

private:
    ControllerConfig config_;
};

}  // namespace yam
