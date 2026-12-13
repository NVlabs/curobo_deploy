// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>

#include "yam_controller/types.hpp"

namespace yam {

struct ArmRequest {
    JointVector hold_kp{};
    JointVector hold_kd{};
    std::array<bool, kDof> enable_joint{
        true, true, true, true, true, true, true};
};

enum class RobotIoFault {
    kNone,
    kFeedbackTimeout,
    kFeedbackStale,
    kTransportUnavailable,
    kTransportError,
    kProtocolError,
    kDisableUnconfirmed,
};

struct RobotIoDiagnostics {
    std::array<std::uint32_t, kDof> command_attempts{};
    std::array<std::uint32_t, kDof> consecutive_feedback_misses{};
    std::array<std::uint64_t, kDof> feedback_age_ns{};
    JointVector position_derived_velocity{};
    std::array<bool, kDof> velocity_fallback_active{};
    std::array<std::uint64_t, kDof> velocity_fallback_count{};
    std::size_t last_missing_joint{kDof};
    std::size_t last_send_error_joint{kDof};
    int last_send_errno{0};
    std::uint64_t last_cycle_duration_ns{0};
    // Bit j remains set until motor j acknowledges disabled status.
    std::uint32_t disable_unconfirmed_mask{0};
};

class RobotIo {
public:
    virtual ~RobotIo() = default;

    virtual bool arm(
        const ArmRequest& request,
        JointSample& initial_sample,
        std::string& error) = 0;
    virtual void disarm() noexcept = 0;
    virtual bool read(JointSample& sample) noexcept = 0;
    virtual bool write(const JointCommand& command, std::uint64_t deadline_ns) noexcept = 0;
    [[nodiscard]] virtual bool armed() const noexcept = 0;
    [[nodiscard]] virtual bool disableConfirmed() const noexcept { return !armed(); }
    // Backends with coordinate conversion/quantization override this estimate.
    virtual JointVector estimateCommandEffort(
        const JointCommand& command, const JointSample& sample) const noexcept {
        JointVector effort{};
        for (std::size_t j = 0; j < kDof; ++j) {
            effort[j] = command.feedforward[j] +
                command.kp[j] * (command.position[j] - sample.position[j]) +
                command.kd[j] * (command.velocity[j] - sample.velocity[j]);
        }
        return effort;
    }
    [[nodiscard]] virtual bool requiresRealtimePreparation() const noexcept { return false; }
    [[nodiscard]] virtual RobotIoFault fault() const noexcept = 0;
    [[nodiscard]] virtual RobotIoDiagnostics diagnostics() const noexcept {
        return {};
    }
};

std::unique_ptr<RobotIo> makeFakeRobotIo(double control_period_s);

#ifdef YAM_HAS_SOCKETCAN
std::unique_ptr<RobotIo> makeSocketCanRobotIo(
    const std::string& interface_name,
    double maximum_feedback_age_s);
std::unique_ptr<RobotIo> makeSocketCanRobotIo(
    const std::string& interface_name,
    double maximum_feedback_age_s,
    const GripperCalibration& gripper_calibration);
#endif

}  // namespace yam
