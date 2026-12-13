// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "robot_control/dynamics.hpp"

namespace robot_control {

enum class ControlState : std::uint32_t {
    kStarting = 0,
    kHolding = 1,
    kTracking = 2,
    kFreedrive = 3,
    kStopping = 4,
    kProtectiveStop = 5,
    kFault = 6,
};

enum class ControlMode : std::uint32_t {
    kTracking = 0,
    kFreedrive = 1,
    kStop = 2,
};

enum class FaultCode : std::uint32_t {
    kNone = 0,
    kInvalidCommand = 1,
    kCommandExpired = 2,
    kFeedbackTimeout = 3,
    kHardwareFault = 4,
    kHardLimit = 5,
    kSoftLimit = 6,
    kFollowingError = 7,
    kExcessVelocity = 8,
    kExcessEffort = 9,
    kDeadlineMiss = 10,
    kDynamicsFailure = 11,
    kEffortResidual = 12,
    kIoFailure = 13,
    kTransportTimeout = 14,
    kTransportUnavailable = 15,
    kTransportError = 16,
    kTransportProtocol = 17,
};

enum class SafetyAction {
    kContinue,
    kBeginControlledStop,
    kDisableActuators,
};

struct JointSafetyLimits {
    double hard_min{0.0};
    double hard_max{0.0};
    double soft_min{0.0};
    double soft_max{0.0};
    double max_velocity{0.0};
    // Positive enables controlled stopping above max_velocity, hard trip here.
    double hard_velocity{0.0};
    double max_effort{0.0};
    double max_following_error{0.0};
    // Zero disables model-residual collision detection until calibrated.
    double max_effort_residual{0.0};
};

template <std::size_t Dof>
struct SafetyConfig {
    std::array<JointSafetyLimits, Dof> limits{};
    std::uint32_t max_consecutive_deadline_misses{3};
    std::uint32_t max_consecutive_feedback_misses{2};
    std::uint32_t max_consecutive_effort_residual_violations{3};
    // Command saturation may be used without treating finite motor telemetry
    // above the command limit as a fault. Invalid feedback is always rejected.
    bool check_measured_effort{true};
};

template <std::size_t Dof>
struct SafetyTick {
    JointVector<Dof> measured_position{};
    JointVector<Dof> measured_velocity{};
    JointVector<Dof> measured_effort{};
    JointVector<Dof> desired_position{};
    JointVector<Dof> predicted_effort{};
    std::array<std::uint8_t, Dof> hardware_error{};
    bool command_expired{false};
    bool check_following_error{false};
    bool check_effort_residual{false};
    bool check_command_effort{false};
};

template <std::size_t Dof>
class SafetySupervisor {
public:
    explicit SafetySupervisor(SafetyConfig<Dof> config) noexcept : config_(config) {}

    [[nodiscard]] ControlState state() const noexcept { return state_; }
    [[nodiscard]] ControlMode mode() const noexcept { return mode_; }
    [[nodiscard]] FaultCode fault() const noexcept { return fault_; }

    void reset() noexcept {
        state_ = ControlState::kStarting;
        mode_ = ControlMode::kTracking;
        fault_ = FaultCode::kNone;
        consecutive_deadline_misses_ = 0;
        consecutive_feedback_misses_ = 0;
        consecutive_effort_residual_violations_ = 0;
    }

    void feedbackReceived() noexcept {
        consecutive_feedback_misses_ = 0;
        if (state_ == ControlState::kStarting) {
            state_ = ControlState::kHolding;
        }
    }

    SafetyAction feedbackMissed(
        FaultCode fault = FaultCode::kFeedbackTimeout) noexcept {
        if (state_ == ControlState::kFault) {
            return SafetyAction::kDisableActuators;
        }
        if (consecutive_feedback_misses_ < std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_feedback_misses_;
        }
        if (consecutive_feedback_misses_ >= config_.max_consecutive_feedback_misses) {
            return latchHard(fault);
        }
        return SafetyAction::kContinue;
    }

    SafetyAction deadlineResult(bool missed) noexcept {
        if (state_ == ControlState::kFault) {
            return SafetyAction::kDisableActuators;
        }
        if (!missed) {
            consecutive_deadline_misses_ = 0;
        } else if (
            consecutive_deadline_misses_ < std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_deadline_misses_;
        }
        if (consecutive_deadline_misses_ >= config_.max_consecutive_deadline_misses) {
            return latchSoft(FaultCode::kDeadlineMiss);
        }
        return SafetyAction::kContinue;
    }

    bool activate(ControlMode mode) noexcept {
        if (state_ == ControlState::kFault || state_ == ControlState::kProtectiveStop) {
            return false;
        }
        mode_ = mode;
        switch (mode) {
            case ControlMode::kTracking:
                state_ = ControlState::kTracking;
                break;
            case ControlMode::kFreedrive:
                state_ = ControlState::kFreedrive;
                break;
            case ControlMode::kStop:
                state_ = ControlState::kStopping;
                break;
        }
        return true;
    }

    void trajectoryComplete() noexcept {
        if (state_ == ControlState::kTracking || state_ == ControlState::kStopping) {
            state_ = ControlState::kHolding;
            mode_ = ControlMode::kTracking;
        }
    }

    SafetyAction evaluate(const SafetyTick<Dof>& tick) noexcept {
        if (state_ == ControlState::kFault) {
            return SafetyAction::kDisableActuators;
        }
        if (tick.command_expired &&
            (state_ == ControlState::kTracking || state_ == ControlState::kFreedrive)) {
            return latchSoft(FaultCode::kCommandExpired);
        }
        bool effort_residual_violation = false;
        bool excess_velocity = false;
        for (std::size_t joint = 0; joint < Dof; ++joint) {
            const JointSafetyLimits& limit = config_.limits[joint];
            if (tick.hardware_error[joint] != 0U ||
                !std::isfinite(tick.measured_position[joint]) ||
                !std::isfinite(tick.measured_velocity[joint]) ||
                !std::isfinite(tick.measured_effort[joint])) {
                return latchHard(FaultCode::kHardwareFault);
            }
            if (tick.measured_position[joint] <= limit.hard_min ||
                tick.measured_position[joint] >= limit.hard_max) {
                return latchHard(FaultCode::kHardLimit);
            }
            const double speed = std::abs(tick.measured_velocity[joint]);
            if ((limit.hard_velocity > 0.0 && speed >= limit.hard_velocity) ||
                (limit.hard_velocity <= 0.0 && speed > limit.max_velocity)) {
                return latchHard(FaultCode::kExcessVelocity);
            }
            excess_velocity |= speed > limit.max_velocity;
            if (config_.check_measured_effort &&
                std::abs(tick.measured_effort[joint]) > limit.max_effort) {
                return latchHard(FaultCode::kExcessEffort);
            }
            if (tick.check_command_effort &&
                (!std::isfinite(tick.predicted_effort[joint]) ||
                 std::abs(tick.predicted_effort[joint]) > limit.max_effort)) {
                return latchHard(FaultCode::kExcessEffort);
            }
            if (!std::isfinite(tick.desired_position[joint]) ||
                tick.desired_position[joint] < limit.soft_min ||
                tick.desired_position[joint] > limit.soft_max) {
                return latchSoft(FaultCode::kSoftLimit);
            }
            if (tick.check_following_error &&
                std::abs(tick.desired_position[joint] - tick.measured_position[joint]) >
                    limit.max_following_error) {
                return latchSoft(FaultCode::kFollowingError);
            }
            if (tick.check_effort_residual && limit.max_effort_residual > 0.0 &&
                std::abs(tick.measured_effort[joint] - tick.predicted_effort[joint]) >
                    limit.max_effort_residual) {
                effort_residual_violation = true;
            }
        }
        if (tick.check_effort_residual && !effort_residual_violation) {
            consecutive_effort_residual_violations_ = 0;
        } else if (effort_residual_violation &&
            consecutive_effort_residual_violations_ <
            std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_effort_residual_violations_;
        }
        if (effort_residual_violation &&
            consecutive_effort_residual_violations_ >=
                config_.max_consecutive_effort_residual_violations) {
            return latchSoft(FaultCode::kEffortResidual);
        }
        // Keep sending the braking reference while moderate overspeed persists.
        // The hard threshold above remains active throughout the stop.
        if (excess_velocity && state_ != ControlState::kProtectiveStop)
            return latchSoft(FaultCode::kExcessVelocity);
        return SafetyAction::kContinue;
    }

    SafetyAction dynamicsFailure() noexcept {
        return latchHard(FaultCode::kDynamicsFailure);
    }

    SafetyAction invalidCommand() noexcept {
        return latchSoft(FaultCode::kInvalidCommand);
    }

    SafetyAction ioFailure(FaultCode fault = FaultCode::kIoFailure) noexcept {
        return latchHard(fault);
    }

private:
    SafetyAction latchSoft(FaultCode fault) noexcept {
        if (fault_ == FaultCode::kNone) {
            fault_ = fault;
        }
        state_ = ControlState::kProtectiveStop;
        mode_ = ControlMode::kStop;
        return SafetyAction::kBeginControlledStop;
    }

    SafetyAction latchHard(FaultCode fault) noexcept {
        if (fault_ == FaultCode::kNone) {
            fault_ = fault;
        }
        state_ = ControlState::kFault;
        mode_ = ControlMode::kStop;
        return SafetyAction::kDisableActuators;
    }

    SafetyConfig<Dof> config_{};
    ControlState state_{ControlState::kStarting};
    ControlMode mode_{ControlMode::kTracking};
    FaultCode fault_{FaultCode::kNone};
    std::uint32_t consecutive_deadline_misses_{0};
    std::uint32_t consecutive_feedback_misses_{0};
    std::uint32_t consecutive_effort_residual_violations_{0};
};

}  // namespace robot_control
