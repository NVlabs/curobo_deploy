// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "yam_controller/dm_protocol.hpp"
#include "yam_controller/types.hpp"

namespace yam::hardware {

inline constexpr std::uint32_t kFirstMotorId = 1;
inline constexpr std::uint32_t kFeedbackIdOffset = 16;
inline constexpr std::size_t kGripperJoint = kDof - 1;
inline constexpr double kGripperClosedMotorRad = 0.0;
inline constexpr double kGripperOpenedMotorRad = -5.4;
inline constexpr double kGripperStrokeM = -0.0475;
// Model/IPC coordinates: q_joint = q_encoder + offset. Apply only at the
// hardware boundary; FK, dynamics, limits, trajectories and fake IO use q_joint.
inline constexpr std::array<double, kArmDof> kArmJointPositionOffsetsRad{
    0.0, 0.0, 0.0, -0.11728612573401895, 0.0, 0.0};  // joint4: -6.72 deg

constexpr std::uint32_t motorId(std::size_t joint) noexcept {
    return kFirstMotorId + static_cast<std::uint32_t>(joint);
}

constexpr std::uint32_t feedbackId(std::size_t joint) noexcept {
    return motorId(joint) + kFeedbackIdOffset;
}

inline bool feedbackJoint(std::uint32_t id, std::size_t& joint) noexcept {
    if (id < feedbackId(0) || id > feedbackId(kDof - 1)) {
        return false;
    }
    joint = static_cast<std::size_t>(id - feedbackId(0));
    return true;
}

inline const dm::MotorConstants& motorConstants(std::size_t joint) noexcept {
    if (joint < 3) {
        return dm::kDm4340Vmax5;
    }
    if (joint < kGripperJoint) {
        return dm::kDm4310Vmax5;
    }
    return dm::kDm4310;
}

inline double motorPosition(
    std::size_t joint,
    double position,
    const GripperCalibration& calibration = {}) noexcept {
    if (joint != kGripperJoint) {
        return position - kArmJointPositionOffsetsRad[joint];
    }
    const double motor_per_meter =
        (calibration.open_motor_rad - calibration.closed_motor_rad) /
        kGripperStrokeM;
    return calibration.closed_motor_rad + position * motor_per_meter;
}

inline double motorVelocity(
    std::size_t joint,
    double velocity,
    const GripperCalibration& calibration = {}) noexcept {
    if (joint != kGripperJoint) {
        return velocity;
    }
    return velocity *
        (calibration.open_motor_rad - calibration.closed_motor_rad) /
        kGripperStrokeM;
}

inline std::array<std::uint8_t, 8> packMotorCommand(
    std::size_t joint, const JointCommand& command,
    const GripperCalibration& calibration = {}) noexcept {
    return dm::packMit(
        motorPosition(joint, command.position[joint], calibration),
        motorVelocity(joint, command.velocity[joint], calibration),
        command.kp[joint], command.kd[joint], command.feedforward[joint],
        motorConstants(joint));
}

// All terms are in motor coordinates; output is motor torque in Nm,
// including for the prismatic gripper. Decode the actual packed command so
// clipping and quantization are identical to those sent on the wire.
inline double motorCommandEffort(
    std::size_t joint, const JointCommand& command,
    double measured_position, double measured_velocity,
    const GripperCalibration& calibration = {}) noexcept {
    const auto packed = dm::unpackMit(
        packMotorCommand(joint, command, calibration), motorConstants(joint));
    return packed.torque +
        packed.kp * (packed.position - motorPosition(joint, measured_position, calibration)) +
        packed.kd * (packed.velocity - motorVelocity(joint, measured_velocity, calibration));
}

inline double jointPosition(
    std::size_t joint,
    double position,
    const GripperCalibration& calibration = {}) noexcept {
    if (joint != kGripperJoint) {
        return position + kArmJointPositionOffsetsRad[joint];
    }
    const double meter_per_motor =
        kGripperStrokeM /
        (calibration.open_motor_rad - calibration.closed_motor_rad);
    return (position - calibration.closed_motor_rad) * meter_per_motor;
}

inline double jointVelocity(
    std::size_t joint,
    double velocity,
    const GripperCalibration& calibration = {}) noexcept {
    if (joint != kGripperJoint) {
        return velocity;
    }
    return velocity *
        kGripperStrokeM /
        (calibration.open_motor_rad - calibration.closed_motor_rad);
}

}  // namespace yam::hardware
