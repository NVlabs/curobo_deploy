// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/dm_protocol.hpp"
#include "yam_controller/hardware_layout.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>

int main() {
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        std::size_t decoded_joint = yam::kDof;
        assert(yam::hardware::feedbackJoint(
            yam::hardware::feedbackId(joint), decoded_joint));
        assert(decoded_joint == joint);
    }
    std::size_t invalid_joint = 0;
    assert(!yam::hardware::feedbackJoint(16, invalid_joint));
    assert(!yam::hardware::feedbackJoint(24, invalid_joint));
    assert(std::abs(yam::hardware::motorPosition(0, 0.4) - 0.4) < 1e-12);
    assert(std::abs(yam::hardware::jointPosition(0, 0.4) - 0.4) < 1e-12);
    assert(std::abs(yam::hardware::motorPosition(6, -0.0475) + 5.4) < 1e-12);
    assert(std::abs(yam::hardware::jointPosition(6, -5.4) + 0.0475) < 1e-12);

    // J4 has a calibrated zero offset, not a motion or a velocity/torque scale.
    const double joint4_offset = -6.72 * std::acos(-1.0) / 180.0;
    for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
        const double offset = joint == 3 ? joint4_offset : 0.0;
        for (double raw : {-1.2, 0.0, .20275425, 1.2}) {
            const double q = yam::hardware::jointPosition(joint, raw);
            assert(std::abs(q - (raw + offset)) < 1e-12);
            assert(std::abs(yam::hardware::motorPosition(joint, q) - raw) < 1e-12);
            assert(yam::hardware::motorVelocity(joint, .3) == .3);
            assert(yam::hardware::jointVelocity(joint, -.3) == -.3);
        }
    }
    yam::JointCommand corrected;
    corrected.position[3] = .1;
    corrected.velocity[3] = .2;
    corrected.kp[3] = 20;
    corrected.kd[3] = 1;
    corrected.feedforward[3] = .5;
    const auto target = yam::dm::unpackMit(
        yam::hardware::packMotorCommand(3, corrected), yam::hardware::motorConstants(3));
    assert(std::abs(target.position - (.1 - joint4_offset)) < .0004);
    const double effort = yam::hardware::motorCommandEffort(3, corrected, .08, .1);
    assert(std::abs(effort - (target.torque + target.kp*(target.position-(.08-joint4_offset)) +
                            target.kd*(target.velocity-.1))) < 1e-12);

    const yam::GripperCalibration calibrated{
        .closed_motor_rad = 0.2,
        .open_motor_rad = -2.8,
    };
    assert(std::abs(
        yam::hardware::jointPosition(6, 0.2, calibrated)) < 1e-12);
    assert(std::abs(
        yam::hardware::jointPosition(6, -2.8, calibrated) + 0.0475) < 1e-12);
    assert(std::abs(
        yam::hardware::motorPosition(6, -0.02375, calibrated) + 1.3) < 1e-12);
    assert(std::abs(
        yam::hardware::jointVelocity(6, -3.0, calibrated) + 0.0475) < 1e-12);

    using namespace yam::dm;

    assert(kDm4340.velocity_min == -10.0);
    assert(kDm4340.velocity_max == 10.0);
    assert(kDm4310.velocity_min == -30.0);
    assert(kDm4310.velocity_max == 30.0);
    for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
        assert(yam::hardware::motorConstants(joint).velocity_min == -5.0);
        assert(yam::hardware::motorConstants(joint).velocity_max == 5.0);
    }
    assert(yam::hardware::motorConstants(6).velocity_min == -30.0);
    assert(yam::hardware::motorConstants(6).velocity_max == 30.0);

    const auto zero = packMit(0.0, 0.0, 0.0, 0.0, 0.0, kDm4310);
    const std::array<std::uint8_t, 8> expected{
        0x7F, 0xFF, 0x7F, 0xF0, 0x00, 0x00, 0x07, 0xFF};
    assert(zero == expected);

    assert(kMotorClearError[7] == 0xFBU);
    assert(kStartupNeedsClear == 0x2U);

    const std::array<std::uint8_t, 8> feedback_bytes{
        0x10, 0x7F, 0xFF, 0x7F, 0xF7, 0xFF, 35, 37};
    const Feedback feedback = unpackFeedback(feedback_bytes, kDm4310);
    assert(feedback.error == 1);
    assert(std::abs(feedback.position) < 0.001);
    assert(std::abs(feedback.velocity) < 0.02);
    assert(std::abs(feedback.torque) < 0.01);
    assert(feedback.mos_temperature == 35);
    assert(feedback.rotor_temperature == 37);

    assert(kMotorEnable.back() == 0xFC);
    assert(kMotorDisable.back() == 0xFD);

    yam::JointCommand command;
    command.position[6] = -0.021;
    command.kp[6] = 5;
    command.kd[6] = .25;
    // A 1 mm closing error is approximately -0.063 motor rad with
    // this calibration, hence ~-0.31 Nm, not -0.005 Nm.
    const double gripper_effort = yam::hardware::motorCommandEffort(
        6, command, -.020, 0, calibrated);
    assert(gripper_effort < -.30 && gripper_effort > -.33);
    auto reverse = calibrated;
    reverse.open_motor_rad = 3.2;
    const double reverse_effort = yam::hardware::motorCommandEffort(
        6, command, -.020, 0, reverse);
    assert(reverse_effort > .29 && reverse_effort < .33);
    command.feedforward[6] = 100.0;
    const double clipped_effort = yam::hardware::motorCommandEffort(
        6, command, -.020, 0, calibrated);
    assert(clipped_effort > 9.6 && clipped_effort < 9.8);
    return 0;
}
