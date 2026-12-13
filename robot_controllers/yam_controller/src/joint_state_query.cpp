// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/gripper_calibration.hpp"
#include "yam_controller/robot_io.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

namespace {

void usage(const char* program) {
    std::cerr << "Usage: " << program
              << " --can INTERFACE --arm [--no-gripper-calibration]\n"
              << "Actively enables each motor, sends a zero-gain/zero-torque "
                 "sample command, prints one state, and disables all motors. "
                 "Gripper calibration runs by default.\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string interface_name = "can0";
    bool allow_motor_enable = false;
    bool calibrate_gripper = true;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--can" && i + 1 < argc) {
            interface_name = argv[++i];
        } else if (argument == "--arm") {
            allow_motor_enable = true;
        } else if (argument == "--no-gripper-calibration") {
            calibrate_gripper = false;
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (!allow_motor_enable) {
        std::cerr << "Refusing to enable motors without explicit --arm\n";
        return 2;
    }

    yam::GripperCalibration gripper_calibration;
    if (calibrate_gripper) {
        std::string calibration_error;
        if (!yam::calibrateGripper(
                interface_name, yam::GripperCalibrationConfig{},
                gripper_calibration, calibration_error)) {
            std::cerr << "gripper calibration failed: "
                      << calibration_error << '\n';
            return 3;
        }
    }

    // Arming is sequential, so allow the first sample to remain valid while
    // all seven motors are queried. No periodic control loop is started.
    std::unique_ptr<yam::RobotIo> robot =
        yam::makeSocketCanRobotIo(
            interface_name, 1.0, gripper_calibration);
    yam::JointSample sample;
    yam::ArmRequest request{};
    std::string error;
    if (!robot->arm(request, sample, error)) {
        std::cerr << "joint-state query failed: " << error << '\n';
        robot->disarm();
        return 4;
    }

    std::cout << "joint,position,velocity,effort,error\n" << std::setprecision(10);
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        std::cout << joint + 1 << ',' << sample.position[joint] << ','
                  << sample.velocity[joint] << ',' << sample.effort[joint]
                  << ',' << static_cast<unsigned>(sample.motor_error[joint])
                  << '\n';
    }
    robot->disarm();
    if (!robot->disableConfirmed()) {
        std::cerr << "Motor disable unconfirmed: mask="
                  << robot->diagnostics().disable_unconfirmed_mask << '\n';
    }
    return robot->disableConfirmed() ? 0 : 7;
}
