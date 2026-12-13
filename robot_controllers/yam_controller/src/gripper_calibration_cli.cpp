// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/gripper_calibration.hpp"

#include <iostream>
#include <string>

namespace {

void usage(const char* program) {
    std::cerr << "Usage: " << program << " [--can INTERFACE]\n"
              << "Calibrates motor 7 only and leaves it disabled.\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string interface_name = "can0";
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--can" && i + 1 < argc) {
            interface_name = argv[++i];
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    yam::GripperCalibration calibration;
    std::string error;
    if (!yam::calibrateGripper(
            interface_name, yam::GripperCalibrationConfig{},
            calibration, error)) {
        std::cerr << "gripper calibration failed: " << error << '\n';
        return 2;
    }
    return 0;
}
