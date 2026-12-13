// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string>

#include "yam_controller/types.hpp"

namespace yam {

struct GripperCalibrationConfig {
    double torque_nm{0.25};
    double maximum_sweep_s{2.0};
    double command_period_s{0.004};
    double position_check_period_s{0.05};
    double position_stability_threshold_rad{0.01};
    std::size_t stable_check_count{3};
    double minimum_span_rad{0.25};
};

// Calibrates motor 7 only. The routine drives to both mechanical stops,
// returns to the closed stop, sends zero torque, and disables the motor.
// It never writes persistent motor parameters.
bool calibrateGripper(
    const std::string& interface_name,
    const GripperCalibrationConfig& config,
    GripperCalibration& calibration,
    std::string& error);

}  // namespace yam
