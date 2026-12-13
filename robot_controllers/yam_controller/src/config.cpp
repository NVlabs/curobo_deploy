// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"

#include <array>

namespace yam {

ControllerConfig ControllerConfig::yamDefaults() {
    ControllerConfig config;

    // Commissioned YAM joint limits in application joint order.
    // Joint 7 uses the canonical URDF interval.
    constexpr std::array<double, kDof> hard_min{
        -3.28, -0.15, -0.15, -1.72, -1.72, -2.24, -0.0475};
    constexpr std::array<double, kDof> hard_max{
        3.28, 3.80, 3.28, 1.72, 1.72, 2.24, 0.01};
    constexpr std::array<double, kDof> soft_margin{
        0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.002};
    // Operator-selected command saturation limits, not safety-trip thresholds,
    // motor peak ratings or continuous-duty guarantees. See README caveats.
    // The gripper limit is motor Nm, not force at the fingers.
    constexpr std::array<double, kDof> max_effort{
        20.0, 20.0, 20.0, 5.0, 5.0, 5.0, 5.0};

    for (std::size_t i = 0; i < kDof; ++i) {
        config.limits[i] = JointLimits{
            .hard_min = hard_min[i],
            .hard_max = hard_max[i],
            .soft_min = hard_min[i] + soft_margin[i],
            .soft_max = hard_max[i] - soft_margin[i],
            .max_velocity = i < kArmDof ? 2.0 : 0.2,
            .max_acceleration = i < kArmDof ? 10.0 : 5.0,
            .max_jerk = i < kArmDof ? 750.0 : 500.0,
            .max_effort = max_effort[i],
            .max_start_position_error = i < kArmDof ? 0.35 : 0.01,
            .max_start_velocity_error = i < kArmDof ? 0.75 : 0.25,
            .max_segment_displacement = i < kArmDof ? 1.50 :
                hard_max[i] - hard_min[i] - 2.0 * soft_margin[i],
            .max_following_error = i < kArmDof ? 0.5 : 0.015,
            .max_effort_residual = 0.0,
        };
    }

    // Real-robot tracking defaults: official i2rt yam_v1 gains with the
    // J3/J4 stiffness increases and operator-selected J5 Kp=20.
    // The gripper retains its commissioned gains.
    config.tracking_kp = {80.0, 80.0, 80.0, 20.0, 20.0, 20.0, 10.0};
    config.tracking_kd = {5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5};
    config.freedrive_damping = {1.5, 1.5, 1.2, 0.4, 0.4, 0.3, 0.25};
    config.torque_scale.fill(1.0);
    // Command-torque calibration: friction_20260909T203333Z, arm joints J0..J5.
    // The gripper is not part of the arm friction fit.
    config.coulomb_friction = {
        0.526718188985334, 0.7082494573308024, 1.2014087420372432,
        0.17109321648076448, 0.117785392228296, 0.09345428499498662, 0.0};
    config.viscous_friction.fill(0.0);
    config.friction_slope = 15.0;
    config.friction_scale = 1.0;
    config.friction_velocity_limit = 0.2;
    return config;
}

}  // namespace yam
