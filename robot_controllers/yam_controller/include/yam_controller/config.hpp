// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "yam_controller/types.hpp"

namespace yam {

struct JointLimits {
    double hard_min{0.0};
    double hard_max{0.0};
    double soft_min{0.0};
    double soft_max{0.0};
    double max_velocity{0.0};
    double max_acceleration{0.0};
    double max_jerk{0.0};
    double max_effort{0.0};
    double max_start_position_error{0.0};
    double max_start_velocity_error{0.0};
    // Maximum excursion within one interpolated knot interval, not whole-path travel.
    double max_segment_displacement{0.0};
    double max_following_error{0.0};
    double max_effort_residual{0.0};
};

struct ControllerConfig {
    std::array<JointLimits, kDof> limits{};
    JointVector tracking_kp{};
    JointVector tracking_kd{};
    JointVector freedrive_damping{};
    JointVector torque_scale{};
    JointVector coulomb_friction{};
    JointVector viscous_friction{};

    double control_period_s{0.004};
    double stop_duration_s{0.35};
    double mode_transition_s{0.35};
    double payload_min_kg{0.0};
    double payload_max_kg{5.0};
    double max_command_age_s{0.5};
    double minimum_command_lead_s{0.010};
    // Allow three 250 Hz control periods of activation jitter. Commands that
    // miss this window are dropped without faulting the robot.
    double late_command_tolerance_s{0.012};
    double maximum_feedback_age_s{0.012};
    double velocity_deadband{0.005};
    double startup_feedforward_ramp_s{0.5};
    // Enabled only by the real daemon after successful end-stop calibration.
    bool open_gripper_on_startup{false};
    // Real daemon default: six arm joints move relative to the measured startup pose.
    bool offset_arm_on_startup{false};
    double friction_slope{15.0};
    double friction_scale{0.0};
    double friction_velocity_limit{0.2};
    double gripper_contact_effort{5.0};
    double gripper_hold_offset_m{0.01};
    std::uint32_t velocity_filter_window{12};
    std::uint32_t max_consecutive_deadline_misses{3};
    std::uint32_t max_consecutive_feedback_misses{2};
    std::uint32_t max_consecutive_effort_residual_violations{3};
    int realtime_cpu{-1};
    int realtime_priority{80};

    static ControllerConfig yamDefaults();
    double executionVelocityLimit(std::size_t joint) const noexcept {
        return limits[joint].max_velocity * (joint < kArmDof ? 2.0 : 1.0);
    }
    double hardVelocityLimit(std::size_t joint) const noexcept {
        return joint < kArmDof ? 5.0 : 0.0;
    }
};

}  // namespace yam
