// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "robot_control/dynamics.hpp"
#include "robot_control/safety.hpp"

namespace yam {

inline constexpr std::uint32_t kAbiVersion = 2;
inline constexpr std::size_t kDof = 7;
inline constexpr std::size_t kArmDof = 6;
inline constexpr std::size_t kMaxControlPoints = 20;
inline constexpr std::size_t kMaxTrajectorySamples = 81;
inline constexpr std::size_t kMaxQuinticSegments = kMaxTrajectorySamples - 1;
inline constexpr std::size_t kMaxSpatialControls = 70;
inline constexpr std::size_t kTimingControls = 32;

using JointVector = robot_control::JointVector<kDof>;

struct GripperCalibration {
    // Defaults preserve the previous fixed conversion when calibration is
    // explicitly skipped. Real hardware startup replaces both endpoints.
    double closed_motor_rad{0.0};
    double open_motor_rad{-5.4};
};

enum class ControlMode : std::uint32_t {
    kTrackCubic = 0,
    kFreedrive = 1,
    kStop = 2,
};

using ControllerState = robot_control::ControlState;
using FaultCode = robot_control::FaultCode;

struct CubicBSplineCommandV2 {
    std::uint32_t abi_version{kAbiVersion};
    std::uint32_t num_joints{static_cast<std::uint32_t>(kDof)};

    std::uint64_t sequence{0};
    std::uint64_t generated_monotonic_ns{0};
    std::uint64_t start_monotonic_ns{0};
    std::uint64_t valid_until_monotonic_ns{0};

    std::uint32_t num_control_points{0};
    ControlMode control_mode{ControlMode::kTrackCubic};
    double knot_dt_s{0.0};
    double speed_scale{1.0};
    double payload_mass_kg{0.0};

    double control_points[kMaxControlPoints][kDof]{};
};

struct SampledTrajectoryCommandV2 {
    std::uint32_t abi_version{kAbiVersion};
    std::uint32_t num_joints{static_cast<std::uint32_t>(kDof)};

    std::uint64_t sequence{0};
    std::uint64_t generated_monotonic_ns{0};
    std::uint64_t start_monotonic_ns{0};
    std::uint64_t valid_until_monotonic_ns{0};

    std::uint32_t num_samples{0};
    ControlMode control_mode{ControlMode::kTrackCubic};
    double speed_scale{1.0};
    double payload_mass_kg{0.0};

    double segment_dt_s[kMaxTrajectorySamples - 1]{};
    double position[kMaxTrajectorySamples][kDof]{};
    double velocity[kMaxTrajectorySamples][kDof]{};
    double acceleration[kMaxTrajectorySamples][kDof]{};
};

// Format 1: complete cardinal cubic spatial controls and clamped cubic x(s).
// Arm only; the gripper is held explicitly for the entire phase.
struct RetimedSplineCommandV2 {
    std::uint32_t abi_version{kAbiVersion};
    std::uint32_t num_joints{static_cast<std::uint32_t>(kArmDof)};
    std::uint64_t sequence{0}, generated_monotonic_ns{0};
    std::uint64_t start_monotonic_ns{0}, valid_until_monotonic_ns{0};
    std::uint32_t format_version{1}, num_spatial_controls{0};
    std::uint32_t num_timing_controls{static_cast<std::uint32_t>(kTimingControls)}, reserved{0};
    double speed_scale{1.0}, payload_mass_kg{0.0}, gripper_position{0.0};
    double spatial_controls[kMaxSpatialControls][kArmDof]{};
    double timing_controls[kTimingControls]{};
};
static_assert(std::is_trivially_copyable_v<RetimedSplineCommandV2>);

struct JointStateV2 {
    std::uint32_t abi_version{kAbiVersion};
    std::uint32_t num_joints{static_cast<std::uint32_t>(kDof)};

    std::uint64_t sequence{0};
    std::uint64_t sample_monotonic_ns{0};
    std::uint64_t accepted_command_sequence{0};
    std::uint64_t applied_command_sequence{0};

    double position[kDof]{};
    double velocity[kDof]{};
    // Raw motor-reported current/torque estimate; this is not sensed joint torque.
    double effort[kDof]{};
    double command_position[kDof]{};
    double command_velocity[kDof]{};
    // Estimated torque requested by the last successful MIT command:
    // tau_ff + kp*(q_des-q) + kd*(v_des-v), in motor coordinates (Nm),
    // including the gripper. YAM has no torque sensors.
    double command_effort[kDof]{};

    ControllerState controller_state{ControllerState::kStarting};
    ControlMode active_control_mode{ControlMode::kTrackCubic};
    FaultCode fault_code{FaultCode::kNone};
    // ABI v2 reserved word: bits 0..6 identify unconfirmed motor disables.
    std::uint32_t reserved{0};
    std::uint64_t command_age_ns{0};
};

struct JointSample {
    std::uint64_t monotonic_ns{0};
    JointVector position{};
    JointVector velocity{};
    JointVector effort{};
    std::array<std::uint8_t, kDof> motor_error{};
    // Native feedback timestamps/raw reported joint velocities, before
    // alias recovery and control smoothing. Zero timestamps use the tick time.
    std::array<std::uint64_t, kDof> feedback_monotonic_ns{};
    JointVector reported_velocity{};
    bool has_reported_velocity{false};
};

struct JointCommand {
    JointVector position{};
    JointVector velocity{};
    JointVector feedforward{};
    JointVector kp{};
    JointVector kd{};
};

static_assert(std::is_standard_layout_v<CubicBSplineCommandV2>);
static_assert(std::is_trivially_copyable_v<CubicBSplineCommandV2>);
static_assert(std::is_standard_layout_v<SampledTrajectoryCommandV2>);
static_assert(std::is_trivially_copyable_v<SampledTrajectoryCommandV2>);
static_assert(std::is_standard_layout_v<JointStateV2>);
static_assert(std::is_trivially_copyable_v<JointStateV2>);
static_assert(sizeof(ControlMode) == sizeof(std::uint32_t));

}  // namespace yam
