// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/controller.hpp"
#include "yam_controller/command_effort_limiter.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <utility>

namespace yam {
namespace {

constexpr std::uint64_t kNanosecondsPerSecond = 1'000'000'000ULL;

timespec toTimespec(std::uint64_t time_ns) noexcept {
    return timespec{
        .tv_sec = static_cast<time_t>(time_ns / kNanosecondsPerSecond),
        .tv_nsec = static_cast<long>(time_ns % kNanosecondsPerSecond),
    };
}

bool recognizedMode(ControlMode mode) noexcept {
    return mode == ControlMode::kTrackCubic || mode == ControlMode::kFreedrive ||
        mode == ControlMode::kStop;
}

robot_control::ControlMode safetyMode(ControlMode mode) noexcept {
    switch (mode) {
        case ControlMode::kTrackCubic:
            return robot_control::ControlMode::kTracking;
        case ControlMode::kFreedrive:
            return robot_control::ControlMode::kFreedrive;
        case ControlMode::kStop:
            return robot_control::ControlMode::kStop;
    }
    return robot_control::ControlMode::kStop;
}

robot_control::SafetyConfig<kDof> makeSafetyConfig(const ControllerConfig& config) {
    robot_control::SafetyConfig<kDof> result;
    // YAM effort limits are command clamps, not measured-torque trip levels.
    // Leave telemetry untouched; nonfinite feedback/hardware errors still fault.
    result.check_measured_effort = false;
    result.max_consecutive_deadline_misses = config.max_consecutive_deadline_misses;
    result.max_consecutive_feedback_misses = config.max_consecutive_feedback_misses;
    result.max_consecutive_effort_residual_violations =
        config.max_consecutive_effort_residual_violations;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        const JointLimits& source = config.limits[joint];
        result.limits[joint] = {
            .hard_min = source.hard_min,
            .hard_max = source.hard_max,
            .soft_min = source.soft_min,
            .soft_max = source.soft_max,
            .max_velocity = config.executionVelocityLimit(joint),
            .hard_velocity = config.hardVelocityLimit(joint),
            .max_effort = source.max_effort,
            .max_following_error = source.max_following_error,
            .max_effort_residual = source.max_effort_residual,
        };
    }
    return result;
}

robot_control::ImpedanceConfig<kDof> makeImpedanceConfig(const ControllerConfig& config) {
    robot_control::ImpedanceConfig<kDof> result;
    result.tracking_kp = config.tracking_kp;
    result.tracking_kd = config.tracking_kd;
    result.freedrive_damping = config.freedrive_damping;
    result.feedforward_scale = config.torque_scale;
    result.coulomb_friction = config.coulomb_friction;
    result.viscous_friction = config.viscous_friction;
    result.freedrive_enabled = {true, true, true, true, true, true, false};
    result.feedforward_enabled = {true, true, true, true, true, true, false};
    result.payload = defaultAttachedPayload();
    result.control_period_s = config.control_period_s;
    result.payload_min_kg = config.payload_min_kg;
    result.payload_max_kg = config.payload_max_kg;
    result.payload_mass_rate_kg_s = 1.0;  // 500 g ramps up/down in 0.5 seconds.
    result.feedforward_ramp_duration_s = config.startup_feedforward_ramp_s;
    result.friction_slope = config.friction_slope;
    result.friction_scale = config.friction_scale;
    result.friction_velocity_limit = config.friction_velocity_limit;
    return result;
}

robot_control::FaultCode ioFaultCode(RobotIoFault fault) noexcept {
    switch (fault) {
        case RobotIoFault::kFeedbackTimeout:
        case RobotIoFault::kFeedbackStale:
            return robot_control::FaultCode::kTransportTimeout;
        case RobotIoFault::kTransportUnavailable:
            return robot_control::FaultCode::kTransportUnavailable;
        case RobotIoFault::kTransportError:
            return robot_control::FaultCode::kTransportError;
        case RobotIoFault::kProtocolError:
            return robot_control::FaultCode::kTransportProtocol;
        case RobotIoFault::kDisableUnconfirmed:
            return robot_control::FaultCode::kIoFailure;
        case RobotIoFault::kNone:
            return robot_control::FaultCode::kIoFailure;
    }
    return robot_control::FaultCode::kIoFailure;
}

}  // namespace

std::uint64_t monotonicNowNs() noexcept {
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(now.tv_sec) * kNanosecondsPerSecond +
        static_cast<std::uint64_t>(now.tv_nsec);
}

Controller::Controller(
    ControllerConfig config,
    std::unique_ptr<RobotIo> robot_io,
    std::unique_ptr<DynamicsModel> dynamics)
    : config_(config),
      robot_io_(std::move(robot_io)),
      trajectory_builder_(config_),
      safety_(makeSafetyConfig(config_)),
      impedance_(makeImpedanceConfig(config_), std::move(dynamics)),
      velocity_filter_(config_.velocity_filter_window, config_.velocity_deadband),
      gripper_contact_limiter_(
          config_.gripper_contact_effort, config_.gripper_hold_offset_m) {}

Controller::~Controller() { disarm(); }

bool Controller::configurePayloadAttachment(
    std::string_view parent_link,
    const robot_control::RigidTransform& parent_to_payload,
    const robot_control::InertialProperties& inertia,
    std::string& error) {
    if (robot_io_ && robot_io_->armed()) {
        error = "payload attachment geometry can only change while disarmed";
        return false;
    }
    if (!std::isfinite(inertia.mass_kg) || inertia.mass_kg < config_.payload_min_kg ||
        inertia.mass_kg > config_.payload_max_kg) {
        error = "initial payload mass is outside configured bounds";
        return false;
    }
    if (!impedance_.updatePayloadAttachment(
            parent_link, parent_to_payload, inertia)) {
        error = "payload attachment link or inertial properties are invalid";
        return false;
    }
    requested_payload_mass_kg_ = inertia.mass_kg;
    return true;
}

bool Controller::arm(std::string& error) {
    if (!robot_io_ || !impedance_.valid()) {
        error = "controller dependencies are not initialized";
        return false;
    }
    if (robot_io_->requiresRealtimePreparation() && !realtime_prepared_) {
        error = "real-time execution must be prepared before arming this backend";
        return false;
    }
    safety_.reset();
    impedance_.resetFeedforwardRamp();
    velocity_filter_.reset();
    for (auto& monitor : velocity_safety_) monitor.reset();
    gripper_contact_limiter_.reset();
    feedback_ready_.store(false, std::memory_order_release);
    startup_motion_.store(false, std::memory_order_release);
    startup_motion_started_.store(false, std::memory_order_release);
    mode_transition_ = {};
    have_last_motor_command_ = false;

    JointSample initial_sample;
    const ArmRequest request{
        .hold_kp = config_.tracking_kp,
        .hold_kd = config_.tracking_kd,
    };
    if (!robot_io_->arm(request, initial_sample, error)) {
        return false;
    }
    initial_sample.monotonic_ns = monotonicNowNs();
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        static_cast<void>(velocity_safety_[joint].update(
            initial_sample.position[joint], initial_sample.velocity[joint],
            initial_sample.feedback_monotonic_ns[joint] != 0
                ? initial_sample.feedback_monotonic_ns[joint] : initial_sample.monotonic_ns,
            config_.executionVelocityLimit(joint), config_.hardVelocityLimit(joint)));
    }
    initial_sample.velocity = velocity_filter_.update(initial_sample.velocity);
    const robot_control::SafetyTick<kDof> initial_tick{
        .measured_position = initial_sample.position,
        .measured_velocity = initial_sample.velocity,
        .measured_effort = initial_sample.effort,
        .desired_position = initial_sample.position,
        .predicted_effort = {},
        .hardware_error = initial_sample.motor_error,
    };
    if (safety_.evaluate(initial_tick) != robot_control::SafetyAction::kContinue) {
        error = "initial robot state violates configured safety limits";
        robot_io_->disarm();
        mirrorSafetyState();
        return false;
    }
    safety_.feedbackReceived();
    last_sample_ = initial_sample;
    hold_position_ = initial_sample.position;
    last_motor_command_.position = initial_sample.position;
    last_motor_command_.velocity.fill(0.0);
    last_motor_command_.feedforward.fill(0.0);
    last_motor_command_.kp = config_.tracking_kp;
    last_motor_command_.kd = config_.tracking_kd;
    last_command_effort_.fill(0.0);
    have_last_motor_command_ = true;
    if (config_.open_gripper_on_startup || config_.offset_arm_on_startup) {
        // Validate the entire sequence before moving: four seconds to open,
        // then 4/1.5 seconds for the six-joint offset, with zero endpoint v/a.
        SampledTrajectoryCommandV2 command;
        command.sequence = 1;
        command.generated_monotonic_ns = initial_sample.monotonic_ns;
        command.start_monotonic_ns = initial_sample.monotonic_ns + 50'000'000;
        command.valid_until_monotonic_ns = command.start_monotonic_ns + 13'000'000'000;
        command.num_samples = 1;
        command.payload_mass_kg = requested_payload_mass_kg_;
        // Tiny inward numerical margin avoids Bernstein-bound roundoff at the
        // soft limit; the physical two-millimeter end-stop margin is unchanged.
        const double open_position = config_.limits[kDof - 1].soft_min + 1e-6;
        for (std::size_t point = 0; point < 3; ++point) {
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                command.position[point][joint] = initial_sample.position[joint];
            }
        }
        if (config_.open_gripper_on_startup) {
            command.segment_dt_s[command.num_samples - 1] = 4.0;
            command.position[command.num_samples++][kDof - 1] = open_position;
        }
        if (config_.offset_arm_on_startup) {
            const auto point = command.num_samples++;
            command.segment_dt_s[point - 1] = 4.0 / 1.5;
            command.position[point][kDof - 1] = command.position[point - 1][kDof - 1];
            for (std::size_t joint = 0; joint < kArmDof; ++joint) {
                command.position[point][joint] += 0.2;
            }
        }
        const auto built = trajectory_builder_.build(
            command, KinematicState{.position = initial_sample.position});
        if (!built.ok) {
            error = "startup motion rejected: " + built.message;
            robot_io_->disarm();
            return false;
        }
        pending_command_ = PreparedCommand{
            .mode = ControlMode::kTrackCubic,
            .sequence = command.sequence,
            .generated_monotonic_ns = command.generated_monotonic_ns,
            .start_monotonic_ns = command.start_monotonic_ns,
            .valid_until_monotonic_ns = command.valid_until_monotonic_ns,
            .payload_mass_kg = command.payload_mass_kg,
            .trajectory = built.trajectory,
            .reference_generation = reference_generation_,
        };
        has_pending_command_ = true;
        last_submitted_sequence_.store(command.sequence, std::memory_order_release);
        startup_motion_.store(true, std::memory_order_release);
        std::cout << "Startup: gripper_open=" << config_.open_gripper_on_startup
                  << " arm_offset_rad=" << (config_.offset_arm_on_startup ? 0.2 : 0.0)
                  << " target=";
        for (const double position : command.position[command.num_samples - 1])
            std::cout << position << ' ';
        std::cout << std::endl;
    }
    publishReference();
    feedback_ready_.store(true, std::memory_order_release);
    mirrorSafetyState();
    return true;
}

void Controller::disarm() noexcept {
    feedback_ready_.store(false, std::memory_order_release);
    if (robot_io_ && robot_io_->armed()) {
        robot_io_->disarm();
    }
}

KinematicState Controller::predictedStart(
    const ReferenceSnapshot& reference,
    std::uint64_t start_ns,
    std::uint64_t now_ns) const noexcept {
    if (reference.has_trajectory) {
        auto predicted = reference.retimed ? reference.retimed_trajectory.evaluateAt(start_ns)
                                          : reference.trajectory.evaluateAt(start_ns);
        if (reference.gripper_contact_limited) {
            predicted.position[kDof - 1] = reference.hold_position[kDof - 1];
            predicted.velocity[kDof - 1] = 0.0;
            predicted.acceleration[kDof - 1] = 0.0;
        }
        return predicted;
    }
    KinematicState result{.position = reference.hold_position};
    if (!reference.freedrive) return result;
    const JointSample& sample = reference.measured;
    result.position = sample.position;
    result.velocity = sample.velocity;
    const double lead_s = start_ns > now_ns
        ? static_cast<double>(start_ns - now_ns) / static_cast<double>(kNanosecondsPerSecond)
        : 0.0;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        result.position[joint] += result.velocity[joint] * lead_s;
    }
    result.position[kDof - 1] = reference.hold_position[kDof - 1];
    result.velocity[kDof - 1] = 0.0;
    return result;
}

void Controller::publishReference() noexcept {
    // Validation and feedback must agree on the effective gripper command.
    // Keep hold_position_ unchanged: it is the requested target used by the
    // contact limiter, not the contact-limited output sent to the motor.
    auto effective_hold = hold_position_;
    const bool contact_limited = have_last_motor_command_ && gripper_contact_limiter_.limited();
    if (contact_limited) effective_hold[kDof - 1] = last_motor_command_.position[kDof - 1];
    latest_reference_.store(ReferenceSnapshot{
        .trajectory = active_command_.trajectory,
        .measured = last_sample_,
        .hold_position = effective_hold,
        .generation = reference_generation_,
        .has_trajectory = has_active_command_ && active_mode_ != ControlMode::kFreedrive,
        .freedrive = safety_.state() == ControllerState::kFreedrive,
        .transitioning = mode_transition_.active,
        .gripper_contact_limited = contact_limited,
        .retimed = active_command_.retimed,
        .retimed_trajectory = active_command_.retimed_trajectory,
    });
}

bool Controller::requestFaultReset(
    std::uint64_t sequence, std::uint64_t generated_ns,
    std::uint64_t received_ns, std::string& error) {
    if (state() != ControllerState::kProtectiveStop) {
        error = "reset requires a protective stop; hard faults require restart";
        return false;
    }
    if (sequence == 0 || sequence <= last_submitted_sequence_.load(std::memory_order_acquire) ||
        generated_ns > received_ns || received_ns - generated_ns >
            static_cast<std::uint64_t>(config_.max_command_age_s * kNanosecondsPerSecond)) {
        error = "reset sequence or timestamp is stale or invalid";
        return false;
    }
    PreparedCommand reset;
    reset.reset_fault = true;
    reset.sequence = sequence;
    reset.generated_monotonic_ns = generated_ns;
    if (!command_queue_.push(reset)) {
        error = "controller command queue is full";
        return false;
    }
    last_submitted_sequence_.store(sequence, std::memory_order_release);
    return true;  // Success is acknowledged only when applied on the control thread.
}

bool Controller::submitCommand(
    const CubicBSplineCommandV2& command,
    std::uint64_t received_monotonic_ns,
    std::string& error) {
    if (startup_motion_.load(std::memory_order_acquire) &&
        command.control_mode != ControlMode::kStop) {
        error = "wait for startup motion to finish";
        return false;
    }
    if (!feedback_ready_.load(std::memory_order_acquire)) {
        error = "no robot feedback is available yet";
        return false;
    }
    const ControllerState current_state = state_.load(std::memory_order_acquire);
    if (current_state == ControllerState::kFault ||
        current_state == ControllerState::kProtectiveStop) {
        error = "controller safety stop: explicitly reset protective stop; restart for hard fault";
        return false;
    }
    if (command.abi_version != kAbiVersion || command.num_joints != kDof) {
        error = "ABI version or joint count mismatch";
        return false;
    }
    if (!recognizedMode(command.control_mode)) {
        error = "unknown control mode";
        return false;
    }
    const std::uint64_t previous = last_submitted_sequence_.load(std::memory_order_acquire);
    if (command.sequence == 0 || command.sequence <= previous) {
        error = "command sequence is not strictly increasing";
        return false;
    }
    if (command.generated_monotonic_ns > received_monotonic_ns ||
        received_monotonic_ns - command.generated_monotonic_ns >
            static_cast<std::uint64_t>(config_.max_command_age_s * kNanosecondsPerSecond)) {
        error = "command is stale or generated in the future";
        return false;
    }
    if (command.valid_until_monotonic_ns <= received_monotonic_ns) {
        error = "command validity has expired";
        return false;
    }
    if (command.start_monotonic_ns > command.valid_until_monotonic_ns) {
        error = "command starts after its validity interval";
        return false;
    }
    if (received_monotonic_ns > command.start_monotonic_ns &&
        static_cast<double>(received_monotonic_ns - command.start_monotonic_ns) /
                static_cast<double>(kNanosecondsPerSecond) >
            config_.late_command_tolerance_s) {
        error = "command start time is already too late";
        return false;
    }

    ReferenceSnapshot reference;
    if (!latest_reference_.load(reference)) {
        error = "no reference snapshot is available";
        return false;
    }
    if (reference.transitioning && command.control_mode == ControlMode::kTrackCubic) {
        error = "wait for the mode transition to complete before tracking";
        return false;
    }
    PreparedCommand prepared{
        .mode = command.control_mode,
        .sequence = command.sequence,
        .generated_monotonic_ns = command.generated_monotonic_ns,
        .start_monotonic_ns = command.start_monotonic_ns,
        .valid_until_monotonic_ns = command.valid_until_monotonic_ns,
        .payload_mass_kg = command.payload_mass_kg,
        .trajectory = {},
        .reference_generation = reference.generation,
        .starts_from_freedrive = reference.freedrive,
    };

    if (command.control_mode == ControlMode::kTrackCubic) {
        const std::uint64_t minimum_start = received_monotonic_ns +
            static_cast<std::uint64_t>(config_.minimum_command_lead_s * kNanosecondsPerSecond);
        if (command.start_monotonic_ns < minimum_start) {
            error = "tracking command does not provide the minimum conversion lead time";
            return false;
        }
        TrajectoryBuildResult result = trajectory_builder_.build(
            command, predictedStart(reference, command.start_monotonic_ns, received_monotonic_ns));
        if (!result.ok) {
            error = std::move(result.message);
            return false;
        }
        prepared.trajectory = result.trajectory;
        // Only an entirely unchanged command can be acknowledged early. An
        // endpoint match must never skip an out-and-back trajectory.
        prepared.stationary_target = !reference.has_trajectory && !reference.freedrive;
        for (std::size_t point = 0; point < command.num_control_points; ++point) {
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                prepared.stationary_target &= std::abs(
                    command.control_points[point][joint] - reference.hold_position[joint]) <= 1e-9;
            }
        }
    } else {
        if (command.num_control_points != 0 || command.knot_dt_s != 0.0 ||
            command.speed_scale != 0.0) {
            error = "freedrive and stop require canonical empty trajectory fields";
            return false;
        }
        if (!std::isfinite(command.payload_mass_kg) ||
            command.payload_mass_kg < config_.payload_min_kg ||
            command.payload_mass_kg > config_.payload_max_kg) {
            error = "payload mass is outside configured bounds";
            return false;
        }
        if (command.control_mode == ControlMode::kStop) {
            TrajectoryBuildResult result = trajectory_builder_.makeStop(
                command.sequence,
                command.start_monotonic_ns,
                predictedStart(reference, command.start_monotonic_ns, received_monotonic_ns));
            if (!result.ok) {
                error = std::move(result.message);
                return false;
            }
            if (result.trajectory.valid_until_monotonic_ns > command.valid_until_monotonic_ns) {
                error = "stop does not fit command validity interval";
                return false;
            }
            prepared.trajectory = result.trajectory;
            prepared.trajectory.valid_until_monotonic_ns = command.valid_until_monotonic_ns;
        }
    }

    prepared.speed_scale = command.speed_scale;
    if (!command_queue_.push(prepared)) {
        error = "command queue is full";
        return false;
    }
    last_submitted_sequence_.store(command.sequence, std::memory_order_release);
    return true;
}

bool Controller::submitCommand(
    const SampledTrajectoryCommandV2& command,
    std::uint64_t received_monotonic_ns,
    std::string& error) {
    if (startup_motion_.load(std::memory_order_acquire)) {
        error = "wait for startup motion to finish";
        return false;
    }
    if (!feedback_ready_.load(std::memory_order_acquire)) {
        error = "no robot feedback is available yet";
        return false;
    }
    const ControllerState current_state = state_.load(std::memory_order_acquire);
    if (current_state == ControllerState::kFault ||
        current_state == ControllerState::kProtectiveStop) {
        error = "controller safety stop: explicitly reset protective stop; restart for hard fault";
        return false;
    }
    if (current_state != ControllerState::kHolding &&
        current_state != ControllerState::kTracking) {
        error = "sampled trajectories require Holding or Tracking";
        return false;
    }
    if (command.abi_version != kAbiVersion || command.num_joints != kDof) {
        error = "ABI version or joint count mismatch";
        return false;
    }
    if (command.control_mode != ControlMode::kTrackCubic) {
        error = "sampled trajectory requires tracking mode";
        return false;
    }
    const std::uint64_t previous = last_submitted_sequence_.load(std::memory_order_acquire);
    if (command.sequence == 0 || command.sequence <= previous) {
        error = "command sequence is not strictly increasing";
        return false;
    }
    if (command.generated_monotonic_ns > received_monotonic_ns ||
        received_monotonic_ns - command.generated_monotonic_ns >
            static_cast<std::uint64_t>(config_.max_command_age_s * kNanosecondsPerSecond)) {
        error = "command is stale or generated in the future";
        return false;
    }
    if (command.valid_until_monotonic_ns <= received_monotonic_ns) {
        error = "command validity has expired";
        return false;
    }
    const std::uint64_t minimum_start = received_monotonic_ns +
        static_cast<std::uint64_t>(config_.minimum_command_lead_s * kNanosecondsPerSecond);
    if (command.start_monotonic_ns < minimum_start ||
        command.start_monotonic_ns > command.valid_until_monotonic_ns) {
        error = "sampled trajectory has an invalid start time";
        return false;
    }

    ReferenceSnapshot reference;
    if (!latest_reference_.load(reference)) {
        error = "no reference snapshot is available";
        return false;
    }
    if (reference.transitioning) {
        error = "wait for the mode transition to complete before tracking";
        return false;
    }
    TrajectoryBuildResult result = trajectory_builder_.build(
        command, predictedStart(reference, command.start_monotonic_ns, received_monotonic_ns));
    if (!result.ok) {
        error = std::move(result.message);
        return false;
    }
    PreparedCommand prepared{
        .mode = command.control_mode,
        .sequence = command.sequence,
        .generated_monotonic_ns = command.generated_monotonic_ns,
        .start_monotonic_ns = command.start_monotonic_ns,
        .valid_until_monotonic_ns = command.valid_until_monotonic_ns,
        .payload_mass_kg = command.payload_mass_kg,
        .trajectory = result.trajectory,
        .reference_generation = reference.generation,
        .starts_from_freedrive = false,
        .speed_scale = command.speed_scale,
    };
    if (!command_queue_.push(prepared)) {
        error = "command queue is full";
        return false;
    }
    last_submitted_sequence_.store(command.sequence, std::memory_order_release);
    return true;
}

bool Controller::submitCommand(const RetimedSplineCommandV2& command,
                               std::uint64_t received_ns, std::string& error) {
    if (startup_motion_.load(std::memory_order_acquire) ||
        !feedback_ready_.load(std::memory_order_acquire) || state() != ControllerState::kHolding) {
        error = "retimed spline requires Holding with feedback and completed startup";
        return false;
    }
    if (command.sequence == 0 || command.sequence <= last_submitted_sequence_.load(std::memory_order_acquire) ||
        command.generated_monotonic_ns > received_ns || received_ns-command.generated_monotonic_ns >
            static_cast<std::uint64_t>(config_.max_command_age_s*kNanosecondsPerSecond) ||
        command.start_monotonic_ns < received_ns+
            static_cast<std::uint64_t>(config_.minimum_command_lead_s*kNanosecondsPerSecond) ||
        command.valid_until_monotonic_ns <= command.start_monotonic_ns) {
        error = "retimed spline sequence or timestamps are invalid";
        return false;
    }
    ReferenceSnapshot reference;
    if (!latest_reference_.load(reference) || reference.has_trajectory || reference.freedrive || reference.transitioning) {
        error = "retimed spline requires a settled Holding reference";
        return false;
    }
    const auto result = buildRetimedSpline(command, KinematicState{.position = reference.hold_position}, config_);
    if (!result.ok) { error = result.message; return false; }
    PreparedCommand prepared;
    prepared.sequence = command.sequence;
    prepared.generated_monotonic_ns = command.generated_monotonic_ns;
    prepared.start_monotonic_ns = command.start_monotonic_ns;
    prepared.valid_until_monotonic_ns = command.valid_until_monotonic_ns;
    prepared.payload_mass_kg = command.payload_mass_kg;
    prepared.speed_scale = command.speed_scale;
    prepared.reference_generation = reference.generation;
    prepared.retimed = true;
    prepared.retimed_trajectory = result.trajectory;
    if (!command_queue_.push(prepared)) { error = "controller command queue is full"; return false; }
    last_submitted_sequence_.store(command.sequence,std::memory_order_release);
    return true;
}

void Controller::activate(
    const PreparedCommand& command,
    const JointSample& sample,
    std::uint64_t now_ns) noexcept {
    if (startup_motion_.load(std::memory_order_acquire)) {
        startup_motion_started_.store(true, std::memory_order_release);
    }
    if (!safety_.activate(safetyMode(command.mode))) {
        mirrorSafetyState();
        return;
    }
    beginModeTransition(command.mode, now_ns);
    active_command_ = command;
    ++reference_generation_;
    has_active_command_ = true;
    requested_payload_mass_kg_ = command.payload_mass_kg;
    active_mode_ = command.mode;
    if (command.mode == ControlMode::kFreedrive) {
        hold_position_ = sample.position;
    }
    mirrorSafetyState();
}

void Controller::beginModeTransition(
    ControlMode target_mode,
    std::uint64_t now_ns) noexcept {
    const ControlMode previous_mode = active_mode_;
    const bool changes_freedrive =
        (previous_mode == ControlMode::kFreedrive) !=
        (target_mode == ControlMode::kFreedrive);
    if (!changes_freedrive || !have_last_motor_command_ ||
        config_.mode_transition_s <= 0.0) {
        if (changes_freedrive) {
            mode_transition_.active = false;
        }
        return;
    }
    mode_transition_.start_command = last_motor_command_;
    mode_transition_.start_monotonic_ns = now_ns;
    mode_transition_.duration_ns = static_cast<std::uint64_t>(
        config_.mode_transition_s * static_cast<double>(kNanosecondsPerSecond));
    mode_transition_.active = mode_transition_.duration_ns > 0;
    // The freedrive-to-tracking bridge already supplies position smoothing;
    // only ramp gains/feedforward, without modifying its validated q(t).
    mode_transition_.blend_position = target_mode == ControlMode::kFreedrive;
}

void Controller::applyModeTransition(
    robot_control::ImpedanceCommand<kDof>& command,
    std::uint64_t now_ns) noexcept {
    if (!mode_transition_.active) {
        return;
    }
    const std::uint64_t elapsed_ns = now_ns > mode_transition_.start_monotonic_ns
        ? now_ns - mode_transition_.start_monotonic_ns
        : 0;
    const double phase = std::clamp(
        static_cast<double>(elapsed_ns) /
            static_cast<double>(mode_transition_.duration_ns),
        0.0,
        1.0);
    const double phase2 = phase * phase;
    const double phase3 = phase2 * phase;
    const double blend = phase3 * (10.0 + phase * (-15.0 + 6.0 * phase));
    const double start_weight = 1.0 - blend;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        if (mode_transition_.blend_position) {
            command.position[joint] =
                start_weight * mode_transition_.start_command.position[joint] +
                blend * command.position[joint];
            command.velocity[joint] =
                start_weight * mode_transition_.start_command.velocity[joint] +
                blend * command.velocity[joint];
        }
        command.feedforward[joint] =
            start_weight * mode_transition_.start_command.feedforward[joint] +
            blend * command.feedforward[joint];
        command.kp[joint] =
            start_weight * mode_transition_.start_command.kp[joint] +
            blend * command.kp[joint];
        command.kd[joint] =
            start_weight * mode_transition_.start_command.kd[joint] +
            blend * command.kd[joint];
    }
    if (phase >= 1.0) {
        mode_transition_.active = false;
    }
}

void Controller::beginControlledStop(
    const JointSample& sample,
    std::uint64_t now_ns) noexcept {
    if (has_active_command_ && active_command_.mode == ControlMode::kStop) {
        return;
    }
    beginModeTransition(ControlMode::kStop, now_ns);
    KinematicState start{
        .position = sample.position,
        .velocity = sample.velocity,
        .acceleration = {},
    };
    QuinticTrajectory stop;
    if (!trajectory_builder_.makeStopRealtime(
            active_command_.sequence, now_ns, start, stop)) {
        static_cast<void>(safety_.dynamicsFailure());
        mirrorSafetyState();
        disarm();
        return;
    }
    active_command_.mode = ControlMode::kStop;
    ++reference_generation_;
    active_command_.start_monotonic_ns = now_ns;
    active_command_.valid_until_monotonic_ns = stop.valid_until_monotonic_ns;
    active_command_.trajectory = stop;
    active_command_.retimed = false;
    has_active_command_ = true;
    active_mode_ = ControlMode::kStop;
}

void Controller::applySafetyAction(
    robot_control::SafetyAction action,
    const JointSample& sample,
    std::uint64_t now_ns) noexcept {
    if (action == robot_control::SafetyAction::kBeginControlledStop) {
        beginControlledStop(sample, now_ns);
    } else if (action == robot_control::SafetyAction::kDisableActuators) {
        disarm();
    }
    mirrorSafetyState();
}

void Controller::mirrorSafetyState() noexcept {
    state_.store(safety_.state(), std::memory_order_release);
    fault_.store(safety_.fault(), std::memory_order_release);
    if (safety_.mode() == robot_control::ControlMode::kStop) {
        active_mode_ = ControlMode::kStop;
    }
}

bool Controller::readFeedback(TickFeedback& feedback, std::uint64_t now_ns) noexcept {
    if (!robot_io_->read(feedback.motor)) {
        const RobotIoFault io_fault = robot_io_->fault();
        if (io_fault == RobotIoFault::kFeedbackTimeout) {
            applySafetyAction(
                safety_.feedbackMissed(ioFaultCode(io_fault)), last_sample_, now_ns);
        } else {
            applySafetyAction(
                safety_.ioFailure(ioFaultCode(io_fault)), last_sample_, now_ns);
        }
        publishState(last_sample_, now_ns);
        return false;
    }
    safety_.feedbackReceived();
    const JointSample& motor_sample = feedback.motor;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        feedback.safety_velocity[joint] = velocity_safety_[joint].update(
            motor_sample.position[joint],
            motor_sample.has_reported_velocity
                ? motor_sample.reported_velocity[joint] : motor_sample.velocity[joint],
            motor_sample.feedback_monotonic_ns[joint] != 0
                ? motor_sample.feedback_monotonic_ns[joint] : now_ns,
            config_.executionVelocityLimit(joint), config_.hardVelocityLimit(joint));
    }
    feedback.control = motor_sample;
    feedback.control.monotonic_ns = now_ns;
    feedback.control.velocity = velocity_filter_.update(motor_sample.velocity);
    last_sample_ = feedback.control;

    if (!feedback_ready_.exchange(true, std::memory_order_acq_rel)) {
        hold_position_ = feedback.control.position;
        mirrorSafetyState();
    }
    return true;
}

bool Controller::resetFaultRealtime(
    const PreparedCommand& command, const TickFeedback& feedback, std::uint64_t now_ns) noexcept {
    // One-shot request: never leave a reset waiting to fire later by itself.
    if (safety_.state() != ControllerState::kProtectiveStop || !robot_io_->armed() ||
        robot_io_->fault() != RobotIoFault::kNone || shutdown_requested_.load() ||
        command.generated_monotonic_ns > now_ns || now_ns - command.generated_monotonic_ns >
            static_cast<std::uint64_t>(config_.max_command_age_s * kNanosecondsPerSecond) ||
        reset_stationary_since_ns_ == 0 || now_ns - reset_stationary_since_ns_ < 100'000'000ULL ||
        (has_active_command_ && now_ns < active_command_.start_monotonic_ns +
            static_cast<std::uint64_t>(active_command_.durationS() * kNanosecondsPerSecond))) {
        return false;
    }
    // Stationarity/finite feedback/soft limits are checked every tick below.
    // Keep payload and gravity compensation intact; no arm(), startup or motor disable.
    hold_position_ = feedback.motor.position;
    has_active_command_ = false;
    has_pending_command_ = false;
    pending_command_ = {};
    active_command_ = {};
    active_command_.sequence = command.sequence;
    active_command_.generated_monotonic_ns = command.generated_monotonic_ns;
    active_mode_ = ControlMode::kTrackCubic;
    startup_motion_.store(false, std::memory_order_release);
    mode_transition_ = {};
    gripper_contact_limiter_.reset();
    ++reference_generation_;
    safety_.reset();
    safety_.feedbackReceived();
    mirrorSafetyState();
    return true;
}

void Controller::processPendingCommand(
    const TickFeedback& feedback, std::uint64_t now_ns) noexcept {
    PreparedCommand received;
    while (command_queue_.pop(received)) {
        pending_command_ = received;
        has_pending_command_ = true;
    }
    if (has_pending_command_ && pending_command_.reset_fault) {
        const auto reset = pending_command_;
        has_pending_command_ = false;
        static_cast<void>(resetFaultRealtime(reset, feedback, now_ns));
        return;
    }
    // Never activate a pre-stop queued command while the safety latch is set.
    if (safety_.state() == ControllerState::kProtectiveStop ||
        safety_.state() == ControllerState::kFault) {
        has_pending_command_ = false;
        return;
    }
    // Recheck on the control thread using fresh feedback, not the admission
    // snapshot. Preserve the holding reference and normal payload ramp.
    if (has_pending_command_ && pending_command_.stationary_target &&
        pending_command_.reference_generation == reference_generation_ &&
        now_ns < pending_command_.valid_until_monotonic_ns &&
        (now_ns <= pending_command_.start_monotonic_ns ||
         static_cast<double>(now_ns - pending_command_.start_monotonic_ns) /
             kNanosecondsPerSecond <= config_.late_command_tolerance_s) &&
        safety_.state() == ControllerState::kHolding && !has_active_command_ &&
        !mode_transition_.active) {
        const auto target = pending_command_.trajectory.evaluateAt(
            pending_command_.start_monotonic_ns).position;
        bool reached = true;
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            reached &= std::abs(target[joint] - hold_position_[joint]) <= 1e-9;
            reached &= std::abs(feedback.motor.velocity[joint]) <=
                (joint < kArmDof ? 0.02 : 0.002);
        }
        reached &= std::abs(feedback.control.position[kDof - 1] - target[kDof - 1]) <= 0.001;
        if (reached) {
            activate(pending_command_, feedback.control, now_ns);
            has_active_command_ = false;
            safety_.trajectoryComplete();
            mirrorSafetyState();
            has_pending_command_ = false;
            return;
        }
    }
    if (has_pending_command_ && now_ns >= pending_command_.start_monotonic_ns) {
        const bool too_late = now_ns > pending_command_.start_monotonic_ns &&
            static_cast<double>(now_ns - pending_command_.start_monotonic_ns) /
                    static_cast<double>(kNanosecondsPerSecond) >
                config_.late_command_tolerance_s;
        bool invalid_reference = pending_command_.mode != ControlMode::kFreedrive &&
            pending_command_.reference_generation != reference_generation_;
        if (pending_command_.retimed) {
            invalid_reference |= safety_.state() != ControllerState::kHolding ||
                has_active_command_ || mode_transition_.active || now_ns >= pending_command_.valid_until_monotonic_ns;
            const auto start = pending_command_.evaluateAt(pending_command_.start_monotonic_ns);
            for (std::size_t j = 0; j < kArmDof; ++j) {
                invalid_reference |= std::abs(start.position[j]-hold_position_[j]) > 2e-6 ||
                    std::abs(feedback.motor.position[j]-start.position[j]) > config_.limits[j].max_start_position_error ||
                    std::abs(feedback.motor.velocity[j]) > config_.limits[j].max_start_velocity_error;
            }
            const double effective_gripper = have_last_motor_command_ && gripper_contact_limiter_.limited()
                ? last_motor_command_.position[kDof-1] : hold_position_[kDof-1];
            invalid_reference |= std::abs(start.position[kDof-1]-effective_gripper) > 1e-6;
        }
        if (!too_late && !invalid_reference && pending_command_.starts_from_freedrive &&
            pending_command_.mode != ControlMode::kFreedrive) {
            KinematicState start{
                .position = feedback.control.position,
                .velocity = feedback.motor.velocity,
            };
            start.position[kDof - 1] = hold_position_[kDof - 1];
            start.velocity[kDof - 1] = 0.0;
            invalid_reference = !trajectory_builder_.rebaseStartRealtime(
                pending_command_.trajectory, now_ns, start);
        }
        if (!too_late && !invalid_reference) {
            activate(pending_command_, feedback.control, now_ns);
        }
        // A stale pending command is a client/transport scheduling failure, not
        // a robot safety fault. Drop it and keep executing the current safe
        // reference; the client will observe that it was never applied.
        has_pending_command_ = false;
    }
}

KinematicState Controller::evaluateReference(
    const JointSample& control_sample, ControllerState current_state,
    std::uint64_t now_ns) noexcept {
    KinematicState desired{
        .position = hold_position_,
        .velocity = {},
        .acceleration = {},
    };
    if (has_active_command_ &&
        (current_state == ControllerState::kTracking ||
         current_state == ControllerState::kStopping ||
         current_state == ControllerState::kProtectiveStop)) {
        desired = active_command_.evaluateAt(now_ns);
        const std::uint64_t end_ns = active_command_.start_monotonic_ns +
            static_cast<std::uint64_t>(
                active_command_.durationS() * kNanosecondsPerSecond);
        if (now_ns >= end_ns) {
            hold_position_ = desired.position;
            has_active_command_ = false;
            startup_motion_.store(false, std::memory_order_release);
            safety_.trajectoryComplete();
            mirrorSafetyState();
        }
    } else if (current_state == ControllerState::kFreedrive) {
        desired.position = control_sample.position;
        desired.position[kDof - 1] = hold_position_[kDof - 1];
    }

    constexpr std::size_t gripper_joint = kDof - 1;
    desired.position[gripper_joint] = gripper_contact_limiter_.apply(
        desired.position[gripper_joint],
        control_sample.position[gripper_joint],
        control_sample.effort[gripper_joint]);
    if (gripper_contact_limiter_.limited()) {
        desired.velocity[gripper_joint] = 0.0;
        desired.acceleration[gripper_joint] = 0.0;
    }
    return desired;
}

bool Controller::computeMotorCommand(
    const JointSample& control_sample, const KinematicState& desired,
    ControllerState current_state, std::uint64_t now_ns,
    JointCommand& motor_command) noexcept {
    const robot_control::ImpedanceInput<kDof> input{
        .measured_position = control_sample.position,
        .measured_velocity = control_sample.velocity,
        .desired_position = desired.position,
        // Match official i2rt position tracking: the spline schedules q_d,
        // while the motor's MIT damping term uses a zero velocity target.
        .desired_velocity = {},
        .desired_acceleration = desired.acceleration,
        .requested_payload_mass_kg = requested_payload_mass_kg_,
        .mode = current_state == ControllerState::kFreedrive
            ? robot_control::ImpedanceMode::kFreedrive
            : robot_control::ImpedanceMode::kTracking,
    };
    robot_control::ImpedanceOutput<kDof> output;
    if (!impedance_.step(input, output)) {
        return false;
    }
    applyModeTransition(output.command, now_ns);
    motor_command = {
        .position = output.command.position,
        .velocity = output.command.velocity,
        .feedforward = output.command.feedforward,
        .kp = output.command.kp,
        .kd = output.command.kd,
    };
    return true;
}

bool Controller::step(std::uint64_t now_ns) noexcept {
    TickFeedback feedback;
    if (!readFeedback(feedback, now_ns)) {
        reset_stationary_since_ns_ = 0;
        return false;
    }
    bool reset_ready = safety_.state() == ControllerState::kProtectiveStop;
    if (reset_stationary_since_ns_ == 0) {
        reset_position_min_ = reset_position_max_ = feedback.motor.position;
    }
    for (std::size_t j = 0; j < kDof; ++j) {
        const auto& sample = feedback.motor;
        // Judge settling from encoder positions, not noisy velocity estimates.
        // Bound the full position range, so slow cumulative drift also resets it.
        const double position_tolerance = j < kArmDof ? 0.001 : 0.0001;
        reset_position_min_[j] = std::min(reset_position_min_[j], sample.position[j]);
        reset_position_max_[j] = std::max(reset_position_max_[j], sample.position[j]);
        reset_ready &= sample.motor_error[j] == 0 &&
            (!sample.has_reported_velocity ||
             std::isfinite(sample.reported_velocity[j])) &&
            std::isfinite(sample.position[j]) && std::isfinite(sample.effort[j]) &&
            std::isfinite(sample.velocity[j]) && std::isfinite(feedback.safety_velocity[j]) &&
            sample.position[j] >= config_.limits[j].soft_min &&
            sample.position[j] <= config_.limits[j].soft_max &&
            reset_position_max_[j] - reset_position_min_[j] <= position_tolerance;
    }
    if (!reset_ready) reset_stationary_since_ns_ = 0;
    else if (reset_stationary_since_ns_ == 0) reset_stationary_since_ns_ = now_ns;
    const JointSample& control_sample = feedback.control;
    processPendingCommand(feedback, now_ns);
    ControllerState current_state = safety_.state();
    KinematicState desired = evaluateReference(control_sample, current_state, now_ns);

    // Sensor/reference safety runs before constructing the motor command.
    robot_control::SafetyTick<kDof> safety_tick{
        .measured_position = control_sample.position,
        .measured_velocity = feedback.safety_velocity,
        .measured_effort = control_sample.effort,
        .desired_position = desired.position,
        .predicted_effort = {},
        .hardware_error = control_sample.motor_error,
        .command_expired = has_active_command_ &&
            now_ns > active_command_.valid_until_monotonic_ns,
        .check_following_error = current_state == ControllerState::kTracking,
        .check_effort_residual = false,
    };
    const auto state_before_safety = safety_.state();
    const robot_control::SafetyAction safety_action = safety_.evaluate(safety_tick);
    if (safety_.fault() == FaultCode::kExcessVelocity && safety_.state() != state_before_safety) {
        VelocityFaultDiagnostic event;
        event.timestamp_ns = now_ns;
        event.command_sequence = active_command_.sequence;
        event.speed_scale = active_command_.speed_scale;
        event.hard = safety_action == robot_control::SafetyAction::kDisableActuators;
        event.position = control_sample.position;
        event.reported_velocity = feedback.motor.has_reported_velocity
            ? feedback.motor.reported_velocity : feedback.motor.velocity;
        event.checked_velocity = feedback.safety_velocity;
        event.desired_position = desired.position;
        event.desired_velocity = desired.velocity;
        static_cast<void>(velocity_faults_.push(event));
    }
    JointSample stopping_sample = control_sample;
    if (safety_.fault() == FaultCode::kExcessVelocity)
        stopping_sample.velocity = feedback.safety_velocity;
    applySafetyAction(safety_action, stopping_sample, now_ns);
    if (safety_action == robot_control::SafetyAction::kDisableActuators) {
        publishState(control_sample, now_ns);
        return false;
    }
    if (safety_action == robot_control::SafetyAction::kBeginControlledStop &&
        has_active_command_) {
        desired = active_command_.evaluateAt(now_ns);
        current_state = safety_.state();
    }

    JointCommand motor_command;
    if (!computeMotorCommand(control_sample, desired, current_state, now_ns, motor_command)) {
        applySafetyAction(safety_.dynamicsFailure(), control_sample, now_ns);
        publishState(control_sample, now_ns);
        return false;
    }
    // Saturate the complete command using raw feedback and backend packing.
    // Normal torque saturation is not a fault; the final safety check still
    // rejects nonfinite or unbounded results before anything reaches the bus.
    JointVector effort_limits{};
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        effort_limits[joint] = config_.limits[joint].max_effort;
    }
    const JointVector command_effort =
        limitCommandEffort(*robot_io_, feedback.motor, effort_limits, motor_command);

    // Command safety runs after all command transformations and before write.
    safety_tick.predicted_effort = command_effort;
    safety_tick.command_expired = false;
    safety_tick.check_following_error = false;
    safety_tick.check_command_effort = true;
    safety_tick.check_effort_residual =
        safety_.state() != ControllerState::kFreedrive &&
        impedance_.feedforwardRampComplete();
    const robot_control::SafetyAction command_action = safety_.evaluate(safety_tick);
    applySafetyAction(command_action, control_sample, now_ns);
    if (command_action != robot_control::SafetyAction::kContinue) {
        // Suppress this command. A controlled stop, if requested, starts next tick.
        publishState(control_sample, now_ns);
        return false;
    }
    const std::uint64_t deadline_ns = now_ns +
        static_cast<std::uint64_t>(config_.control_period_s * kNanosecondsPerSecond);
    if (!robot_io_->write(motor_command, deadline_ns)) {
        const RobotIoFault io_fault = robot_io_->fault();
        const robot_control::SafetyAction io_action =
            io_fault == RobotIoFault::kFeedbackTimeout
            ? safety_.feedbackMissed(ioFaultCode(io_fault))
            : safety_.ioFailure(ioFaultCode(io_fault));
        applySafetyAction(io_action, control_sample, now_ns);
        publishState(control_sample, now_ns);
        return false;
    }
    last_motor_command_ = motor_command;
    last_command_effort_ = command_effort;
    have_last_motor_command_ = true;
    publishState(control_sample, now_ns);
    return true;
}

void Controller::publishState(const JointSample& sample, std::uint64_t now_ns) noexcept {
    publishReference();
    JointStateV2 message;
    message.sequence = ++state_sequence_;
    message.sample_monotonic_ns = sample.monotonic_ns;
    message.accepted_command_sequence =
        last_submitted_sequence_.load(std::memory_order_acquire);
    message.applied_command_sequence = active_command_.sequence;
    for (std::size_t joint = 0; joint < kDof; ++joint) {
        message.position[joint] = sample.position[joint];
        message.velocity[joint] = sample.velocity[joint];
        message.effort[joint] = sample.effort[joint];
        message.command_position[joint] = last_motor_command_.position[joint];
        message.command_velocity[joint] = last_motor_command_.velocity[joint];
        message.command_effort[joint] = last_command_effort_[joint];
    }
    message.controller_state = state_.load(std::memory_order_acquire);
    message.active_control_mode = active_mode_;
    message.fault_code = fault_.load(std::memory_order_acquire);
    message.reserved = robot_io_->diagnostics().disable_unconfirmed_mask;
    message.command_age_ns = active_command_.generated_monotonic_ns == 0 ||
            now_ns < active_command_.generated_monotonic_ns
        ? 0
        : now_ns - active_command_.generated_monotonic_ns;
    static_cast<void>(state_queue_.push(message));
}

bool Controller::configureRealtime(bool strict) noexcept {
    bool success = true;
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        std::cerr << "mlockall failed: " << std::strerror(errno) << '\n';
        success = false;
    }
    if (config_.realtime_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(config_.realtime_cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0) {
            std::cerr << "sched_setaffinity failed: " << std::strerror(errno) << '\n';
            success = false;
        }
    }
    sched_param parameter{.sched_priority = config_.realtime_priority};
    if (sched_setscheduler(0, SCHED_FIFO, &parameter) != 0) {
        std::cerr << "sched_setscheduler failed: " << std::strerror(errno) << '\n';
        success = false;
    }
    return success || !strict;
}

bool Controller::prepareRealtime(bool strict) noexcept {
    if (realtime_prepared_) {
        return true;
    }
    if (!configureRealtime(strict)) {
        return false;
    }
    realtime_prepared_ = true;
    return true;
}

int Controller::run(bool strict_realtime) {
    if (!robot_io_->armed()) {
        std::cerr << "controller must be armed before run()\n";
        return 2;
    }
    if (!prepareRealtime(strict_realtime)) {
        return 3;
    }

    std::array<std::byte, 64 * 1024> prefault{};
    for (std::size_t i = 0; i < prefault.size(); i += 4096) {
        prefault[i] = std::byte{1};
    }

    const std::uint64_t period_ns = static_cast<std::uint64_t>(
        config_.control_period_s * static_cast<double>(kNanosecondsPerSecond));
    std::uint64_t next_ns = monotonicNowNs();
    while (!shutdown_requested_.load(std::memory_order_acquire)) {
        // Exchange immediately after arming: the earliest sequential enable
        // reply has already aged, so waiting another period can make it stale.
        const timespec wakeup = toTimespec(next_ns);
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wakeup, nullptr) == EINTR) {
        }
        const std::uint64_t now_ns = monotonicNowNs();
        const bool missed = now_ns > next_ns + period_ns / 2;
        if (feedback_ready_.load(std::memory_order_acquire)) {
            applySafetyAction(safety_.deadlineResult(missed), last_sample_, now_ns);
        }
        if (safety_.state() == ControllerState::kFault) {
            break;
        }
        static_cast<void>(step(now_ns));
        next_ns += period_ns;
    }
    return safety_.state() == ControllerState::kFault ? 4 : 0;
}

}  // namespace yam
