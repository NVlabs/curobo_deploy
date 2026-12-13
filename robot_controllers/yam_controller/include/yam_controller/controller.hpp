// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "robot_control/impedance.hpp"
#include "robot_control/safety.hpp"
#include "yam_controller/config.hpp"
#include "yam_controller/dynamics.hpp"
#include "yam_controller/gripper_contact_limiter.hpp"
#include "yam_controller/robot_io.hpp"
#include "yam_controller/trajectory.hpp"
#include "yam_controller/retimed_spline.hpp"
#include "yam_controller/types.hpp"
#include "yam_controller/velocity_filter.hpp"

namespace yam {

template <typename T, std::size_t Capacity>
class SpscRing {
    static_assert(Capacity >= 2);

public:
    bool push(const T& value) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) % Capacity;
        if (next == head_.load(std::memory_order_acquire)) {
            return false;
        }
        storage_[tail] = value;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        value = storage_[head];
        head_.store((head + 1) % Capacity, std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::array<T, Capacity> storage_{};
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
};

struct PreparedCommand {
    bool reset_fault{false};
    ControlMode mode{ControlMode::kTrackCubic};
    std::uint64_t sequence{0};
    std::uint64_t generated_monotonic_ns{0};
    std::uint64_t start_monotonic_ns{0};
    std::uint64_t valid_until_monotonic_ns{0};
    double payload_mass_kg{0.0};
    QuinticTrajectory trajectory{};
    std::uint64_t reference_generation{0};
    bool starts_from_freedrive{false};
    double speed_scale{1.0};
    bool stationary_target{false};
    bool retimed{false};
    RetimedSplineTrajectory retimed_trajectory{};
    [[nodiscard]] KinematicState evaluateAt(std::uint64_t now_ns) const noexcept {
        return retimed ? retimed_trajectory.evaluateAt(now_ns) : trajectory.evaluateAt(now_ns);
    }
    [[nodiscard]] double durationS() const noexcept {
        return retimed ? retimed_trajectory.durationS() : trajectory.durationS();
    }
};

struct VelocityFaultDiagnostic {
    std::uint64_t timestamp_ns{0}, command_sequence{0};
    double speed_scale{1.0};
    bool hard{false};
    JointVector position{}, reported_velocity{}, checked_velocity{}, desired_position{}, desired_velocity{};
};

struct ReferenceSnapshot {
    QuinticTrajectory trajectory{};
    JointSample measured{};
    JointVector hold_position{};
    std::uint64_t generation{0};
    bool has_trajectory{false};
    bool freedrive{false};
    bool transitioning{false};
    bool gripper_contact_limited{false};
    bool retimed{false};
    RetimedSplineTrajectory retimed_trajectory{};
};

// Single producer/single consumer latest-value exchange. Each side owns a
// private slot; atomic exchange transfers the third slot without locks,
// allocation, retries, or reading an object while the writer modifies it.
template <typename T>
class SpscLatest {
    static_assert(std::atomic<unsigned>::is_always_lock_free);
public:
    void store(const T& value) noexcept {
        slots_[writer_] = value;
        writer_ = middle_.exchange(writer_ | kDirty, std::memory_order_acq_rel) & 3U;
    }
    bool load(T& value) noexcept {
        if ((middle_.load(std::memory_order_acquire) & kDirty) != 0U) {
            reader_ = middle_.exchange(reader_, std::memory_order_acq_rel) & 3U;
            initialized_ = true;
        }
        if (initialized_) value = slots_[reader_];
        return initialized_;
    }
private:
    static constexpr unsigned kDirty = 4;
    std::array<T, 3> slots_{};
    alignas(64) std::atomic<unsigned> middle_{1};
    unsigned writer_{2};
    unsigned reader_{0};
    bool initialized_{false};
};

struct ModeTransition {
    JointCommand start_command{};
    std::uint64_t start_monotonic_ns{0};
    std::uint64_t duration_ns{0};
    bool active{false};
    bool blend_position{true};
};

class Controller {
public:
    static constexpr std::size_t kMaxVelocityFilterWindow = 32;

    Controller(
        ControllerConfig config,
        std::unique_ptr<RobotIo> robot_io,
        std::unique_ptr<DynamicsModel> dynamics);
    ~Controller();

    Controller(const Controller&) = delete;
    Controller& operator=(const Controller&) = delete;

    bool arm(std::string& error);
    void disarm() noexcept;
    bool prepareRealtime(bool strict) noexcept;
    bool configurePayloadAttachment(
        std::string_view parent_link,
        const robot_control::RigidTransform& parent_to_payload,
        const robot_control::InertialProperties& inertia,
        std::string& error);

    bool submitCommand(
        const CubicBSplineCommandV2& command,
        std::uint64_t received_monotonic_ns,
        std::string& error);
    bool submitCommand(
        const SampledTrajectoryCommandV2& command,
        std::uint64_t received_monotonic_ns,
        std::string& error);
    bool requestFaultReset(std::uint64_t sequence, std::uint64_t generated_ns,
                           std::uint64_t received_ns, std::string& error);
    bool submitCommand(const RetimedSplineCommandV2& command,
                       std::uint64_t received_ns, std::string& error);

    bool step(std::uint64_t now_monotonic_ns) noexcept;
    int run(bool strict_realtime);
    void requestShutdown() noexcept { shutdown_requested_.store(true); }

    bool pollState(JointStateV2& state) noexcept { return state_queue_.pop(state); }
    bool pollVelocityFault(VelocityFaultDiagnostic& event) noexcept { return velocity_faults_.pop(event); }

    [[nodiscard]] ControllerState state() const noexcept {
        return state_.load(std::memory_order_acquire);
    }
    [[nodiscard]] FaultCode fault() const noexcept {
        return fault_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool disableConfirmed() const noexcept {
        return !robot_io_ || robot_io_->disableConfirmed();
    }
    [[nodiscard]] std::uint32_t disableUnconfirmedMask() const noexcept {
        return robot_io_ ? robot_io_->diagnostics().disable_unconfirmed_mask : 0;
    }
    // Inspect only after run()/step() has returned, never from the IPC thread.
    [[nodiscard]] RobotIoDiagnostics ioDiagnostics() const noexcept {
        return robot_io_ ? robot_io_->diagnostics() : RobotIoDiagnostics{};
    }
    [[nodiscard]] RobotIoFault ioFault() const noexcept {
        return robot_io_ ? robot_io_->fault() : RobotIoFault::kNone;
    }
    [[nodiscard]] bool startupRetryAllowed() const noexcept {
        return fault() == FaultCode::kTransportTimeout && disableConfirmed() &&
            startup_motion_.load(std::memory_order_acquire) &&
            !startup_motion_started_.load(std::memory_order_acquire) &&
            !shutdown_requested_.load(std::memory_order_acquire) &&
            last_submitted_sequence_.load(std::memory_order_acquire) == 1;
    }

private:
    struct TickFeedback {
        JointSample motor;    // Before the controller's moving average.
        JointSample control;  // Filtered velocity for impedance/friction.
        JointVector safety_velocity{}; // Independent fast overspeed evidence.
    };

    bool readFeedback(TickFeedback& feedback, std::uint64_t now_ns) noexcept;
    void processPendingCommand(const TickFeedback& feedback, std::uint64_t now_ns) noexcept;
    bool resetFaultRealtime(const PreparedCommand& command,
                            const TickFeedback& feedback, std::uint64_t now_ns) noexcept;
    KinematicState evaluateReference(
        const JointSample& control_sample, ControllerState current_state,
        std::uint64_t now_ns) noexcept;
    bool computeMotorCommand(
        const JointSample& control_sample, const KinematicState& desired,
        ControllerState current_state, std::uint64_t now_ns,
        JointCommand& motor_command) noexcept;
    KinematicState predictedStart(const ReferenceSnapshot& reference,
        std::uint64_t start_ns, std::uint64_t now_ns) const noexcept;
    void publishReference() noexcept;
    void publishState(const JointSample& sample, std::uint64_t now_ns) noexcept;
    void activate(
        const PreparedCommand& command,
        const JointSample& sample,
        std::uint64_t now_ns) noexcept;
    void beginControlledStop(const JointSample& sample, std::uint64_t now_ns) noexcept;
    void applySafetyAction(
        robot_control::SafetyAction action,
        const JointSample& sample,
        std::uint64_t now_ns) noexcept;
    void mirrorSafetyState() noexcept;
    void beginModeTransition(ControlMode target_mode, std::uint64_t now_ns) noexcept;
    void applyModeTransition(
        robot_control::ImpedanceCommand<kDof>& command,
        std::uint64_t now_ns) noexcept;
    bool configureRealtime(bool strict) noexcept;

    ControllerConfig config_;
    std::unique_ptr<RobotIo> robot_io_;
    TrajectoryBuilder trajectory_builder_;
    robot_control::SafetySupervisor<kDof> safety_;
    robot_control::JointImpedanceController<kDof> impedance_;
    VelocityFilter<kMaxVelocityFilterWindow> velocity_filter_;
    std::array<VelocitySafetyMonitor, kDof> velocity_safety_{};
    SpscRing<VelocityFaultDiagnostic, 8> velocity_faults_;
    GripperContactLimiter gripper_contact_limiter_;

    SpscRing<PreparedCommand, 8> command_queue_;
    SpscRing<JointStateV2, 64> state_queue_;
    PreparedCommand active_command_{};
    PreparedCommand pending_command_{};
    bool has_active_command_{false};
    bool has_pending_command_{false};
    std::uint64_t reset_stationary_since_ns_{0};
    JointVector reset_position_min_{};
    JointVector reset_position_max_{};
    JointSample last_sample_{};
    SpscLatest<ReferenceSnapshot> latest_reference_{};
    std::uint64_t reference_generation_{1};
    JointVector hold_position_{};
    double requested_payload_mass_kg_{0.0};
    JointCommand last_motor_command_{};
    JointVector last_command_effort_{};
    ModeTransition mode_transition_{};
    bool have_last_motor_command_{false};

    std::atomic<std::uint64_t> last_submitted_sequence_{0};
    std::uint64_t state_sequence_{0};
    std::atomic<ControllerState> state_{ControllerState::kStarting};
    ControlMode active_mode_{ControlMode::kTrackCubic};
    std::atomic<FaultCode> fault_{FaultCode::kNone};
    std::atomic<bool> feedback_ready_{false};
    std::atomic<bool> startup_motion_{false};
    std::atomic<bool> startup_motion_started_{false};
    std::atomic<bool> shutdown_requested_{false};
    bool realtime_prepared_{false};
};

std::uint64_t monotonicNowNs() noexcept;

}  // namespace yam
