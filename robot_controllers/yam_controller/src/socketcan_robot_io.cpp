// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/robot_io.hpp"

#include "yam_controller/dm_protocol.hpp"
#include "yam_controller/hardware_layout.hpp"
#include "yam_controller/velocity_filter.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <linux/can.h>
#include <linux/can/error.h>
#include <linux/can/raw.h>
#include <memory>
#include <net/if.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

namespace yam {
namespace {

constexpr std::uint64_t kNanosecondsPerSecond = 1'000'000'000ULL;
constexpr std::uint64_t kRetryResponseWindowNs = 500'000ULL;

enum class SendResult {
    kSent,
    kTransientFailure,
    kHardFailure,
};

std::uint64_t nowNs() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<std::uint64_t>(now.tv_sec) * kNanosecondsPerSecond +
        static_cast<std::uint64_t>(now.tv_nsec);
}

class SocketCanRobotIo final : public RobotIo {
public:
    SocketCanRobotIo(
        const std::string& interface_name,
        double maximum_feedback_age_s,
        const GripperCalibration& gripper_calibration)
        : maximum_feedback_age_ns_(static_cast<std::uint64_t>(
              std::max(maximum_feedback_age_s, 0.001) *
              static_cast<double>(kNanosecondsPerSecond))),
          gripper_calibration_(gripper_calibration) {
        socket_ = socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK, CAN_RAW);
        if (socket_ < 0) {
            error_ = "socket(PF_CAN) failed: " + std::string(std::strerror(errno));
            return;
        }

        ifreq request{};
        std::strncpy(request.ifr_name, interface_name.c_str(), IFNAMSIZ - 1);
        if (ioctl(socket_, SIOCGIFINDEX, &request) < 0) {
            error_ = "unknown CAN interface " + interface_name + ": " +
                std::string(std::strerror(errno));
            close(socket_);
            socket_ = -1;
            return;
        }

        sockaddr_can address{};
        address.can_family = AF_CAN;
        address.can_ifindex = request.ifr_ifindex;
        if (bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            error_ = "bind(" + interface_name + ") failed: " +
                std::string(std::strerror(errno));
            close(socket_);
            socket_ = -1;
            return;
        }

        std::array<can_filter, kDof> filters{};
        for (std::size_t i = 0; i < kDof; ++i) {
            filters[i].can_id = hardware::feedbackId(i);
            filters[i].can_mask = CAN_SFF_MASK;
        }
        if (setsockopt(
                socket_, SOL_CAN_RAW, CAN_RAW_FILTER, filters.data(),
                static_cast<socklen_t>(sizeof(filters))) < 0) {
            error_ = "CAN_RAW_FILTER failed: " + std::string(std::strerror(errno));
            close(socket_);
            socket_ = -1;
            return;
        }
        constexpr can_err_mask_t error_mask = CAN_ERR_TX_TIMEOUT | CAN_ERR_LOSTARB |
            CAN_ERR_CRTL | CAN_ERR_PROT | CAN_ERR_TRX | CAN_ERR_ACK |
            CAN_ERR_BUSOFF | CAN_ERR_BUSERROR | CAN_ERR_RESTARTED;
        if (setsockopt(
                socket_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER,
                &error_mask, static_cast<socklen_t>(sizeof(error_mask))) < 0) {
            error_ = "CAN_RAW_ERR_FILTER failed: " + std::string(std::strerror(errno));
            close(socket_);
            socket_ = -1;
        }
    }

    ~SocketCanRobotIo() override {
        disarm();
        if (socket_ >= 0) {
            close(socket_);
        }
    }

    bool arm(
        const ArmRequest& request,
        JointSample& initial_sample,
        std::string& error) override {
        if (socket_ < 0) {
            error = error_;
            return false;
        }
        if (armed_) {
            error = "backend is already armed or a prior disable is unconfirmed";
            return false;
        }
        last_fault_ = RobotIoFault::kNone;
        disable_requested_ = false;
        diagnostics_ = {};
        for (auto& selector : velocity_feedback_selectors_) {
            selector.reset();
        }
        enabled_joint_ = request.enable_joint;
        flushReceiveQueue();
        for (std::size_t i = 0; i < kDof; ++i) {
            if (!enabled_joint_[i]) {
                if (!establishDisabledState(i, error)) {
                    disableAll();
                    return false;
                }
                continue;
            }
            // Conservatively retain ownership even if enable transmission or
            // its acknowledgement fails; cleanup must confirm all disables.
            armed_ = true;
            if (!sendFrame(hardware::motorId(i), dm::kMotorEnable)) {
                last_fault_ = RobotIoFault::kTransportError;
                error = "failed to send enable frame for motor " + std::to_string(i + 1);
                disableAll();
                return false;
            }
            can_frame response{};
            if (!receiveExpected(hardware::feedbackId(i), nowNs() + 100'000'000ULL, response)) {
                if (last_fault_ == RobotIoFault::kNone) {
                    last_fault_ = RobotIoFault::kFeedbackTimeout;
                }
                error = "no enable response from motor " + std::to_string(i + 1);
                disableAll();
                return false;
            }
            updateFeedback(response, i);
            if (latest_sample_.motor_error[i] == dm::kStartupNeedsClear) {
                if (!clearStartupState(i, true, error)) {
                    disableAll();
                    return false;
                }
            }
            if (latest_sample_.motor_error[i] != 0U) {
                error = "motor " + std::to_string(i + 1) +
                    " reported fault " + std::to_string(latest_sample_.motor_error[i]);
                disableAll();
                return false;
            }

            JointCommand hold;
            hold.position = latest_sample_.position;
            hold.kp = request.hold_kp;
            hold.kd = request.hold_kd;
            if (!sendFrame(hardware::motorId(i), packCommand(i, hold))) {
                last_fault_ = RobotIoFault::kTransportError;
                error = "failed to establish initial hold for motor " +
                    std::to_string(i + 1);
                disableAll();
                return false;
            }
            if (!receiveExpected(
                    hardware::feedbackId(i), nowNs() + 100'000'000ULL, response)) {
                if (last_fault_ == RobotIoFault::kNone) {
                    last_fault_ = RobotIoFault::kFeedbackTimeout;
                }
                error = "no initial-hold response from motor " + std::to_string(i + 1);
                disableAll();
                return false;
            }
            updateFeedback(response, i);
            if (latest_sample_.motor_error[i] != 0U) {
                error = "motor " + std::to_string(i + 1) +
                    " faulted while establishing initial hold";
                disableAll();
                return false;
            }
        }
        const std::uint64_t armed_ns = nowNs();
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            if (last_feedback_ns_[joint] == 0 ||
                armed_ns - last_feedback_ns_[joint] > maximum_feedback_age_ns_) {
                last_fault_ = RobotIoFault::kFeedbackTimeout;
                error = "initial motor feedback became stale during arming";
                disableAll();
                return false;
            }
        }
        latest_sample_.monotonic_ns = armed_ns;
        for (auto& selector : velocity_feedback_selectors_) {
            selector.reset();
        }
        diagnostics_.position_derived_velocity.fill(0.0);
        diagnostics_.velocity_fallback_active.fill(false);
        diagnostics_.velocity_fallback_count.fill(0);
        have_sample_ = true;
        armed_ = true;
        updateFeedbackAges(armed_ns);
        initial_sample = latest_sample_;
        return true;
    }

    void disarm() noexcept override {
        if (!armed_ || socket_ < 0) {
            return;
        }
        disableAll();
    }

    bool read(JointSample& sample) noexcept override {
        if (!armed_ || disable_requested_ || !have_sample_) {
            return false;
        }
        const std::uint64_t now = nowNs();
        updateFeedbackAges(now);
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            if (last_feedback_ns_[joint] == 0 ||
                now - last_feedback_ns_[joint] > maximum_feedback_age_ns_) {
                diagnostics_.last_missing_joint = joint;
                last_fault_ = RobotIoFault::kFeedbackStale;
                return false;
            }
        }
        sample = latest_sample_;
        return true;
    }

    bool write(const JointCommand& command, std::uint64_t deadline_ns) noexcept override {
        if (!armed_ || disable_requested_ || socket_ < 0) {
            last_fault_ = RobotIoFault::kTransportUnavailable;
            return false;
        }

        last_fault_ = RobotIoFault::kNone;
        diagnostics_.last_missing_joint = kDof;
        diagnostics_.last_send_error_joint = kDof;
        diagnostics_.last_send_errno = 0;
        diagnostics_.command_attempts.fill(0);
        const std::uint64_t cycle_start_ns = nowNs();
        std::array<bool, kDof> received{};

        // First pass: every motor gets one command before any missing motor is
        // allowed to consume retry time. A motor receives a fair share of the
        // remaining deadline, and unused response time carries forward.
        for (std::size_t i = 0; i < kDof; ++i) {
            const std::uint64_t motor_start_ns = nowNs();
            if (motor_start_ns >= deadline_ns) {
                break;
            }
            const std::size_t motors_remaining = kDof - i;
            const std::uint64_t motor_deadline_ns = motor_start_ns +
                (deadline_ns - motor_start_ns) / motors_remaining;
            const auto bytes = enabled_joint_[i]
                ? packCommand(i, command)
                : dm::kMotorDisable;

            // A frame for this motor received before its send belongs to an
            // earlier exchange. It updated the cache, but it is not the reply
            // to this command.
            received[i] = false;
            ++diagnostics_.command_attempts[i];
            const SendResult send_result = sendControlFrame(i, bytes);
            if (send_result == SendResult::kHardFailure) {
                last_fault_ = RobotIoFault::kTransportError;
                finishCycleDiagnostics(received, cycle_start_ns);
                return false;
            }
            if (send_result == SendResult::kSent) {
                static_cast<void>(receiveControlFeedback(
                    i, motor_deadline_ns, received));
            }
            if (last_fault_ != RobotIoFault::kNone) {
                finishCycleDiagnostics(received, cycle_start_ns);
                return false;
            }
        }

        // Retry only missing motors, round-robin, for as many exchanges as fit
        // in the cycle. Unlike Python's long blocking retry count, the absolute
        // deadline keeps stale torque exposure bounded at 250 Hz.
        std::size_t retry_cursor = 0;
        while (!allReceived(received)) {
            const std::uint64_t retry_start_ns = nowNs();
            if (retry_start_ns >= deadline_ns) {
                break;
            }
            const std::size_t index = nextMissing(received, retry_cursor);
            if (index >= kDof) {
                break;
            }
            retry_cursor = (index + 1) % kDof;
            const auto bytes = enabled_joint_[index]
                ? packCommand(index, command)
                : dm::kMotorDisable;
            ++diagnostics_.command_attempts[index];
            const SendResult send_result = sendControlFrame(index, bytes);
            if (send_result == SendResult::kHardFailure) {
                last_fault_ = RobotIoFault::kTransportError;
                finishCycleDiagnostics(received, cycle_start_ns);
                return false;
            }
            if (send_result == SendResult::kSent) {
                const std::uint64_t response_deadline_ns = std::min(
                    deadline_ns, retry_start_ns + kRetryResponseWindowNs);
                static_cast<void>(receiveControlFeedback(
                    index, response_deadline_ns, received));
            }
            if (last_fault_ != RobotIoFault::kNone) {
                finishCycleDiagnostics(received, cycle_start_ns);
                return false;
            }
        }

        const std::uint64_t cycle_end_ns = nowNs();
        latest_sample_.monotonic_ns = cycle_end_ns;
        finishCycleDiagnostics(received, cycle_start_ns, cycle_end_ns);
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            if (diagnostics_.feedback_age_ns[joint] > maximum_feedback_age_ns_) {
                diagnostics_.last_missing_joint = joint;
                last_fault_ = RobotIoFault::kFeedbackStale;
                return false;
            }
        }
        have_sample_ = true;
        return true;
    }

    [[nodiscard]] bool armed() const noexcept override { return armed_; }
    [[nodiscard]] bool disableConfirmed() const noexcept override {
        return !armed_ && diagnostics_.disable_unconfirmed_mask == 0;
    }
    JointVector estimateCommandEffort(
        const JointCommand& command, const JointSample& sample) const noexcept override {
        JointVector effort{};
        for (std::size_t j = 0; j < kDof; ++j) {
            effort[j] = hardware::motorCommandEffort(
                j, command, sample.position[j], sample.velocity[j], gripper_calibration_);
        }
        return effort;
    }
    [[nodiscard]] bool requiresRealtimePreparation() const noexcept override {
        return true;
    }
    [[nodiscard]] RobotIoFault fault() const noexcept override { return last_fault_; }
    [[nodiscard]] RobotIoDiagnostics diagnostics() const noexcept override {
        return diagnostics_;
    }

private:
    std::array<std::uint8_t, 8> packCommand(
        std::size_t index,
        const JointCommand& command) const noexcept {
        return hardware::packMotorCommand(index, command, gripper_calibration_);
    }

    // Return zero on a complete send, otherwise an errno-style error. All
    // callers share wire construction but retain their own failure policy.
    int transmitFrame(
        std::uint32_t arbitration_id,
        const std::array<std::uint8_t, 8>& bytes) noexcept {
        can_frame frame{};
        frame.can_id = arbitration_id;
        frame.can_dlc = 8;
        std::copy(bytes.begin(), bytes.end(), frame.data);
        const ssize_t written = send(socket_, &frame, sizeof(frame), MSG_DONTWAIT);
        if (written == static_cast<ssize_t>(sizeof(frame))) {
            return 0;
        }
        return written < 0 ? errno : EIO;
    }

    bool sendFrame(
        std::uint32_t arbitration_id,
        const std::array<std::uint8_t, 8>& bytes) noexcept {
        return transmitFrame(arbitration_id, bytes) == 0;
    }

    SendResult sendControlFrame(
        std::size_t index,
        const std::array<std::uint8_t, 8>& bytes) noexcept {
        const int send_error = transmitFrame(hardware::motorId(index), bytes);
        if (send_error == 0) {
            return SendResult::kSent;
        }

        diagnostics_.last_send_error_joint = index;
        diagnostics_.last_send_errno = send_error;
        if (send_error == EINTR || send_error == EAGAIN ||
            send_error == EWOULDBLOCK || send_error == ENOBUFS) {
            return SendResult::kTransientFailure;
        }
        return SendResult::kHardFailure;
    }

    bool receiveExpected(
        std::uint32_t expected_id,
        std::uint64_t deadline_ns,
        can_frame& frame) noexcept {
        while (receiveAny(deadline_ns, frame)) {
            if ((frame.can_id & CAN_SFF_MASK) == expected_id) {
                return true;
            }
        }
        return false;
    }

    bool receiveControlFeedback(
        std::size_t expected_index,
        std::uint64_t deadline_ns,
        std::array<bool, kDof>& received) noexcept {
        while (nowNs() < deadline_ns) {
            can_frame frame{};
            if (!receiveAny(deadline_ns, frame)) {
                return false;
            }
            std::size_t index = 0;
            if (!hardware::feedbackJoint(frame.can_id & CAN_SFF_MASK, index)) {
                continue;
            }
            updateFeedback(frame, index);
            received[index] = true;
            if (index == expected_index) {
                return true;
            }
        }
        return false;
    }

    static bool allReceived(const std::array<bool, kDof>& received) noexcept {
        return std::all_of(received.begin(), received.end(), [](bool value) {
            return value;
        });
    }

    static std::size_t nextMissing(
        const std::array<bool, kDof>& received,
        std::size_t start) noexcept {
        for (std::size_t offset = 0; offset < kDof; ++offset) {
            const std::size_t index = (start + offset) % kDof;
            if (!received[index]) {
                return index;
            }
        }
        return kDof;
    }

    bool receiveAny(std::uint64_t deadline_ns, can_frame& frame) noexcept {
        while (true) {
            const std::uint64_t current_ns = nowNs();
            if (current_ns >= deadline_ns) {
                return false;
            }
            const std::uint64_t remaining_ns = deadline_ns - current_ns;
            timespec timeout{
                .tv_sec = static_cast<time_t>(remaining_ns / kNanosecondsPerSecond),
                .tv_nsec = static_cast<long>(remaining_ns % kNanosecondsPerSecond),
            };
            fd_set read_set;
            FD_ZERO(&read_set);
            FD_SET(socket_, &read_set);
            const int ready = pselect(
                socket_ + 1, &read_set, nullptr, nullptr, &timeout, nullptr);
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            if (ready == 0) {
                return false;
            }
            if (ready < 0) {
                last_fault_ = RobotIoFault::kTransportError;
                return false;
            }
            if (!FD_ISSET(socket_, &read_set)) {
                continue;
            }
            const ssize_t bytes = recv(socket_, &frame, sizeof(frame), MSG_DONTWAIT);
            if (bytes < 0 && (errno == EINTR || errno == EAGAIN ||
                              errno == EWOULDBLOCK)) {
                continue;
            }
            if (bytes != static_cast<ssize_t>(sizeof(frame)) || frame.can_dlc != 8) {
                last_fault_ = RobotIoFault::kProtocolError;
                return false;
            }
            if ((frame.can_id & CAN_ERR_FLAG) != 0U) {
                last_fault_ = (frame.can_id & CAN_ERR_BUSOFF) != 0U
                    ? RobotIoFault::kTransportUnavailable
                    : RobotIoFault::kTransportError;
                return false;
            }
            return true;
        }
    }

    void updateFeedbackAges(std::uint64_t now_ns) noexcept {
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            diagnostics_.feedback_age_ns[joint] = last_feedback_ns_[joint] == 0
                ? UINT64_MAX
                : now_ns - last_feedback_ns_[joint];
        }
    }

    void finishCycleDiagnostics(
        const std::array<bool, kDof>& received,
        std::uint64_t cycle_start_ns) noexcept {
        finishCycleDiagnostics(received, cycle_start_ns, nowNs());
    }

    void finishCycleDiagnostics(
        const std::array<bool, kDof>& received,
        std::uint64_t cycle_start_ns,
        std::uint64_t cycle_end_ns) noexcept {
        diagnostics_.last_cycle_duration_ns = cycle_end_ns - cycle_start_ns;
        diagnostics_.last_missing_joint = kDof;
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            if (received[joint]) {
                diagnostics_.consecutive_feedback_misses[joint] = 0;
            } else {
                if (diagnostics_.consecutive_feedback_misses[joint] < UINT32_MAX) {
                    ++diagnostics_.consecutive_feedback_misses[joint];
                }
                if (diagnostics_.last_missing_joint == kDof) {
                    diagnostics_.last_missing_joint = joint;
                }
            }
        }
        updateFeedbackAges(cycle_end_ns);
    }

    void updateFeedback(const can_frame& frame, std::size_t index) noexcept {
        std::array<std::uint8_t, 8> bytes{};
        std::copy_n(frame.data, 8, bytes.begin());
        const dm::Feedback feedback =
            dm::unpackFeedback(bytes, hardware::motorConstants(index));

        double motor_position = feedback.position;
        if (!absolute_initialized_[index]) {
            absolute_motor_position_[index] = motor_position;
            absolute_initialized_[index] = true;
        } else {
            const double range =
                hardware::motorConstants(index).position_max -
                hardware::motorConstants(index).position_min;
            double delta = motor_position - std::fmod(absolute_motor_position_[index], range);
            if (delta > 0.5 * range) {
                delta -= range;
            } else if (delta < -0.5 * range) {
                delta += range;
            }
            absolute_motor_position_[index] += delta;
            motor_position = absolute_motor_position_[index];
        }

        const std::uint64_t feedback_ns = nowNs();
        const double joint_position = hardware::jointPosition(
            index, motor_position, gripper_calibration_);
        const double reported_joint_velocity = hardware::jointVelocity(
            index, feedback.velocity, gripper_calibration_);
        latest_sample_.position[index] = joint_position;
        latest_sample_.reported_velocity[index] = reported_joint_velocity;
        latest_sample_.has_reported_velocity = true;
        latest_sample_.feedback_monotonic_ns[index] = feedback_ns;
        if (index < kArmDof) {
            const VelocitySelection selection =
                velocity_feedback_selectors_[index].update(
                    joint_position, reported_joint_velocity, feedback_ns);
            latest_sample_.velocity[index] = selection.velocity;
            diagnostics_.position_derived_velocity[index] =
                selection.position_derived_velocity;
            diagnostics_.velocity_fallback_active[index] =
                selection.using_position_derived;
            if (selection.using_position_derived &&
                diagnostics_.velocity_fallback_count[index] < UINT64_MAX) {
                ++diagnostics_.velocity_fallback_count[index];
            }
        } else {
            latest_sample_.velocity[index] = reported_joint_velocity;
        }
        latest_sample_.effort[index] = feedback.torque;
        latest_sample_.motor_error[index] = feedback.error == 1U ? 0U : feedback.error;
        last_feedback_ns_[index] = feedback_ns;
    }

    void flushReceiveQueue() noexcept {
        can_frame frame{};
        const std::uint64_t deadline = nowNs() + 1'000'000ULL;
        while (nowNs() < deadline && recv(socket_, &frame, sizeof(frame), MSG_DONTWAIT) > 0) {
        }
    }

    bool establishDisabledState(std::size_t index, std::string& error) noexcept {
        if (!sendFrame(hardware::motorId(index), dm::kMotorDisable)) {
            last_fault_ = RobotIoFault::kTransportError;
            error = "failed to send disable frame for motor " +
                std::to_string(index + 1);
            return false;
        }
        can_frame response{};
        if (!receiveExpected(
                hardware::feedbackId(index), nowNs() + 100'000'000ULL,
                response)) {
            if (last_fault_ == RobotIoFault::kNone) {
                last_fault_ = RobotIoFault::kFeedbackTimeout;
            }
            error = "no disable response from motor " +
                std::to_string(index + 1);
            return false;
        }
        updateFeedback(response, index);
        if (latest_sample_.motor_error[index] == dm::kStartupNeedsClear) {
            if (!clearStartupState(index, false, error)) {
                return false;
            }
        }
        if (latest_sample_.motor_error[index] != 0U) {
            error = "motor " + std::to_string(index + 1) +
                " reported fault " +
                std::to_string(latest_sample_.motor_error[index]) +
                " while disabled";
            return false;
        }
        return true;
    }

    bool clearStartupState(
        std::size_t index,
        bool enable_after_clear,
        std::string& error) noexcept {
        constexpr std::size_t kClearCount = 3;
        for (std::size_t attempt = 0; attempt < kClearCount; ++attempt) {
            if (!sendFrame(hardware::motorId(index), dm::kMotorClearError)) {
                last_fault_ = RobotIoFault::kTransportError;
                error = "failed to clear startup state for motor " +
                    std::to_string(index + 1);
                return false;
            }
        }

        // The tested firmware acknowledges each clear frame. Consume those
        // replies so none can be mistaken for the following enable response.
        for (std::size_t reply = 0; reply < kClearCount; ++reply) {
            can_frame response{};
            if (!receiveExpected(
                    hardware::feedbackId(index), nowNs() + 100'000'000ULL,
                    response)) {
                if (last_fault_ == RobotIoFault::kNone) {
                    last_fault_ = RobotIoFault::kFeedbackTimeout;
                }
                error = "missing clear-state response from motor " +
                    std::to_string(index + 1);
                return false;
            }
            updateFeedback(response, index);
        }

        const auto& final_frame = enable_after_clear
            ? dm::kMotorEnable
            : dm::kMotorDisable;
        if (!sendFrame(hardware::motorId(index), final_frame)) {
            last_fault_ = RobotIoFault::kTransportError;
            error = enable_after_clear
                ? "failed to re-enable motor " + std::to_string(index + 1)
                : "failed to disable motor " + std::to_string(index + 1) +
                    " after clearing startup state";
            return false;
        }
        can_frame response{};
        if (!receiveExpected(
                hardware::feedbackId(index), nowNs() + 100'000'000ULL,
                response)) {
            if (last_fault_ == RobotIoFault::kNone) {
                last_fault_ = RobotIoFault::kFeedbackTimeout;
            }
            error = enable_after_clear
                ? "no re-enable response from motor " +
                    std::to_string(index + 1)
                : "no disable response from motor " +
                    std::to_string(index + 1) +
                    " after clearing startup state";
            return false;
        }
        updateFeedback(response, index);
        return true;
    }

    void disableAll() noexcept {
        // No motion writes are allowed once shutdown begins, even if a motor
        // cannot acknowledge. A fixed budget bounds this terminal RT path.
        const bool first_attempt = !disable_requested_;
        disable_requested_ = true;
        if (first_attempt) {
            diagnostics_.disable_unconfirmed_mask = (1U << kDof) - 1U;
        }
        const std::uint64_t deadline = nowNs() + 20'000'000ULL;
        flushReceiveQueue();
        std::array<bool, kDof> sent{};
        while (diagnostics_.disable_unconfirmed_mask != 0 && nowNs() < deadline) {
            for (std::size_t i = 0; i < kDof; ++i) {
                if (nowNs() >= deadline) break;
                if ((diagnostics_.disable_unconfirmed_mask & (1U << i)) == 0U) continue;
                sent[i] = sendFrame(hardware::motorId(i), dm::kMotorDisable) || sent[i];
                // Match control's request/reply pacing. Bursting disables and
                // retrying the whole bus every 0.5 ms can queue new requests
                // faster than the adapter and motors return acknowledgements.
                const std::uint64_t response_deadline = std::min<std::uint64_t>(
                    deadline, nowNs() + 1'000'000ULL);
                can_frame response{};
                while (receiveAny(response_deadline, response)) {
                    std::size_t joint = 0;
                    if ((response.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG)) == 0U &&
                        hardware::feedbackJoint(response.can_id & CAN_SFF_MASK, joint) &&
                        sent[joint] && (response.data[0] & 0x0FU) == hardware::motorId(joint) &&
                        (response.data[0] >> 4U) == 0U) {
                        // Enabled status 1 is not acknowledgement of disable.
                        diagnostics_.disable_unconfirmed_mask &= ~(1U << joint);
                    }
                    if ((diagnostics_.disable_unconfirmed_mask & (1U << i)) == 0U) break;
                }
            }
        }
        armed_ = diagnostics_.disable_unconfirmed_mask != 0;
        if (armed_) {
            last_fault_ = RobotIoFault::kDisableUnconfirmed;
        } else if (last_fault_ == RobotIoFault::kDisableUnconfirmed) {
            last_fault_ = RobotIoFault::kNone;
        }
    }

    int socket_{-1};
    bool armed_{false};
    bool disable_requested_{false};
    bool have_sample_{false};
    std::string error_;
    JointSample latest_sample_{};
    std::array<double, kDof> absolute_motor_position_{};
    std::array<bool, kDof> absolute_initialized_{};
    std::array<bool, kDof> enabled_joint_{};
    std::array<std::uint64_t, kDof> last_feedback_ns_{};
    std::array<VelocityFeedbackSelector<8>, kDof> velocity_feedback_selectors_{
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
        VelocityFeedbackSelector<8>(8, 1.0, 0.5, 3),
    };
    std::uint64_t maximum_feedback_age_ns_{12'000'000ULL};
    GripperCalibration gripper_calibration_{};
    RobotIoFault last_fault_{RobotIoFault::kNone};
    RobotIoDiagnostics diagnostics_{};
};

}  // namespace

std::unique_ptr<RobotIo> makeSocketCanRobotIo(
    const std::string& interface_name,
    double maximum_feedback_age_s) {
    return makeSocketCanRobotIo(
        interface_name, maximum_feedback_age_s, GripperCalibration{});
}

std::unique_ptr<RobotIo> makeSocketCanRobotIo(
    const std::string& interface_name,
    double maximum_feedback_age_s,
    const GripperCalibration& gripper_calibration) {
    return std::make_unique<SocketCanRobotIo>(
        interface_name, maximum_feedback_age_s, gripper_calibration);
}

}  // namespace yam
