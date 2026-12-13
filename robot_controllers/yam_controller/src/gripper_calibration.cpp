// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/gripper_calibration.hpp"

#include "yam_controller/dm_protocol.hpp"
#include "yam_controller/hardware_layout.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace yam {
namespace {

using Clock = std::chrono::steady_clock;

volatile std::sig_atomic_t g_calibration_stop = 0;

void handleCalibrationSignal(int) {
    g_calibration_stop = 1;
}

class CalibrationSignalGuard final {
public:
    CalibrationSignalGuard()
        : previous_interrupt_(std::signal(SIGINT, handleCalibrationSignal)),
          previous_terminate_(std::signal(SIGTERM, handleCalibrationSignal)) {}

    ~CalibrationSignalGuard() {
        std::signal(SIGINT, previous_interrupt_);
        std::signal(SIGTERM, previous_terminate_);
    }

private:
    using SignalHandler = void (*)(int);
    SignalHandler previous_interrupt_;
    SignalHandler previous_terminate_;
};

class GripperCan final {
public:
    ~GripperCan() {
        safeStop();
        if (socket_ >= 0) {
            close(socket_);
        }
    }

    bool openInterface(const std::string& interface_name, std::string& error) {
        socket_ = socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK | SOCK_CLOEXEC, CAN_RAW);
        if (socket_ < 0) {
            error = "socket(PF_CAN) failed: " + std::string(std::strerror(errno));
            return false;
        }

        ifreq request{};
        std::strncpy(request.ifr_name, interface_name.c_str(), IFNAMSIZ - 1);
        if (ioctl(socket_, SIOCGIFINDEX, &request) < 0) {
            error = "unknown CAN interface " + interface_name;
            return false;
        }
        sockaddr_can address{};
        address.can_family = AF_CAN;
        address.can_ifindex = request.ifr_ifindex;
        if (bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            error = "bind(" + interface_name + ") failed: " +
                std::string(std::strerror(errno));
            return false;
        }

        can_filter filter{
            .can_id = hardware::feedbackId(hardware::kGripperJoint),
            .can_mask = CAN_SFF_MASK,
        };
        if (setsockopt(
                socket_, SOL_CAN_RAW, CAN_RAW_FILTER, &filter,
                static_cast<socklen_t>(sizeof(filter))) < 0) {
            error = "CAN_RAW_FILTER failed: " + std::string(std::strerror(errno));
            return false;
        }
        return true;
    }

    bool enable(std::string& error) {
        flush();
        dm::Feedback feedback;
        if (!exchange(dm::kMotorEnable, feedback, error)) {
            return false;
        }
        // A response proves the motor saw enable. Ensure every later error path
        // sends zero torque and disable, including startup-state recovery.
        enabled_ = true;
        if (feedback.error == dm::kStartupNeedsClear) {
            constexpr std::size_t kClearCount = 3;
            for (std::size_t i = 0; i < kClearCount; ++i) {
                if (!sendFrame(dm::kMotorClearError)) {
                    error = "failed to send gripper clear-state frame";
                    return false;
                }
            }
            for (std::size_t i = 0; i < kClearCount; ++i) {
                if (!receiveFeedback(feedback, std::chrono::milliseconds(100))) {
                    error = "missing gripper clear-state response";
                    return false;
                }
                updatePosition(feedback.position);
            }
            if (!exchange(dm::kMotorEnable, feedback, error)) {
                return false;
            }
        }
        if (feedback.error != 1U) {
            error = "gripper enable returned status " +
                std::to_string(feedback.error);
            return false;
        }
        return commandTorque(0.0, error);
    }

    bool commandTorque(double torque_nm, std::string& error) {
        dm::Feedback feedback;
        const auto command = dm::packMit(
            0.0, 0.0, 0.0, 0.0, torque_nm,
            hardware::motorConstants(hardware::kGripperJoint));
        if (!exchange(command, feedback, error)) {
            return false;
        }
        if (feedback.error != 1U) {
            error = "gripper command returned status " +
                std::to_string(feedback.error);
            return false;
        }
        return true;
    }

    void safeStop() noexcept {
        if (socket_ < 0 || !enabled_) {
            return;
        }
        const auto zero = dm::packMit(
            0.0, 0.0, 0.0, 0.0, 0.0,
            hardware::motorConstants(hardware::kGripperJoint));
        for (int i = 0; i < 3; ++i) {
            static_cast<void>(sendFrame(zero));
        }
        for (int i = 0; i < 3; ++i) {
            static_cast<void>(sendFrame(dm::kMotorDisable));
        }
        enabled_ = false;
    }

    [[nodiscard]] double position() const noexcept { return absolute_position_; }

private:
    bool sendFrame(const std::array<std::uint8_t, 8>& data) noexcept {
        can_frame frame{};
        frame.can_id = hardware::motorId(hardware::kGripperJoint);
        frame.can_dlc = 8;
        std::copy(data.begin(), data.end(), frame.data);
        return send(socket_, &frame, sizeof(frame), MSG_DONTWAIT) ==
            static_cast<ssize_t>(sizeof(frame));
    }

    bool exchange(
        const std::array<std::uint8_t, 8>& command,
        dm::Feedback& feedback,
        std::string& error) {
        if (!sendFrame(command)) {
            error = "failed to send gripper CAN frame";
            return false;
        }
        if (!receiveFeedback(feedback, std::chrono::milliseconds(100))) {
            error = "timed out waiting for gripper feedback";
            return false;
        }
        updatePosition(feedback.position);
        return true;
    }

    bool receiveFeedback(
        dm::Feedback& feedback,
        std::chrono::milliseconds timeout) noexcept {
        const auto deadline = Clock::now() + timeout;
        while (Clock::now() < deadline) {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - Clock::now());
            pollfd descriptor{.fd = socket_, .events = POLLIN, .revents = 0};
            const int ready = poll(
                &descriptor, 1,
                std::max(1, static_cast<int>(remaining.count())));
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            if (ready <= 0 || (descriptor.revents & POLLIN) == 0) {
                return false;
            }
            can_frame frame{};
            if (recv(socket_, &frame, sizeof(frame), MSG_DONTWAIT) !=
                    static_cast<ssize_t>(sizeof(frame)) ||
                frame.can_dlc != 8 ||
                (frame.can_id & CAN_SFF_MASK) !=
                    hardware::feedbackId(hardware::kGripperJoint)) {
                continue;
            }
            std::array<std::uint8_t, 8> data{};
            std::copy_n(frame.data, data.size(), data.begin());
            feedback = dm::unpackFeedback(
                data, hardware::motorConstants(hardware::kGripperJoint));
            return true;
        }
        return false;
    }

    void updatePosition(double position) noexcept {
        if (!position_initialized_) {
            absolute_position_ = position;
            position_initialized_ = true;
            return;
        }
        const dm::MotorConstants& constants =
            hardware::motorConstants(hardware::kGripperJoint);
        const double range = constants.position_max - constants.position_min;
        double delta = position - std::fmod(absolute_position_, range);
        if (delta > 0.5 * range) {
            delta -= range;
        } else if (delta < -0.5 * range) {
            delta += range;
        }
        absolute_position_ += delta;
    }

    void flush() noexcept {
        can_frame frame{};
        while (recv(socket_, &frame, sizeof(frame), MSG_DONTWAIT) > 0) {
        }
    }

    int socket_{-1};
    bool enabled_{false};
    bool position_initialized_{false};
    double absolute_position_{0.0};
};

bool driveToStop(
    GripperCan& gripper,
    double torque_nm,
    const GripperCalibrationConfig& config,
    const char* label,
    double& endpoint,
    std::string& error) {
    const auto command_period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config.command_period_s));
    const auto check_period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config.position_check_period_s));
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config.maximum_sweep_s));
    auto next_command = start;
    auto next_check = start + check_period;
    double last_checked_position = gripper.position();
    std::size_t stable_checks = 0;
    std::size_t printed_checks = 0;

    while (Clock::now() < deadline) {
        if (g_calibration_stop != 0) {
            error = "gripper calibration interrupted";
            return false;
        }
        if (!gripper.commandTorque(torque_nm, error)) {
            return false;
        }
        const auto now = Clock::now();
        if (now >= next_check) {
            const double position = gripper.position();
            const double change = std::abs(position - last_checked_position);
            stable_checks = change < config.position_stability_threshold_rad
                ? stable_checks + 1
                : 0;
            last_checked_position = position;
            ++printed_checks;
            if (printed_checks == 1 || printed_checks % 5 == 0) {
                std::cout << label << ": position=" << std::fixed
                          << std::setprecision(5) << position
                          << " rad, change=" << change << " rad\n";
            }
            if (stable_checks >= config.stable_check_count) {
                endpoint = position;
                std::cout << label << ": stop detected at " << endpoint
                          << " rad\n";
                return true;
            }
            next_check = now + check_period;
        }
        next_command += command_period;
        if (next_command < Clock::now()) {
            next_command = Clock::now();
        }
        std::this_thread::sleep_until(next_command);
    }
    error = std::string(label) + " did not reach a stable stop within " +
        std::to_string(config.maximum_sweep_s) + " seconds";
    return false;
}

bool sendZeroFor(
    GripperCan& gripper,
    const GripperCalibrationConfig& config,
    double duration_s,
    std::string& error) {
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(config.command_period_s));
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(duration_s));
    auto next = Clock::now();
    while (Clock::now() < deadline) {
        if (g_calibration_stop != 0) {
            error = "gripper calibration interrupted";
            return false;
        }
        if (!gripper.commandTorque(0.0, error)) {
            return false;
        }
        next += period;
        if (next < Clock::now()) {
            next = Clock::now();
        }
        std::this_thread::sleep_until(next);
    }
    return true;
}

bool validConfig(const GripperCalibrationConfig& config) noexcept {
    return std::isfinite(config.torque_nm) && config.torque_nm > 0.0 &&
        config.torque_nm <= 1.0 &&
        std::isfinite(config.maximum_sweep_s) && config.maximum_sweep_s > 0.0 &&
        std::isfinite(config.command_period_s) && config.command_period_s > 0.0 &&
        std::isfinite(config.position_check_period_s) &&
        config.position_check_period_s >= config.command_period_s &&
        std::isfinite(config.position_stability_threshold_rad) &&
        config.position_stability_threshold_rad > 0.0 &&
        config.stable_check_count > 0 &&
        std::isfinite(config.minimum_span_rad) && config.minimum_span_rad > 0.0;
}

}  // namespace

bool calibrateGripper(
    const std::string& interface_name,
    const GripperCalibrationConfig& config,
    GripperCalibration& calibration,
    std::string& error) {
    if (!validConfig(config)) {
        error = "invalid gripper calibration configuration";
        return false;
    }

    g_calibration_stop = 0;
    CalibrationSignalGuard signal_guard;
    GripperCan gripper;
    if (!gripper.openInterface(interface_name, error) || !gripper.enable(error)) {
        return false;
    }

    std::cout << "Calibrating gripper on " << interface_name
              << " (motor 7 only, torque=" << config.torque_nm << " Nm)\n";
    double positive_stop = 0.0;
    double negative_stop = 0.0;
    if (!driveToStop(
            gripper, config.torque_nm, config, "positive sweep",
            positive_stop, error) ||
        !sendZeroFor(gripper, config, 0.1, error) ||
        !driveToStop(
            gripper, -config.torque_nm, config, "negative sweep",
            negative_stop, error) ||
        !sendZeroFor(gripper, config, 0.1, error)) {
        return false;
    }

    // Commissioned linear-4310 direction: the greater motor angle is closed
    // and the lesser angle is open.
    calibration.closed_motor_rad = std::max(positive_stop, negative_stop);
    calibration.open_motor_rad = std::min(positive_stop, negative_stop);
    const double span = std::abs(
        calibration.open_motor_rad - calibration.closed_motor_rad);
    if (span < config.minimum_span_rad) {
        error = "detected gripper span is too small: " + std::to_string(span) +
            " rad";
        return false;
    }

    std::cout << "Returning gripper to the closed stop\n";
    double returned_stop = 0.0;
    if (!driveToStop(
            gripper, config.torque_nm, config, "return closed",
            returned_stop, error) ||
        !sendZeroFor(gripper, config, 0.1, error)) {
        return false;
    }
    gripper.safeStop();

    std::cout << std::setprecision(10)
              << "gripper_closed_motor_rad=" << calibration.closed_motor_rad << '\n'
              << "gripper_open_motor_rad=" << calibration.open_motor_rad << '\n'
              << "gripper_span_rad=" << span << '\n';
    return true;
}

}  // namespace yam
