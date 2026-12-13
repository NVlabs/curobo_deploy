// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/dynamics.hpp"
#include "yam_controller/config.hpp"
#include "yam_controller/robot_io.hpp"
#include "yam_controller/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

constexpr std::uint64_t kNanosecondsPerSecond = 1'000'000'000ULL;
constexpr std::uint64_t kControlPeriodNs = 4'000'000ULL;
std::atomic<bool> g_stop{false};

struct Options {
    std::string interface_name{"can0"};
    std::size_t joint{5};
    double duration_s{3.0};
    double zero_hold_s{0.5};
    double ramp_s{1.5};
    double gravity_scale{1.0};
    double max_torque_nm{0.5};
    double max_velocity_rad_s{0.5};
    double max_displacement_rad{0.15};
    bool all_arm{false};
    bool arm{false};
    bool supported{false};
};

void handleSignal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

std::uint64_t nowNs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

void usage(const char* program) {
    std::cerr
        << "Usage: " << program
        << " [--can INTERFACE] [--joint J | --all-arm] [--arm --supported]"
           " [--duration S] [--zero-hold S] [--ramp S] [--scale X]"
           " [--max-torque NM] [--max-velocity RAD_S]"
           " [--max-displacement RAD]\n"
        << "Joint indices are zero-based. Without --arm, all motors remain"
           " disabled and one gravity vector is printed. With --arm, only the"
           " selected arm joint is enabled; every other motor receives disable"
           " frames throughout the test.\n";
}

bool parseOptions(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--can" && i + 1 < argc) {
            options.interface_name = argv[++i];
        } else if (argument == "--joint" && i + 1 < argc) {
            options.joint = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (argument == "--duration" && i + 1 < argc) {
            options.duration_s = std::stod(argv[++i]);
        } else if (argument == "--zero-hold" && i + 1 < argc) {
            options.zero_hold_s = std::stod(argv[++i]);
        } else if (argument == "--ramp" && i + 1 < argc) {
            options.ramp_s = std::stod(argv[++i]);
        } else if (argument == "--scale" && i + 1 < argc) {
            options.gravity_scale = std::stod(argv[++i]);
        } else if (argument == "--max-torque" && i + 1 < argc) {
            options.max_torque_nm = std::stod(argv[++i]);
        } else if (argument == "--max-velocity" && i + 1 < argc) {
            options.max_velocity_rad_s = std::stod(argv[++i]);
        } else if (argument == "--max-displacement" && i + 1 < argc) {
            options.max_displacement_rad = std::stod(argv[++i]);
        } else if (argument == "--all-arm") {
            options.all_arm = true;
        } else if (argument == "--arm") {
            options.arm = true;
        } else if (argument == "--supported") {
            options.supported = true;
        } else {
            return false;
        }
    }
    return options.joint < yam::kArmDof &&
        std::isfinite(options.duration_s) && options.duration_s > 0.0 &&
        options.duration_s <= 10.0 &&
        std::isfinite(options.zero_hold_s) && options.zero_hold_s >= 0.0 &&
        std::isfinite(options.ramp_s) && options.ramp_s > 0.0 &&
        std::isfinite(options.gravity_scale) && options.gravity_scale >= 0.0 &&
        options.gravity_scale <= 1.0 &&
        std::isfinite(options.max_torque_nm) && options.max_torque_nm > 0.0 &&
        options.max_torque_nm <= 15.0 &&
        std::isfinite(options.max_velocity_rad_s) &&
        options.max_velocity_rad_s > 0.0 &&
        std::isfinite(options.max_displacement_rad) &&
        options.max_displacement_rad > 0.0 &&
        (!options.arm || options.supported);
}

void printVector(const char* name, const yam::JointVector& values) {
    std::cout << name;
    for (double value : values) {
        std::cout << ',' << value;
    }
    std::cout << '\n';
}

const char* faultName(yam::RobotIoFault fault) {
    switch (fault) {
        case yam::RobotIoFault::kNone:
            return "none";
        case yam::RobotIoFault::kFeedbackTimeout:
            return "feedback_timeout";
        case yam::RobotIoFault::kFeedbackStale:
            return "feedback_stale";
        case yam::RobotIoFault::kTransportUnavailable:
            return "transport_unavailable";
        case yam::RobotIoFault::kTransportError:
            return "transport_error";
        case yam::RobotIoFault::kProtocolError:
            return "protocol_error";
        case yam::RobotIoFault::kDisableUnconfirmed:
            return "disable_unconfirmed";
    }
    return "unknown";
}

void printIoDiagnostics(const char* context, const yam::RobotIo& robot) {
    const yam::RobotIoDiagnostics diagnostics = robot.diagnostics();
    std::cerr << context << ": fault=" << faultName(robot.fault());
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        if (diagnostics.command_attempts[joint] > 1U) {
            std::cerr << " J" << joint << "_attempts="
                      << diagnostics.command_attempts[joint];
        }
    }
    if (diagnostics.last_missing_joint < yam::kDof) {
        const std::size_t joint = diagnostics.last_missing_joint;
        std::cerr << " missing_joint=J" << joint
                  << " attempts=" << diagnostics.command_attempts[joint]
                  << " misses="
                  << diagnostics.consecutive_feedback_misses[joint]
                  << " feedback_age_ms="
                  << static_cast<double>(diagnostics.feedback_age_ns[joint]) /
                         1.0e6;
    }
    if (diagnostics.last_send_error_joint < yam::kDof) {
        std::cerr << " send_error_joint=J"
                  << diagnostics.last_send_error_joint
                  << " send_errno=" << diagnostics.last_send_errno;
    }
    std::cerr << " cycle_ms="
              << static_cast<double>(diagnostics.last_cycle_duration_ns) / 1.0e6
              << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        if (!parseOptions(argc, argv, options)) {
            usage(argv[0]);
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "Invalid option: " << error.what() << '\n';
        usage(argv[0]);
        return 1;
    }

    auto dynamics = yam::makeFixedRneaDynamics({0.0, 0.0, 0.0});
    if (!dynamics) {
        std::cerr << "Failed to create fixed RNEA model\n";
        return 2;
    }
    const yam::ControllerConfig safety_config =
        yam::ControllerConfig::yamDefaults();
    auto robot = yam::makeSocketCanRobotIo(
        options.interface_name, safety_config.maximum_feedback_age_s);
    yam::ArmRequest request{};
    request.hold_kp.fill(0.0);
    request.hold_kd.fill(0.0);
    request.enable_joint.fill(false);
    if (options.arm) {
        if (options.all_arm) {
            for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
                request.enable_joint[joint] = true;
            }
        } else {
            request.enable_joint[options.joint] = true;
        }
    }

    yam::JointSample sample;
    std::string error;
    if (!robot->arm(request, sample, error)) {
        std::cerr << "Selective arm failed: " << error << '\n';
        robot->disarm();
        return 3;
    }

    yam::JointVector zero{};
    yam::JointVector gravity{};
    if (!dynamics->inverseDynamics(sample.position, zero, zero, gravity)) {
        std::cerr << "Initial gravity calculation failed\n";
        robot->disarm();
        return 4;
    }
    std::cout << std::setprecision(10);
    printVector("position_rad", sample.position);
    printVector("gravity_nm", gravity);
    const std::size_t log_joint = options.all_arm ? 2 : options.joint;
    std::cout << "mode," << (options.all_arm ? "all_arm" : "single_joint")
              << ",log_joint," << log_joint
              << ",initial_gravity_nm," << gravity[log_joint] << '\n';

    if (!options.arm) {
        robot->disarm();
        return 0;
    }
    const auto isActive = [&options](std::size_t joint) {
        return options.all_arm ? joint < yam::kArmDof : joint == options.joint;
    };
    for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
        if (!isActive(joint)) {
            continue;
        }
        const double initial_command_nm =
            options.gravity_scale * gravity[joint];
        if (std::abs(initial_command_nm) > options.max_torque_nm) {
            std::cerr << "Initial scaled gravity command for J" << joint
                      << " is " << initial_command_nm
                      << " Nm, exceeding --max-torque "
                      << options.max_torque_nm << " Nm\n";
            robot->disarm();
            return 5;
        }
    }

    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);
    const yam::JointVector initial_position = sample.position;
    const std::uint64_t start_ns = nowNs();
    std::uint64_t next_tick_ns = start_ns;
    yam::JointCommand command{};
    bool failed = false;
    std::cerr << "t_s,scale,position_rad,velocity_rad_s,gravity_nm,command_nm,measured_nm\n";

    while (!g_stop.load(std::memory_order_relaxed)) {
        const std::uint64_t current_ns = nowNs();
        const double elapsed_s = static_cast<double>(current_ns - start_ns) /
            static_cast<double>(kNanosecondsPerSecond);
        if (elapsed_s >= options.duration_s) {
            break;
        }
        if (!robot->read(sample)) {
            printIoDiagnostics("Feedback read failed", *robot);
            failed = true;
            break;
        }
        for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
            if (!isActive(joint)) {
                continue;
            }
            const double displacement =
                sample.position[joint] - initial_position[joint];
            const auto& limits = safety_config.limits[joint];
            if (sample.motor_error[joint] != 0U ||
                std::abs(sample.velocity[joint]) > options.max_velocity_rad_s ||
                std::abs(displacement) > options.max_displacement_rad ||
                sample.position[joint] < limits.soft_min ||
                sample.position[joint] > limits.soft_max) {
                std::cerr << "Safety cutoff on J" << joint << ": error="
                          << static_cast<unsigned>(sample.motor_error[joint])
                          << " velocity=" << sample.velocity[joint]
                          << " displacement=" << displacement
                          << " position=" << sample.position[joint] << '\n';
                failed = true;
                break;
            }
        }
        if (failed) {
            break;
        }
        if (!dynamics->inverseDynamics(sample.position, zero, zero, gravity)) {
            std::cerr << "Gravity calculation failed\n";
            failed = true;
            break;
        }
        const double ramp_elapsed = std::max(0.0, elapsed_s - options.zero_hold_s);
        const double scale = options.gravity_scale *
            std::clamp(ramp_elapsed / options.ramp_s, 0.0, 1.0);
        command.position = sample.position;
        command.velocity.fill(0.0);
        command.kp.fill(0.0);
        command.kd.fill(0.0);
        command.feedforward.fill(0.0);
        for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
            if (!isActive(joint)) {
                continue;
            }
            const double commanded_torque = scale * gravity[joint];
            if (std::abs(commanded_torque) > options.max_torque_nm) {
                std::cerr << "Safety cutoff: scaled gravity command for J"
                          << joint << " is " << commanded_torque
                          << " Nm, exceeding limit\n";
                failed = true;
                break;
            }
            command.feedforward[joint] = commanded_torque;
        }
        if (failed) {
            break;
        }

        next_tick_ns += kControlPeriodNs;
        if (!robot->write(command, next_tick_ns)) {
            printIoDiagnostics("CAN write/feedback cycle failed", *robot);
            failed = true;
            break;
        }
        const yam::RobotIoDiagnostics io_diagnostics = robot->diagnostics();
        if (io_diagnostics.last_missing_joint < yam::kDof ||
            io_diagnostics.last_send_errno != 0 ||
            std::any_of(
                io_diagnostics.command_attempts.begin(),
                io_diagnostics.command_attempts.end(),
                [](std::uint32_t attempts) { return attempts > 1U; })) {
            printIoDiagnostics("CAN cycle recovered", *robot);
        }
        if (static_cast<std::uint64_t>(nowNs() - start_ns) % 100'000'000ULL <
            kControlPeriodNs) {
            std::cerr << elapsed_s << ',' << scale << ','
                      << sample.position[log_joint] << ','
                      << sample.velocity[log_joint] << ','
                      << gravity[log_joint] << ','
                      << command.feedforward[log_joint] << ','
                      << sample.effort[log_joint] << '\n';
        }
        const std::uint64_t after_write_ns = nowNs();
        if (after_write_ns < next_tick_ns) {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(next_tick_ns - after_write_ns));
        } else if (after_write_ns - next_tick_ns > kControlPeriodNs) {
            std::cerr << "Control loop missed more than one period\n";
            failed = true;
            break;
        }
    }

    command.feedforward.fill(0.0);
    static_cast<void>(robot->write(command, nowNs() + 20'000'000ULL));
    robot->disarm();
    if (!robot->disableConfirmed()) {
        std::cerr << "Motor disable unconfirmed: mask="
                  << robot->diagnostics().disable_unconfirmed_mask << '\n';
        failed = true;
    }
    std::cout << "result," << (failed ? "failed" : "completed") << '\n';
    return !robot->disableConfirmed() ? 7 : (failed ? 6 : 0);
}
