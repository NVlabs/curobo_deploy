// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"
#include "yam_controller/controller.hpp"
#include "yam_controller/dynamics.hpp"
#include "yam_controller/gripper_calibration.hpp"
#include "yam_controller/robot_io.hpp"
#include "yam_controller/unix_socket_server.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sched.h>
#include <string>
#include <thread>

namespace {

yam::Controller* g_controller = nullptr;
volatile std::sig_atomic_t g_shutdown_requested = 0;

struct AttemptResult {
    int exit_code;
    bool retryable{false};
};

void handleSignal(int) {
    g_shutdown_requested = 1;
    if (g_controller != nullptr) {
        g_controller->requestShutdown();
    }
}

void usage(const char* program) {
    std::cerr
        << "Usage: " << program << " [--fake] [--can INTERFACE --arm] [--cpu N] "
        << "[--rt-priority N] [--socket PATH] [--strict-rt] "
        << "[--payload-link LINK] [--payload-offset X Y Z] [--payload-com X Y Z] "
        << "[--friction-scale S] [--friction-slope A] "
        << "[--friction-velocity-limit V] "
        << "[--coulomb-friction J0 J1 J2 J3 J4 J5] "
        << "[--viscous-friction J0 J1 J2 J3 J4 J5] "
        << "[--no-gripper-calibration] [--startup-retries 0|1]\n"
        << "The real SocketCAN backend requires --arm, calibrates the gripper, "
           "then opens it to the soft limit and moves each arm joint +0.2 rad.\n"
        << "Default: retry once only for a transport timeout before the startup "
           "trajectory begins, after confirmed motor disable.\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool fake = true;
    bool allow_motor_enable = false;
    bool calibrate_gripper = true;
    bool strict_realtime = false;
    int startup_retries = 1;
    std::string can_interface = "can0";
    std::string socket_path = "/run/yam-controller/control.sock";
    std::string payload_link = "ee_link";
    std::array<double, 3> payload_offset{};
    std::array<double, 3> payload_com{};
    yam::ControllerConfig config = yam::ControllerConfig::yamDefaults();

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--fake") {
            fake = true;
        } else if (argument == "--can" && i + 1 < argc) {
            fake = false;
            can_interface = argv[++i];
        } else if (argument == "--arm") {
            allow_motor_enable = true;
        } else if (argument == "--no-gripper-calibration") {
            calibrate_gripper = false;
        } else if (argument == "--strict-rt") {
            strict_realtime = true;
        } else if (argument == "--startup-retries" && i + 1 < argc) {
            startup_retries = std::stoi(argv[++i]);
        } else if (argument == "--cpu" && i + 1 < argc) {
            config.realtime_cpu = std::stoi(argv[++i]);
        } else if (argument == "--rt-priority" && i + 1 < argc) {
            config.realtime_priority = std::stoi(argv[++i]);
        } else if (argument == "--socket" && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (argument == "--payload-link" && i + 1 < argc) {
            payload_link = argv[++i];
        } else if (argument == "--payload-offset" && i + 3 < argc) {
            for (double& value : payload_offset) {
                value = std::stod(argv[++i]);
            }
        } else if (argument == "--payload-com" && i + 3 < argc) {
            for (double& value : payload_com) {
                value = std::stod(argv[++i]);
            }
        } else if (argument == "--friction-scale" && i + 1 < argc) {
            config.friction_scale = std::stod(argv[++i]);
        } else if (argument == "--friction-slope" && i + 1 < argc) {
            config.friction_slope = std::stod(argv[++i]);
        } else if (argument == "--friction-velocity-limit" && i + 1 < argc) {
            config.friction_velocity_limit = std::stod(argv[++i]);
        } else if (argument == "--coulomb-friction" && i + 6 < argc) {
            for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
                config.coulomb_friction[joint] = std::stod(argv[++i]);
            }
        } else if (argument == "--viscous-friction" && i + 6 < argc) {
            for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
                config.viscous_friction[joint] = std::stod(argv[++i]);
            }
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (!fake && !allow_motor_enable) {
        std::cerr << "Refusing to open the real robot without explicit --arm\n";
        return 2;
    }
    if (startup_retries < 0 || startup_retries > 1) {
        std::cerr << "Startup retries must be 0 or 1\n";
        return 1;
    }
    const auto valid_coefficients = [](const yam::JointVector& values) {
        for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
            if (!std::isfinite(values[joint]) || values[joint] < 0.0) {
                return false;
            }
        }
        return values[yam::kDof - 1] == 0.0;
    };
    if (!std::isfinite(config.friction_scale) || config.friction_scale < 0.0 ||
        config.friction_scale > 1.0 || !std::isfinite(config.friction_slope) ||
        config.friction_slope <= 0.0 ||
        !std::isfinite(config.friction_velocity_limit) ||
        config.friction_velocity_limit <= 0.0 ||
        config.friction_velocity_limit > 1.5 ||
        !valid_coefficients(config.coulomb_friction) ||
        !valid_coefficients(config.viscous_friction)) {
        std::cerr << "Friction scale must be in [0, 1], slope must be positive, "
                     "velocity limit must be in (0, 1.5], and all six arm "
                     "coefficients must be finite and nonnegative\n";
        return 1;
    }

    // Each retry constructs a new backend/controller and IPC thread. Restore
    // the caller's scheduler first so IPC never inherits the RT control policy.
    const int initial_policy = sched_getscheduler(0);
    sched_param initial_parameters{};
    cpu_set_t initial_affinity{};
    if (initial_policy < 0 || sched_getparam(0, &initial_parameters) != 0 ||
        sched_getaffinity(0, sizeof(initial_affinity), &initial_affinity) != 0) {
        std::cerr << "Cannot capture scheduler state before controller startup\n";
        return 5;
    }
    auto run_attempt = [&]() -> AttemptResult {
        std::unique_ptr<yam::RobotIo> robot_io;
        if (fake) {
            robot_io = yam::makeFakeRobotIo(config.control_period_s);
        } else {
#ifdef YAM_HAS_SOCKETCAN
            yam::GripperCalibration gripper_calibration;
            if (calibrate_gripper) {
                std::string calibration_error;
                if (!yam::calibrateGripper(
                        can_interface, yam::GripperCalibrationConfig{},
                        gripper_calibration, calibration_error)) {
                    std::cerr << "Gripper calibration failed: "
                              << calibration_error << '\n';
                    return {3};
                }
            }
            robot_io = yam::makeSocketCanRobotIo(
                can_interface, config.maximum_feedback_age_s,
                gripper_calibration);
#else
            std::cerr << "This build does not include SocketCAN support\n";
            return {2};
#endif
        }

        std::unique_ptr<yam::DynamicsModel> dynamics =
            yam::makeFixedRneaDynamics(payload_com);

        config.open_gripper_on_startup = !fake && calibrate_gripper;
        config.offset_arm_on_startup = !fake;
        yam::Controller controller(config, std::move(robot_io), std::move(dynamics));
        std::string error;
        const robot_control::RigidTransform parent_to_payload{
            .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            .translation = payload_offset,
        };
        const robot_control::InertialProperties initial_payload{
            .mass_kg = 0.0,
            .center_of_mass_m = payload_com,
            .inertia_kg_m2 = {},
        };
        if (!controller.configurePayloadAttachment(
                payload_link, parent_to_payload, initial_payload, error)) {
            std::cerr << "Failed to configure payload attachment: " << error << '\n';
            return {3};
        }
        yam::UnixSocketServer ipc_server(socket_path, controller);
        if (!ipc_server.open(error)) {
            std::cerr << "Failed to open controller IPC: " << error << '\n';
            return {4};
        }
        // Create the IPC thread before the caller becomes SCHED_FIFO and moves to
        // the reserved CPU. The new thread therefore retains normal scheduling on
        // the housekeeping mask inherited from systemd.
        std::jthread ipc_thread([&ipc_server](std::stop_token stop_token) {
            ipc_server.run(stop_token);
        });

        g_controller = &controller;
        std::signal(SIGINT, handleSignal);
        std::signal(SIGTERM, handleSignal);
        if (!fake && !controller.prepareRealtime(strict_realtime)) {
            std::cerr << "Failed to prepare real-time controller thread\n";
            return {5};
        }
        if (!controller.arm(error)) {
            std::cerr << "Failed to arm controller backend: " << error << '\n';
            if (!controller.disableConfirmed()) {
                std::cerr << "Motor disable unconfirmed: mask="
                          << controller.disableUnconfirmedMask() << '\n';
                return {7};
            }
            return {6};
        }
        const int result = controller.run(strict_realtime);
        if (result != 0) {
            std::cerr << "Controller exited: result=" << result
                      << " state=" << static_cast<unsigned>(controller.state())
                      << " fault=" << static_cast<unsigned>(controller.fault()) << '\n';
        }
        if (result != 0) {
            const auto diagnostics = controller.ioDiagnostics();
            std::cerr << "Controller transport diagnostic: io_fault="
                      << static_cast<unsigned>(controller.ioFault())
                      << " last_missing_joint=" << diagnostics.last_missing_joint + 1
                      << " last_cycle_ns=" << diagnostics.last_cycle_duration_ns
                      << " feedback_age_ns=";
            for (auto age : diagnostics.feedback_age_ns) std::cerr << age << ' ';
            std::cerr << " command_attempts=";
            for (auto count : diagnostics.command_attempts) std::cerr << count << ' ';
            std::cerr << " disable_unconfirmed_mask="
                      << diagnostics.disable_unconfirmed_mask << '\n';
        }
        g_controller = nullptr;
        ipc_thread.request_stop();
        ipc_thread.join();
        ipc_server.close();
        controller.disarm();
        if (!controller.disableConfirmed()) {
            std::cerr << "Controller stopped, but motor disable is unconfirmed: mask="
                      << controller.disableUnconfirmedMask() << '\n';
            return {7};
        }
        return {result, controller.startupRetryAllowed()};
    };
    for (int attempt = 0; ; ++attempt) {
        const AttemptResult result = run_attempt();
        if (!result.retryable || attempt >= startup_retries || g_shutdown_requested) {
            return result.exit_code;
        }
        if (sched_setscheduler(0, initial_policy, &initial_parameters) != 0 ||
            sched_setaffinity(0, sizeof(initial_affinity), &initial_affinity) != 0) {
            std::cerr << "Cannot restore scheduler for startup retry; motors remain disabled\n";
            return 5;
        }
        std::cerr << "Retrying controller startup once after transport timeout "
                     "before startup motion; all motor disables confirmed\n";
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (g_shutdown_requested) return result.exit_code;
    }

}
