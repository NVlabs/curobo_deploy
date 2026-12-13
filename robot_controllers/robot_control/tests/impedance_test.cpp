// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_control/dynamics.hpp"
#include "robot_control/impedance.hpp"

#include <cassert>
#include <cmath>
#include <memory>

namespace {

class ConstantDynamics final : public robot_control::DynamicsModel<2> {
public:
    bool gravity(
        const robot_control::JointVector<2>&,
        robot_control::JointVector<2>& output) noexcept override {
        output = {10.0, -4.0};
        return true;
    }

    bool inverseDynamics(
        const robot_control::JointVector<2>&,
        const robot_control::JointVector<2>&,
        const robot_control::JointVector<2>&,
        robot_control::JointVector<2>& output) noexcept override {
        output = {100.0, -40.0};
        return true;
    }

    bool updateLinkMass(std::string_view, double) noexcept override { return true; }
    bool updateAttachedPayload(
        const robot_control::AttachedPayload&) noexcept override {
        return true;
    }
    bool findLink(
        std::string_view,
        robot_control::LinkId&) const noexcept override {
        return false;
    }
};

}  // namespace

int main() {
    robot_control::ImpedanceConfig<2> config{
        .tracking_kp = {10.0, 4.0},
        .tracking_kd = {1.0, 0.2},
        .freedrive_damping = {0.5, 0.1},
        .feedforward_scale = {1.0, 1.0},
        // Nonzero coefficients remain inert while friction_scale is zero.
        .coulomb_friction = {0.3, 0.2},
        .viscous_friction = {0.1, 0.4},
        .freedrive_enabled = {true, false},
        .feedforward_enabled = {true, false},
        .payload = {.parent_link = 0},
        .control_period_s = 0.004,
        .payload_min_kg = 0.0,
        .payload_max_kg = 5.0,
        .payload_mass_rate_kg_s = 1.0,
        .feedforward_ramp_duration_s = 0.0,
        .friction_slope = 15.0,
        .friction_scale = 0.0,
        .friction_velocity_limit = 0.2,
    };
    auto dynamics = std::make_unique<robot_control::ZeroDynamics<2>>();
    robot_control::JointImpedanceController<2> controller(config, std::move(dynamics));

    robot_control::ImpedanceInput<2> input{
        .measured_position = {0.1, 0.1},
        .measured_velocity = {0.2, 0.2},
        .desired_position = {0.3, -0.02},
        .desired_velocity = {0.4, 0.0},
        .desired_acceleration = {3.0, -2.0},
        .requested_payload_mass_kg = 1.0,
        .mode = robot_control::ImpedanceMode::kTracking,
    };
    robot_control::ImpedanceOutput<2> output;
    assert(controller.step(input, output));
    assert(std::abs(output.predicted_effort[0] - 2.2) < 1e-12);
    assert(output.applied_payload_mass_kg > 0.0);
    assert(output.applied_payload_mass_kg < 1.0);

    // A 500 g change takes 125 control ticks (0.5 s), in either direction.
    robot_control::JointImpedanceController<2> payload_ramp(
        config, std::make_unique<robot_control::ZeroDynamics<2>>());
    auto payload_input = input;
    payload_input.requested_payload_mass_kg = .5;
    for (int tick = 1; tick <= 125; ++tick) {
        assert(payload_ramp.step(payload_input, output));
        assert(std::abs(output.applied_payload_mass_kg - tick * .004) < 1e-12);
    }
    for (int tick = 0; tick < 10; ++tick) {
        assert(payload_ramp.step(payload_input, output));
        assert(std::abs(output.applied_payload_mass_kg - .5) < 1e-12);
    }
    payload_input.requested_payload_mass_kg = 0.;
    for (int tick = 1; tick <= 125; ++tick) {
        assert(payload_ramp.step(payload_input, output));
        assert(std::abs(output.applied_payload_mass_kg - (.5 - tick * .004)) < 1e-12);
    }
    // Reversing a partial ramp starts from the applied mass, never a jump.
    payload_input.requested_payload_mass_kg = .5;
    for (int tick = 0; tick < 25; ++tick) assert(payload_ramp.step(payload_input, output));
    payload_input.requested_payload_mass_kg = 0.;
    assert(payload_ramp.step(payload_input, output));
    assert(std::abs(output.applied_payload_mass_kg - .096) < 1e-12);

    input.mode = robot_control::ImpedanceMode::kFreedrive;
    assert(controller.step(input, output));
    assert(output.command.kp[0] == 0.0);
    assert(output.command.position[0] == input.measured_position[0]);
    assert(std::abs(output.predicted_effort[0] + 0.1) < 1e-12);
    assert(output.command.position[1] == input.desired_position[1]);
    assert(output.command.kp[1] == config.tracking_kp[1]);

    config.feedforward_enabled = {true, true};
    config.feedforward_ramp_duration_s = 0.008;
    robot_control::JointImpedanceController<2> ramped(
        config, std::make_unique<ConstantDynamics>());
    input.mode = robot_control::ImpedanceMode::kTracking;
    assert(ramped.step(input, output));
    assert(std::abs(output.command.feedforward[0] - 5.0) < 1e-12);
    assert(std::abs(output.command.feedforward[1] - (-2.0)) < 1e-12);
    assert(!ramped.feedforwardRampComplete());
    assert(ramped.step(input, output));
    assert(std::abs(output.command.feedforward[0] - 10.0) < 1e-12);
    assert(std::abs(output.command.feedforward[1] - (-4.0)) < 1e-12);
    assert(ramped.feedforwardRampComplete());
    ramped.resetFeedforwardRamp();
    assert(!ramped.feedforwardRampComplete());
    assert(ramped.step(input, output));
    assert(std::abs(output.command.feedforward[0] - 5.0) < 1e-12);

    config.feedforward_ramp_duration_s = 0.0;
    config.feedforward_enabled = {true, false};
    config.friction_slope = 15.0;
    config.friction_scale = 0.5;
    robot_control::JointImpedanceController<2> friction(
        config, std::make_unique<ConstantDynamics>());
    input.measured_velocity = {0.2, -0.3};
    assert(friction.step(input, output));
    const double expected_friction_0 =
        0.5 * (0.3 * std::tanh(15.0 * 0.2) + 0.1 * 0.2);
    assert(std::abs(output.gravity_feedforward[0] - 10.0) < 1e-12);
    assert(std::abs(output.friction_feedforward[0] - expected_friction_0) < 1e-12);
    assert(std::abs(
        output.command.feedforward[0] - (10.0 + expected_friction_0)) < 1e-12);
    // Joint 1 has feedforward disabled, so neither gravity nor friction leaks in.
    assert(output.command.feedforward[1] == 0.0);

    input.measured_velocity[0] = 0.8;
    assert(friction.step(input, output));
    assert(std::abs(output.friction_feedforward[0] - expected_friction_0) < 1e-12);

    config.friction_scale = 1.1;
    robot_control::JointImpedanceController<2> invalid_friction(
        config, std::make_unique<ConstantDynamics>());
    assert(!invalid_friction.valid());
    return 0;
}
