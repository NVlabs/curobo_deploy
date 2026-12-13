// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_control/safety.hpp"

#include <cassert>
#include <limits>

namespace {

robot_control::SafetyConfig<2> config() {
    robot_control::SafetyConfig<2> result;
    for (auto& limit : result.limits) {
        limit = {
            .hard_min = -1.0,
            .hard_max = 1.0,
            .soft_min = -0.9,
            .soft_max = 0.9,
            .max_velocity = 2.0,
            .max_effort = 10.0,
            .max_following_error = 0.2,
            .max_effort_residual = 3.0,
        };
    }
    return result;
}

}  // namespace

int main() {
    for (const double speed : {3.0, 3.01, -3.01, 4.99, 5.0, -5.0}) {
        auto cfg = config();
        for (auto& limit : cfg.limits) {
            limit.max_velocity = 3.0;
            limit.hard_velocity = 5.0;
        }
        robot_control::SafetySupervisor<2> policy(cfg);
        robot_control::SafetyTick<2> input;
        input.measured_velocity[0] = speed;
        const auto expected = std::abs(speed) >= 5.0
            ? robot_control::SafetyAction::kDisableActuators
            : std::abs(speed) > 3.0 ? robot_control::SafetyAction::kBeginControlledStop
                                   : robot_control::SafetyAction::kContinue;
        assert(policy.evaluate(input) == expected);
        input.measured_velocity[1] = 5.1;
        assert(policy.evaluate(input) == robot_control::SafetyAction::kDisableActuators);
    }
    robot_control::SafetySupervisor<2> supervisor(config());
    supervisor.feedbackReceived();
    assert(supervisor.state() == robot_control::ControlState::kHolding);
    assert(supervisor.activate(robot_control::ControlMode::kTracking));

    robot_control::SafetyTick<2> tick;
    tick.measured_position = {0.0, 0.0};
    tick.desired_position = {0.1, 0.1};
    tick.check_following_error = true;
    assert(supervisor.evaluate(tick) == robot_control::SafetyAction::kContinue);

    tick.desired_position[0] = 0.3;
    assert(supervisor.evaluate(tick) == robot_control::SafetyAction::kBeginControlledStop);
    assert(supervisor.state() == robot_control::ControlState::kProtectiveStop);
    assert(supervisor.fault() == robot_control::FaultCode::kFollowingError);

    robot_control::SafetySupervisor<2> hard_fault(config());
    hard_fault.feedbackReceived();
    tick = {};
    tick.measured_position = {1.01, 0.0};
    tick.desired_position = {0.0, 0.0};
    assert(hard_fault.evaluate(tick) == robot_control::SafetyAction::kDisableActuators);
    assert(hard_fault.state() == robot_control::ControlState::kFault);

    robot_control::SafetySupervisor<2> timeout(config());
    timeout.feedbackReceived();
    assert(timeout.feedbackMissed() == robot_control::SafetyAction::kContinue);
    assert(timeout.feedbackMissed() == robot_control::SafetyAction::kDisableActuators);

    robot_control::SafetySupervisor<2> collision(config());
    collision.feedbackReceived();
    tick = {};
    tick.desired_position = {0.0, 0.0};
    tick.measured_effort = {4.0, 0.0};
    tick.check_effort_residual = true;
    assert(collision.evaluate(tick) == robot_control::SafetyAction::kContinue);
    assert(collision.evaluate(tick) == robot_control::SafetyAction::kContinue);
    assert(collision.evaluate(tick) == robot_control::SafetyAction::kBeginControlledStop);
    assert(collision.fault() == robot_control::FaultCode::kEffortResidual);

    robot_control::SafetySupervisor<2> phased(config());
    phased.feedbackReceived();
    for (int i = 0; i < 3; ++i) {
        tick.check_effort_residual = false;
        assert(phased.evaluate(tick) == robot_control::SafetyAction::kContinue);
        tick.check_effort_residual = true;
        assert(phased.evaluate(tick) == (i == 2
            ? robot_control::SafetyAction::kBeginControlledStop
            : robot_control::SafetyAction::kContinue));
    }
    robot_control::SafetySupervisor<2> command_limit(config());
    tick = {};
    tick.check_command_effort = true;
    tick.predicted_effort[0] = 10.01;
    assert(command_limit.evaluate(tick) == robot_control::SafetyAction::kDisableActuators);
    assert(command_limit.fault() == robot_control::FaultCode::kExcessEffort);
    // Opting out of the telemetry magnitude trip must not weaken other
    // robots' defaults or suppress invalid data / actual hardware errors.
    auto clamp_config = config();
    clamp_config.check_measured_effort = false;
    robot_control::SafetySupervisor<2> clamp_only(clamp_config);
    robot_control::SafetySupervisor<2> measured_limit(config());
    tick = {};
    tick.measured_effort[0] = 100;
    assert(clamp_only.evaluate(tick) == robot_control::SafetyAction::kContinue);
    assert(measured_limit.evaluate(tick) == robot_control::SafetyAction::kDisableActuators);
    assert(measured_limit.fault() == robot_control::FaultCode::kExcessEffort);
    tick.measured_effort[0] = std::numeric_limits<double>::quiet_NaN();
    assert(clamp_only.evaluate(tick) == robot_control::SafetyAction::kDisableActuators);
    assert(clamp_only.fault() == robot_control::FaultCode::kHardwareFault);
    return 0;
}
