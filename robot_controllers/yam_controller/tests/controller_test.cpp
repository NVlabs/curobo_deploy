// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"
#include "yam_controller/command_effort_limiter.hpp"
#include "yam_controller/controller.hpp"
#include "yam_controller/dynamics.hpp"
#include "yam_controller/hardware_layout.hpp"
#include "yam_controller/robot_io.hpp"
#include "yam_controller/types.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <iostream>
#include <limits>
#include <string>
#include <thread>

namespace {

class RecordingRobotIo final : public yam::RobotIo {
public:
    RecordingRobotIo() { sample_.position[yam::kDof - 1] = -0.02; }

    bool arm(
        const yam::ArmRequest& request,
        yam::JointSample& initial_sample,
        std::string&) override {
        armed_ = true;
        arm_request_ = request;
        initial_sample = sample_;
        return true;
    }
    void disarm() noexcept override { armed_ = false; }
    bool read(yam::JointSample& sample) noexcept override {
        if (fail_read_) {
            return false;
        }
        sample = sample_;
        return armed_;
    }
    bool write(
        const yam::JointCommand& command,
        std::uint64_t) noexcept override {
        if (fail_write_) {
            return false;
        }
        last_command_ = command;
        ++write_count_;
        return armed_;
    }
    [[nodiscard]] bool armed() const noexcept override { return armed_; }
    [[nodiscard]] bool disableConfirmed() const noexcept override {
        return !armed_ && disable_confirmed_;
    }
    [[nodiscard]] bool requiresRealtimePreparation() const noexcept override {
        return require_realtime_;
    }
    [[nodiscard]] yam::RobotIoFault fault() const noexcept override {
        return fault_;
    }
    yam::JointVector estimateCommandEffort(
        const yam::JointCommand& command,
        const yam::JointSample& sample) const noexcept override {
        if (!quantized_) {
            return RobotIo::estimateCommandEffort(command, sample);
        }
        yam::JointVector effort{};
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            effort[joint] = yam::hardware::motorCommandEffort(
                joint, command, sample.position[joint], sample.velocity[joint]);
        }
        return effort;
    }

    yam::JointSample sample_{};
    yam::JointCommand last_command_{};
    yam::ArmRequest arm_request_{};
    std::size_t write_count_{0};
    yam::RobotIoFault fault_{yam::RobotIoFault::kNone};
    bool fail_write_{false};
    bool fail_read_{false};
    bool require_realtime_{false};
    bool quantized_{false};
    bool disable_confirmed_{true};

private:
    bool armed_{false};
};

class ConstantDynamics final : public yam::DynamicsModel {
public:
    bool gravity(
        const yam::JointVector&,
        yam::JointVector& output) noexcept override {
        output.fill(0.0);
        output[0] = 8.0;
        return true;
    }
    bool inverseDynamics(
        const yam::JointVector& position,
        const yam::JointVector&,
        const yam::JointVector&,
        yam::JointVector& output) noexcept override {
        return gravity(position, output);
    }
    bool updateLinkMass(std::string_view, double mass) noexcept override {
        payload_mass = mass;
        return true;
    }
    bool updateAttachedPayload(
        const robot_control::AttachedPayload& payload) noexcept override {
        payload_mass = payload.inertia.mass_kg;
        return true;
    }
    bool findLink(
        std::string_view,
        robot_control::LinkId&) const noexcept override {
        return false;
    }
    double payload_mass{0.0};
};

}  // namespace

int main() {
    // Retry only a pre-motion startup transport timeout with confirmed disable.
    for (int scenario = 0; scenario < 6; ++scenario) {
        auto cfg = yam::ControllerConfig::yamDefaults();
        cfg.offset_arm_on_startup = scenario != 5;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* robot = io.get();
        yam::Controller ctrl(cfg, std::move(io), yam::makeZeroDynamics());
        std::string error;
        assert(ctrl.arm(error));
        assert(!ctrl.startupRetryAllowed());
        auto now = yam::monotonicNowNs();
        if (scenario == 1) {
            now += 50'000'000ULL;
            assert(ctrl.step(now));  // Startup trajectory has begun.
        }
        if (scenario == 2) robot->disable_confirmed_ = false;
        if (scenario == 3) ctrl.requestShutdown();
        robot->fail_read_ = true;
        robot->fault_ = scenario == 4 ? yam::RobotIoFault::kTransportError
                                     : yam::RobotIoFault::kFeedbackStale;
        assert(!ctrl.step(now + 4'000'000ULL));
        assert(ctrl.state() == yam::ControllerState::kFault);
        assert(ctrl.startupRetryAllowed() == (scenario == 0));
    }

    // Explicit reset is a one-shot RT operation, not rearm or trajectory replay.
    for (int scenario = 0; scenario < 13; ++scenario) {
        auto cfg = yam::ControllerConfig::yamDefaults();
        if (scenario == 9) cfg.stop_duration_s = 1.0;  // Settled, but brake still active.
        auto io = std::make_unique<RecordingRobotIo>();
        auto* robot = io.get();
        yam::Controller ctrl(cfg, std::move(io), yam::makeZeroDynamics());
        std::string error;
        assert(ctrl.arm(error));
        auto now = yam::monotonicNowNs();
        assert(ctrl.step(now));
        assert(!ctrl.requestFaultReset(1, now, now, error));  // Holding is not a fault.
        yam::CubicBSplineCommandV2 free;
        free.sequence = 1;
        free.control_mode = yam::ControlMode::kFreedrive;
        free.speed_scale = 0.0;
        free.generated_monotonic_ns = now;
        free.start_monotonic_ns = now;
        free.valid_until_monotonic_ns = now + 100'000'000ULL;
        assert(ctrl.submitCommand(free, now, error));
        for (int i = 0; i < 150; ++i) {
            now += 4'000'000ULL;
            assert(ctrl.step(now));
        }
        assert(ctrl.state() == yam::ControllerState::kProtectiveStop);
        assert(ctrl.fault() == yam::FaultCode::kCommandExpired);
        assert(!ctrl.requestFaultReset(1, now, now, error));  // Replay.
        assert(!ctrl.requestFaultReset(2, now - 600'000'000ULL, now, error));
        assert(!ctrl.requestFaultReset(2, now + 1, now, error));
        if (scenario != 12) assert(ctrl.requestFaultReset(2, now, now, error));
        if (scenario == 1) robot->sample_.velocity[0] = .03;
        if (scenario == 2) robot->sample_.motor_error[0] = 1;
        if (scenario == 3) robot->sample_.effort[0] = std::numeric_limits<double>::quiet_NaN();
        if (scenario == 4) robot->sample_.position[0] = cfg.limits[0].soft_max + .001;
        if (scenario == 5) {
            robot->fail_read_ = true;
            robot->fault_ = yam::RobotIoFault::kFeedbackTimeout;
        }
        if (scenario == 6) now += 600'000'000ULL;  // Request expires before RT application.
        if (scenario == 7) robot->sample_.velocity[6] = .003;
        if (scenario == 8) {
            robot->sample_.reported_velocity[0] = .03;
            robot->sample_.has_reported_velocity = true;
        }
        if (scenario == 10) robot->sample_.position[0] += .003;
        if (scenario == 11) robot->sample_.position[6] += .0003;
        if (scenario == 12) {
            // Each step is below tolerance; cumulative motion must still block.
            for (int i = 0; i < 30; ++i) {
                robot->sample_.position[0] += .0001;
                now += 4'000'000ULL;
                assert(ctrl.step(now));
            }
            assert(ctrl.requestFaultReset(2, now, now, error));
        }
        yam::JointStateV2 state;
        while (ctrl.pollState(state)) {}
        now += 4'000'000ULL;
        static_cast<void>(ctrl.step(now));
        while (ctrl.pollState(state)) {}
        if (scenario == 0 || scenario == 1 || scenario == 7 || scenario == 8) {
            assert(ctrl.state() == yam::ControllerState::kHolding);
            assert(ctrl.fault() == yam::FaultCode::kNone);
            assert(robot->armed());
            assert(robot->last_command_.position == robot->sample_.position);
            assert(state.accepted_command_sequence == 2);
            assert(state.applied_command_sequence == 2);
            assert(state.active_control_mode == yam::ControlMode::kTrackCubic);
            // A fresh command is allowed, but the expired one never resumes.
            free.sequence = 3;
            free.generated_monotonic_ns = now;
            free.start_monotonic_ns = now;
            free.valid_until_monotonic_ns = now + 1'000'000'000ULL;
            assert(ctrl.submitCommand(free, now, error));
        } else {
            assert(ctrl.state() != yam::ControllerState::kHolding);
            assert(state.applied_command_sequence != 2);
            if (scenario == 2 || scenario == 3) {
                assert(ctrl.state() == yam::ControllerState::kFault);
                assert(!robot->armed());
                assert(!ctrl.requestFaultReset(3, now, now, error));
            } else if (scenario != 4) {
                robot->fail_read_ = false;
                robot->fault_ = yam::RobotIoFault::kNone;
                robot->sample_.velocity = {};
                robot->sample_.reported_velocity = {};
                for (int i = 0; i < 200; ++i) {
                    now += 4'000'000ULL;
                    static_cast<void>(ctrl.step(now));
                }
                assert(ctrl.state() == yam::ControllerState::kProtectiveStop);
                assert(robot->armed());  // Failed request never fires later.
                assert(ctrl.requestFaultReset(3, now, now, error));
                assert(ctrl.step(now + 4'000'000ULL));
                assert(ctrl.state() == yam::ControllerState::kHolding);
            }
        }
    }
    // A stationary constant command is complete on the next control tick,
    // without losing its payload update. Recheck fresh measured feedback and
    // never skip a path merely because its endpoints coincide.
    for (int scenario = 0; scenario < 7; ++scenario) {
        auto cfg = yam::ControllerConfig::yamDefaults();
        auto io = std::make_unique<RecordingRobotIo>();
        auto* robot = io.get();
        if (scenario == 4) robot->sample_.position[6] = -.045;
        if (scenario == 6) robot->sample_.position[6] = 0.;
        auto dynamics = std::make_unique<ConstantDynamics>();
        auto* model = dynamics.get();
        yam::Controller ctrl(cfg, std::move(io), std::move(dynamics));
        std::string error;
        assert(ctrl.arm(error));
        auto now = yam::monotonicNowNs();
        assert(ctrl.step(now));
        yam::CubicBSplineCommandV2 command;
        command.sequence = 1;
        command.generated_monotonic_ns = now;
        command.start_monotonic_ns = now + 50'000'000ULL;
        command.valid_until_monotonic_ns = now + 3'000'000'000ULL;
        command.num_control_points = 7;
        command.knot_dt_s = .25;
        command.speed_scale = 1.0;
        command.payload_mass_kg = .1;
        for (std::size_t i = 0; i < command.num_control_points; ++i)
            for (std::size_t joint = 0; joint < yam::kDof; ++joint)
                command.control_points[i][joint] = robot->sample_.position[joint];
        if (scenario == 3) command.control_points[3][0] += .005;
        if (scenario == 4 || scenario == 6) {
            // Full-stroke open/close commands start at 0.5 seconds, then
            // retime to the gripper's 0.2 m/s cap without changing the arm.
            command.knot_dt_s = .5 / 4.;
            for (std::size_t i = 3; i < 7; ++i)
                command.control_points[i][6] = scenario == 4 ? 0. : -.045;
            const auto built = yam::TrajectoryBuilder(cfg).build(
                command, yam::KinematicState{.position = robot->sample_.position});
            assert(built.ok);
            std::cout << "Gripper requested=0.5s validated=" << built.trajectory.durationS() << "s\n" << std::flush;
            assert(built.trajectory.durationS() > .5);
            assert(built.trajectory.durationS() < 1.5);
            for (const auto& segment : built.trajectory.segments) {
                if (segment.duration_s <= 0.) continue;
                for (int tick = 0; tick <= 1000; ++tick) {
                    const auto state = segment.evaluate(segment.duration_s * tick / 1000.);
                    assert(std::abs(state.velocity[6]) <= .2 + 1.e-10);
                    assert(std::abs(state.acceleration[6]) <= cfg.limits[6].max_acceleration + 1.e-10);
                }
            }
            command.speed_scale = .5;
            const auto slow = yam::TrajectoryBuilder(cfg).build(
                command, yam::KinematicState{.position = robot->sample_.position});
            assert(slow.ok);
            assert(std::abs(slow.trajectory.durationS() - 2 * built.trajectory.durationS()) < 1e-9);
            command.speed_scale = 1.;
        }
        assert(ctrl.submitCommand(command, now, error));
        if (scenario == 1) robot->sample_.position[6] += .002;
        if (scenario == 2) robot->sample_.velocity[6] = .003;
        if (scenario == 5) robot->sample_.velocity[0] = .03;
        now += 4'000'000ULL;
        assert(ctrl.step(now));
        yam::JointStateV2 state, latest;
        while (ctrl.pollState(state)) latest = state;
        if (scenario == 0) {
            assert(latest.accepted_command_sequence == command.sequence);
            assert(latest.applied_command_sequence == command.sequence);
            assert(ctrl.state() == yam::ControllerState::kHolding);
            assert(model->payload_mass > 0.0);
            assert(std::abs(robot->last_command_.position[6] + .02) < 1e-9);
        } else {
            assert(latest.applied_command_sequence != command.sequence);
        }
        ctrl.disarm();
    }
    // Retiming must reach execution, not just offline admission: completion
    // follows the admitted duration rather than the original ten milliseconds.
    {
        const auto cfg = yam::ControllerConfig::yamDefaults();
        auto io = std::make_unique<RecordingRobotIo>();
        auto* robot = io.get();
        yam::Controller ctrl(cfg, std::move(io), std::make_unique<ConstantDynamics>());
        std::string error;
        assert(ctrl.arm(error));
        std::uint64_t now = 1'000'000'000ULL;
        assert(ctrl.step(now));
        yam::SampledTrajectoryCommandV2 command;
        command.sequence = 1;
        command.generated_monotonic_ns = now;
        command.start_monotonic_ns = now + 20'000'000ULL;
        command.valid_until_monotonic_ns = now + 5'000'000'000ULL;
        command.num_samples = 2;
        command.segment_dt_s[0] = .01;
        command.position[1][0] = .1;
        command.position[0][6] = command.position[1][6] = -.02;
        yam::KinematicState initial;
        initial.position[6] = -.02;
        const auto built = yam::TrajectoryBuilder(cfg).build(command, initial);
        assert(built.ok && built.trajectory.durationS() > .02);
        assert(ctrl.submitCommand(command, now, error));
        const auto end = command.start_monotonic_ns +
            static_cast<std::uint64_t>(built.trajectory.durationS() * 1.e9);
        bool tracked_past_requested_end = false;
        while (now < end + 20'000'000ULL) {
            robot->sample_.position = robot->last_command_.position;
            robot->sample_.velocity = robot->last_command_.velocity;
            now += 4'000'000ULL;
            assert(ctrl.step(now));
            if (now > command.start_monotonic_ns + 10'000'000ULL && now < end)
                tracked_past_requested_end |= ctrl.state() == yam::ControllerState::kTracking;
            yam::JointStateV2 discarded;
            while (ctrl.pollState(discarded)) {}
        }
        assert(tracked_past_requested_end);
        assert(ctrl.state() == yam::ControllerState::kHolding);
        assert(std::abs(robot->last_command_.position[0] - .1) < 1.e-9);
        ctrl.disarm();
    }
    // Online sampled replacement while Tracking uses the predicted outgoing
    // reference (q/v/a) at the scheduled handoff, not measured tracking error.
    {
        auto cfg=yam::ControllerConfig::yamDefaults();
        auto io=std::make_unique<RecordingRobotIo>();
        auto* robot=io.get();
        yam::Controller ctrl(cfg,std::move(io),std::make_unique<ConstantDynamics>());
        std::string error;
        assert(ctrl.arm(error));
        std::uint64_t now=1'000'000'000ULL;
        assert(ctrl.step(now));
        yam::SampledTrajectoryCommandV2 first;
        first.sequence=1; first.generated_monotonic_ns=now;
        first.start_monotonic_ns=now+20'000'000ULL;
        first.valid_until_monotonic_ns=now+4'000'000'000ULL;
        first.num_samples=2; first.speed_scale=1.; first.segment_dt_s[0]=2.;
        first.position[1][0]=.1;
        first.position[0][6]=first.position[1][6]=-.02;
        yam::KinematicState initial; initial.position[6]=-.02;
        const auto original=yam::TrajectoryBuilder(cfg).build(first,initial);
        assert(original.ok && ctrl.submitCommand(first,now,error));
        for(int i=0;i<50;++i) {
            robot->sample_.position=robot->last_command_.position;
            robot->sample_.velocity=robot->last_command_.velocity;
            now+=4'000'000ULL; assert(ctrl.step(now));
            yam::JointStateV2 discarded; while(ctrl.pollState(discarded)) {}
        }
        assert(ctrl.state()==yam::ControllerState::kTracking);
        auto next=first; next.sequence=2; next.generated_monotonic_ns=now;
        next.start_monotonic_ns=now+20'000'000ULL;
        const auto handoff=original.trajectory.evaluateAt(next.start_monotonic_ns);
        next.segment_dt_s[0]=1.8;
        for(std::size_t j=0;j<yam::kDof;++j) {
            next.position[0][j]=handoff.position[j];
            next.velocity[0][j]=handoff.velocity[j];
            next.acceleration[0][j]=handoff.acceleration[j];
        }
        assert(ctrl.submitCommand(next,now,error));
        for(int i=0;i<510;++i) {
            robot->sample_.position=robot->last_command_.position;
            robot->sample_.velocity=robot->last_command_.velocity;
            now+=4'000'000ULL; assert(ctrl.step(now));
            yam::JointStateV2 discarded; while(ctrl.pollState(discarded)) {}
        }
        assert(ctrl.state()==yam::ControllerState::kHolding);
        assert(std::abs(robot->last_command_.position[0]-.1)<1e-9);
        ctrl.disarm();
    }
    // Close with/without contact, then hand off using published command state.
    // Contact changes the validation reference, not the requested close target.
    for (bool contact : {false, true}) {
        auto cfg = yam::ControllerConfig::yamDefaults();
        cfg.gripper_contact_effort = 0.1;
        cfg.limits[6].max_start_position_error = 0.002;
        cfg.limits[0].max_start_position_error = 0.01;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* robot = io.get();
        yam::Controller ctrl(cfg, std::move(io), std::make_unique<ConstantDynamics>());
        std::string error;
        assert(ctrl.arm(error));
        std::uint64_t now = 1'000'000'000ULL;
        assert(ctrl.step(now));
        auto command = [&](std::uint64_t sequence, double start, double goal) {
            yam::SampledTrajectoryCommandV2 cmd;
            cmd.sequence = sequence;
            cmd.generated_monotonic_ns = now;
            cmd.start_monotonic_ns = now + 20'000'000ULL;
            cmd.valid_until_monotonic_ns = now + 4'000'000'000ULL;
            cmd.num_samples = 2;
            cmd.speed_scale = 1.0;
            cmd.segment_dt_s[0] = 1.0;
            cmd.position[0][6] = start;
            cmd.position[1][6] = goal;
            return cmd;
        };
        assert(ctrl.submitCommand(command(1, -0.02, 0.0), now, error));
        for (int tick = 0; tick < 300; ++tick) {
            yam::JointStateV2 discarded;
            while (ctrl.pollState(discarded)) {}
            if (contact) robot->sample_.effort[6] = 0.2;
            else robot->sample_.position = robot->last_command_.position;
            now += 4'000'000ULL;
            assert(ctrl.step(now));
        }
        assert(ctrl.state() == yam::ControllerState::kHolding);
        yam::JointStateV2 state, latest;
        while (ctrl.pollState(state)) latest = state;
        const double hold = latest.command_position[6];
        assert(std::abs(hold - robot->last_command_.position[6]) < 1e-9);
        if (contact) assert(std::abs(hold - (-0.02 + cfg.gripper_hold_offset_m)) < 1e-9);
        auto invalid = command(2, hold - 0.01, hold - 0.01);
        assert(!ctrl.submitCommand(invalid, now, error));
        assert(error.find("start-position mismatch") != std::string::npos);
        auto arm_invalid = command(2, hold, hold);
        arm_invalid.position[0][0] = arm_invalid.position[1][0] = 0.3;
        assert(!ctrl.submitCommand(arm_invalid, now, error));
        assert(ctrl.submitCommand(command(2, hold, hold), now, error));
        for (int tick = 0; tick < 300; ++tick) {
            now += 4'000'000ULL;
            assert(ctrl.step(now));
        }
        assert(std::abs(robot->last_command_.position[6] - hold) < 1e-9);
        // Release remains a deliberate motion from the effective hold.
        assert(ctrl.submitCommand(command(3, hold, -0.04), now, error));
        robot->sample_.effort[6] = 0.0;
        for (int tick = 0; tick < 300; ++tick) {
            robot->sample_.position = robot->last_command_.position;
            now += 4'000'000ULL;
            assert(ctrl.step(now));
        }
        assert(std::abs(robot->last_command_.position[6] + 0.04) < 1e-9);
        ctrl.disarm();
    }
    // Calibrated defaults must produce friction feedforward at measured
    // velocity; the explicit identification/baseline opt-out must remove it.
    for (const bool disable_friction : {false, true}) {
        auto friction_config = yam::ControllerConfig::yamDefaults();
        if (disable_friction) friction_config.friction_scale = 0.0;
        friction_config.startup_feedforward_ramp_s = 0.0;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* recording = io.get();
        recording->sample_.velocity[0] = 0.1;
        yam::Controller friction_controller(
            friction_config, std::move(io), std::make_unique<ConstantDynamics>());
        std::string error;
        assert(friction_controller.arm(error));
        assert(friction_controller.step(1'000'000'000ULL));
        const double expected = 8.0 + (disable_friction ? 0.0 :
            0.526718188985334 * std::tanh(15.0 * 0.1));
        assert(std::abs(recording->last_command_.feedforward[0] - expected) < 1e-12);
        friction_controller.disarm();
    }
    yam::ControllerConfig config = yam::ControllerConfig::yamDefaults();
    assert(config.late_command_tolerance_s >= 3.0 * config.control_period_s);
    const yam::JointVector clamp_effort{20, 20, 20, 5, 5, 5, 5};
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        assert(config.limits[joint].max_effort == clamp_effort[joint]);
        assert(config.limits[joint].max_following_error ==
               (joint < yam::kArmDof ? 0.5 : 0.015));
    }
    // Both signs, all motors, packed CAN quantization and gripper conversion.
    // Only saturated joints change; ordinary commands remain byte-for-byte
    // equivalent at the MIT command boundary.
    for (const bool quantized : {false, true}) {
        RecordingRobotIo io;
        io.quantized_ = quantized;
        for (const double sign : {-1.0, 1.0}) {
            yam::JointCommand cmd{};
            cmd.position = io.sample_.position;
            cmd.kp.fill(80);
            cmd.kd.fill(1.5);
            const auto normal = cmd;
            static_cast<void>(yam::limitCommandEffort(io, io.sample_, clamp_effort, cmd));
            assert(cmd.position == normal.position);
            assert(cmd.velocity == normal.velocity);
            assert(cmd.kp == normal.kp);
            assert(cmd.kd == normal.kd);
            assert(cmd.feedforward == normal.feedforward);
            for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
                cmd.position[joint] += sign * (joint == 6 ? .005 : .2);
                cmd.feedforward[joint] = sign * clamp_effort[joint] * 2;
            }
            const auto requested = cmd;
            const auto bounded = yam::limitCommandEffort(io, io.sample_, clamp_effort, cmd);
            for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
                assert(std::isfinite(bounded[joint]));
                assert(std::abs(bounded[joint]) <= clamp_effort[joint]);
                assert(cmd.kp[joint] < requested.kp[joint]);
                assert(cmd.kd[joint] < requested.kd[joint]);
            }
            assert(cmd.position == requested.position);
            assert(cmd.velocity == requested.velocity);
            assert(bounded == io.estimateCommandEffort(cmd, io.sample_));
        }
    }
    {
        RecordingRobotIo io;
        yam::JointCommand invalid{};
        invalid.feedforward[0] = std::numeric_limits<double>::quiet_NaN();
        const auto estimate = yam::limitCommandEffort(io, io.sample_, clamp_effort, invalid);
        assert(!std::isfinite(estimate[0])); // Must remain visible to safety.
        invalid = {};
        auto invalid_limits = clamp_effort;
        invalid_limits[0] = std::numeric_limits<double>::quiet_NaN();
        assert(!std::isfinite(yam::limitCommandEffort(
            io, io.sample_, invalid_limits, invalid)[0]));
    }
    // Very large but finite feedforward requests are protocol-clipped. Bounded
    // fallback must clamp them too, rather than triggering an effort fault.
    for (const double sign : {-1.0, 1.0}) {
        RecordingRobotIo io;
        io.quantized_ = true;
        yam::JointCommand cmd{};
        cmd.position = io.sample_.position;
        cmd.kp.fill(80);
        cmd.kd.fill(1.5);
        cmd.feedforward.fill(sign * 1e100);
        const auto bounded = yam::limitCommandEffort(io, io.sample_, clamp_effort, cmd);
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            assert(std::abs(bounded[joint]) <= clamp_effort[joint]);
            assert(sign * bounded[joint] > 0);
            assert(cmd.kp[joint] == 0);
            assert(cmd.kd[joint] == 0);
        }
    }
    assert((config.tracking_kp == yam::JointVector{80.0, 80.0, 80.0, 20.0, 20.0, 20.0, 10.0}));
    assert((config.tracking_kd == yam::JointVector{5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5}));
    assert((config.torque_scale == yam::JointVector{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}));
    yam::Controller controller(
        config,
        yam::makeFakeRobotIo(config.control_period_s),
        yam::makeZeroDynamics());

    std::string error;
    assert(controller.arm(error));
    std::uint64_t now_ns = 1'000'000'000ULL;
    assert(controller.step(now_ns));
    assert(controller.state() == yam::ControllerState::kHolding);

    yam::CubicBSplineCommandV2 command;
    command.sequence = 1;
    command.generated_monotonic_ns = now_ns;
    command.start_monotonic_ns = now_ns + 20'000'000ULL;
    command.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
    command.num_control_points = 5;
    command.control_mode = yam::ControlMode::kTrackCubic;
    command.knot_dt_s = 0.5;
    command.speed_scale = 1.0;
    for (std::size_t point = 0; point < command.num_control_points; ++point) {
        command.control_points[point][0] = 0.02 * static_cast<double>(point);
    }
    assert(controller.submitCommand(command, now_ns, error));

    for (int tick = 0; tick < 300; ++tick) {
        now_ns += 4'000'000ULL;
        assert(controller.step(now_ns));
    }
    assert(controller.fault() == yam::FaultCode::kNone);

    yam::CubicBSplineCommandV2 freedrive;
    freedrive.sequence = 2;
    freedrive.generated_monotonic_ns = now_ns;
    freedrive.start_monotonic_ns = now_ns;
    freedrive.valid_until_monotonic_ns = now_ns + 1'000'000'000ULL;
    freedrive.control_mode = yam::ControlMode::kFreedrive;
    freedrive.speed_scale = 0.0;
    assert(controller.submitCommand(freedrive, now_ns, error));
    assert(controller.step(now_ns));
    assert(controller.state() == yam::ControllerState::kFreedrive);

    assert(!controller.submitCommand(freedrive, now_ns, error));
    controller.disarm();

    yam::ControllerConfig safeguard_config = yam::ControllerConfig::yamDefaults();
    // This fixture checks exact small-offset effort packing independently of
    // the deployed contact-hold distance.
    safeguard_config.gripper_hold_offset_m = 0.0001;
    safeguard_config.startup_feedforward_ramp_s = 0.008;
    safeguard_config.velocity_filter_window = 4;
    safeguard_config.velocity_deadband = 0.0;
    safeguard_config.mode_transition_s = 0.008;
    auto recording_io = std::make_unique<RecordingRobotIo>();
    RecordingRobotIo* recording = recording_io.get();
    yam::Controller safeguard_controller(
        safeguard_config,
        std::move(recording_io),
        std::make_unique<ConstantDynamics>());
    assert(safeguard_controller.arm(error));
    assert(recording->arm_request_.hold_kp == safeguard_config.tracking_kp);
    assert(recording->arm_request_.hold_kd == safeguard_config.tracking_kd);
    now_ns += 4'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(recording->write_count_ == 1);
    assert(std::abs(recording->last_command_.feedforward[0] - 4.0) < 1e-12);
    now_ns += 4'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(std::abs(recording->last_command_.feedforward[0] - 8.0) < 1e-12);

    recording->sample_.effort[yam::kDof - 1] = 5.5;
    now_ns += 4'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(safeguard_controller.fault() == yam::FaultCode::kNone);
    assert(std::abs(
        recording->last_command_.position[yam::kDof - 1] - (-0.0199)) < 1e-12);

    recording->sample_.effort[yam::kDof - 1] = 0.0;
    yam::CubicBSplineCommandV2 zero_velocity_tracking;
    zero_velocity_tracking.sequence = 1;
    zero_velocity_tracking.generated_monotonic_ns = now_ns;
    zero_velocity_tracking.start_monotonic_ns = now_ns + 20'000'000ULL;
    zero_velocity_tracking.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
    zero_velocity_tracking.num_control_points = 5;
    zero_velocity_tracking.control_mode = yam::ControlMode::kTrackCubic;
    zero_velocity_tracking.knot_dt_s = 0.5;
    zero_velocity_tracking.speed_scale = 1.0;
    for (std::size_t point = 0; point < zero_velocity_tracking.num_control_points; ++point) {
        zero_velocity_tracking.control_points[point][0] = 0.02 * static_cast<double>(point);
        zero_velocity_tracking.control_points[point][yam::kDof - 1] = -0.02;
    }
    assert(safeguard_controller.submitCommand(zero_velocity_tracking, now_ns, error));
    now_ns = zero_velocity_tracking.start_monotonic_ns;
    assert(safeguard_controller.step(now_ns));
    now_ns += 250'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(safeguard_controller.state() == yam::ControllerState::kTracking);
    assert(recording->last_command_.position[0] > 0.0);
    assert(std::abs(recording->last_command_.velocity[0]) < 1e-12);
    yam::JointStateV2 published_state;
    while (safeguard_controller.pollState(published_state)) {
    }
    const double expected_command_effort =
        recording->last_command_.feedforward[0] +
        recording->last_command_.kp[0] *
            (recording->last_command_.position[0] - recording->sample_.position[0]) +
        recording->last_command_.kd[0] *
            (recording->last_command_.velocity[0] - recording->sample_.velocity[0]);
    assert(std::abs(
        published_state.command_effort[0] - expected_command_effort) < 1e-12);

    yam::CubicBSplineCommandV2 smooth_freedrive;
    smooth_freedrive.sequence = 2;
    smooth_freedrive.generated_monotonic_ns = now_ns;
    smooth_freedrive.start_monotonic_ns = now_ns;
    smooth_freedrive.valid_until_monotonic_ns = now_ns + 1'000'000'000ULL;
    smooth_freedrive.control_mode = yam::ControlMode::kFreedrive;
    smooth_freedrive.speed_scale = 0.0;
    assert(safeguard_controller.submitCommand(smooth_freedrive, now_ns, error));
    assert(safeguard_controller.step(now_ns));
    assert(std::abs(recording->last_command_.kp[0] - 80.0) < 1e-12);
    now_ns += 4'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(std::abs(recording->last_command_.kp[0] - 40.0) < 1e-12);
    now_ns += 4'000'000ULL;
    assert(safeguard_controller.step(now_ns));
    assert(std::abs(recording->last_command_.kp[0]) < 1e-12);
    safeguard_controller.disarm();

    yam::ControllerConfig late_config = yam::ControllerConfig::yamDefaults();
    late_config.late_command_tolerance_s = 0.001;
    auto late_io = std::make_unique<RecordingRobotIo>();
    yam::Controller late_controller(
        late_config, std::move(late_io), yam::makeZeroDynamics());
    assert(late_controller.arm(error));
    yam::CubicBSplineCommandV2 late_command;
    late_command.sequence = 1;
    late_command.generated_monotonic_ns = now_ns;
    late_command.start_monotonic_ns = now_ns + 20'000'000ULL;
    late_command.valid_until_monotonic_ns = now_ns + 1'000'000'000ULL;
    late_command.control_mode = yam::ControlMode::kFreedrive;
    late_command.speed_scale = 0.0;
    assert(late_controller.submitCommand(late_command, now_ns, error));
    now_ns = late_command.start_monotonic_ns + 2'000'000ULL;
    assert(late_controller.step(now_ns));
    assert(late_controller.state() == yam::ControllerState::kHolding);
    assert(late_controller.fault() == yam::FaultCode::kNone);
    // A fresh command remains usable without restarting the controller.
    late_command.sequence = 2;
    late_command.generated_monotonic_ns = now_ns;
    late_command.start_monotonic_ns = now_ns + 20'000'000ULL;
    late_command.valid_until_monotonic_ns = now_ns + 1'000'000'000ULL;
    assert(late_controller.submitCommand(late_command, now_ns, error));
    now_ns = late_command.start_monotonic_ns;
    assert(late_controller.step(now_ns));
    assert(late_controller.state() == yam::ControllerState::kFreedrive);
    assert(late_controller.fault() == yam::FaultCode::kNone);
    late_controller.disarm();

    auto failed_io = std::make_unique<RecordingRobotIo>();
    RecordingRobotIo* failed_recording = failed_io.get();
    yam::Controller failed_controller(
        yam::ControllerConfig::yamDefaults(),
        std::move(failed_io),
        yam::makeZeroDynamics());
    assert(failed_controller.arm(error));
    failed_recording->fault_ = yam::RobotIoFault::kTransportUnavailable;
    failed_recording->fail_write_ = true;
    now_ns += 4'000'000ULL;
    assert(!failed_controller.step(now_ns));
    assert(failed_controller.fault() == yam::FaultCode::kTransportUnavailable);

    auto timeout_io = std::make_unique<RecordingRobotIo>();
    RecordingRobotIo* timeout_recording = timeout_io.get();
    yam::Controller timeout_controller(
        yam::ControllerConfig::yamDefaults(),
        std::move(timeout_io),
        yam::makeZeroDynamics());
    assert(timeout_controller.arm(error));
    timeout_recording->fault_ = yam::RobotIoFault::kFeedbackTimeout;
    timeout_recording->fail_write_ = true;
    now_ns += 4'000'000ULL;
    assert(!timeout_controller.step(now_ns));
    assert(timeout_controller.fault() == yam::FaultCode::kNone);
    timeout_recording->fail_read_ = true;
    now_ns += 4'000'000ULL;
    assert(!timeout_controller.step(now_ns));
    assert(timeout_controller.fault() == yam::FaultCode::kTransportTimeout);

    auto stale_io = std::make_unique<RecordingRobotIo>();
    RecordingRobotIo* stale_recording = stale_io.get();
    yam::Controller stale_controller(
        yam::ControllerConfig::yamDefaults(),
        std::move(stale_io),
        yam::makeZeroDynamics());
    assert(stale_controller.arm(error));
    stale_recording->fault_ = yam::RobotIoFault::kFeedbackStale;
    stale_recording->fail_write_ = true;
    now_ns += 4'000'000ULL;
    assert(!stale_controller.step(now_ns));
    assert(stale_controller.fault() == yam::FaultCode::kTransportTimeout);
    assert(!stale_recording->armed());

    auto rt_io = std::make_unique<RecordingRobotIo>();
    rt_io->require_realtime_ = true;
    yam::Controller rt_controller(
        yam::ControllerConfig::yamDefaults(),
        std::move(rt_io),
        yam::makeZeroDynamics());
    assert(!rt_controller.arm(error));
    assert(error.find("real-time") != std::string::npos);

    auto payload_io = std::make_unique<RecordingRobotIo>();
    yam::Controller payload_controller(
        yam::ControllerConfig::yamDefaults(),
        std::move(payload_io),
        yam::makeFixedRneaDynamics({0.0, 0.0, 0.0}));
    const robot_control::RigidTransform attachment{
        .rotation = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        .translation = {0.01, 0.02, 0.03},
    };
    const robot_control::InertialProperties payload{
        .mass_kg = 0.5,
        .center_of_mass_m = {0.0, 0.0, 0.05},
        .inertia_kg_m2 = {},
    };
    assert(payload_controller.configurePayloadAttachment(
        "link3", attachment, payload, error));
    assert(payload_controller.arm(error));
    assert(!payload_controller.configurePayloadAttachment(
        "ee_link", attachment, payload, error));
    payload_controller.disarm();

    // A lagging robot must not pull a replacement reference back to measured q.
    {
        auto io = std::make_unique<RecordingRobotIo>();
        auto* observed = io.get();
        yam::Controller replacement(config, std::move(io), yam::makeZeroDynamics());
        assert(replacement.arm(error));
        now_ns = yam::monotonicNowNs();
        assert(replacement.step(now_ns));
        auto first = command;
        first.sequence = 1;
        first.generated_monotonic_ns = now_ns;
        first.start_monotonic_ns = now_ns + 20'000'000ULL;
        first.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
        for (std::size_t i = 0; i < first.num_control_points; ++i) first.control_points[i][6] = -.02;
        assert(replacement.submitCommand(first, now_ns, error));
        const yam::KinematicState initial{.position = observed->sample_.position};
        const auto outgoing = yam::TrajectoryBuilder(config).build(first, initial);
        assert(outgoing.ok);
        for (int i = 0; i < 130; ++i) {
            now_ns += 4'000'000ULL;
            assert(replacement.step(now_ns));
        }
        auto second = first;
        second.sequence = 2;
        second.generated_monotonic_ns = now_ns;
        second.start_monotonic_ns = now_ns + 20'000'000ULL;
        second.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
        assert(replacement.submitCommand(second, now_ns, error));
        for (int i = 0; i < 5; ++i) {
            now_ns += 4'000'000ULL;
            assert(replacement.step(now_ns));
        }
        const auto handoff = outgoing.trajectory.evaluateAt(now_ns);
        assert(handoff.position[0] > .03);
        assert(std::abs(observed->last_command_.position[0] - handoff.position[0]) < 1e-10);
        const auto expected = yam::TrajectoryBuilder(config).build(second, handoff);
        assert(expected.ok);
        now_ns += 4'000'000ULL;
        assert(replacement.step(now_ns));
        assert(std::abs(observed->last_command_.position[0] -
                        expected.trajectory.evaluateAt(now_ns).position[0]) < 1e-10);
    }

    // Excess requested PD torque saturates without disarming or latching a
    // fault. The original configured gains return when saturation clears.
    {
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        yam::Controller limited(config, std::move(io), yam::makeZeroDynamics());
        assert(limited.arm(error));
        observed->sample_.position[0] = -.4; // 80 * .4 = 32 Nm > 20 Nm.
        now_ns = yam::monotonicNowNs();
        assert(limited.step(now_ns));
        assert(limited.fault() == yam::FaultCode::kNone);
        assert(observed->write_count_ == 1);
        assert(observed->armed());
        assert(observed->last_command_.kp[0] < config.tracking_kp[0]);
        assert(std::abs(observed->estimateCommandEffort(
            observed->last_command_, observed->sample_)[0]) <= 20);
        // Let the feedback moving average settle back at the holding target.
        observed->sample_.position[0] = 0;
        for (int tick = 0; tick < 20; ++tick) {
            now_ns += 4'000'000ULL;
            assert(limited.step(now_ns));
        }
        assert(observed->last_command_.kp[0] == config.tracking_kp[0]);
        assert(observed->last_command_.kd[0] == config.tracking_kd[0]);
    }

    // Motor torque estimation must use pre-moving-average velocity.
    {
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        auto low_effort_config = config;
        low_effort_config.limits[0].max_effort = 15;
        yam::Controller limited(low_effort_config, std::move(io), yam::makeZeroDynamics());
        assert(limited.arm(error));
        observed->sample_.velocity[0] = 3.2; // Damping alone exceeds 15 Nm.
        assert(limited.step(yam::monotonicNowNs() + 4'000'000ULL));
        assert(limited.fault() == yam::FaultCode::kNone);
        assert(observed->write_count_ == 1);
        assert(observed->last_command_.kd[0] < config.tracking_kd[0]);
        assert(std::abs(observed->estimateCommandEffort(
            observed->last_command_, observed->sample_)[0]) <= 15);
    }

    // Finite reported torque above the clamp does not stop the controller,
    // including a five-minute simulated hold with persistent PD saturation.
    for (const double sign : {-1.0, 1.0}) {
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        yam::Controller limited(config, std::move(io), yam::makeZeroDynamics());
        assert(limited.arm(error));
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            observed->sample_.effort[joint] = sign * (clamp_effort[joint] + 1);
        }
        observed->sample_.position[0] = -sign * .4;
        // The fixture displaces the held joint without simulating motion.
        // Allow one second since arm() so this is not a synthetic overspeed.
        now_ns = yam::monotonicNowNs() + 1'000'000'000ULL;
        yam::JointStateV2 state{};
        for (int tick = 0; tick < 75'001; ++tick) {
            assert(limited.step(now_ns));
            while (limited.pollState(state)) {}
            now_ns += 4'000'000ULL;
        }
        assert(limited.fault() == yam::FaultCode::kNone);
        assert(observed->write_count_ == 75'001);
        assert(observed->armed());
        assert(state.fault_code == yam::FaultCode::kNone);
        assert(std::abs(state.command_effort[0]) > 19);
        assert(std::abs(state.command_effort[0]) <= 20);
        for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
            assert(state.effort[joint] == observed->sample_.effort[joint]);
            assert(std::abs(observed->estimateCommandEffort(
                observed->last_command_, observed->sample_)[joint]) <= clamp_effort[joint]);
        }
    }

    // Invalid torque telemetry and actual hardware errors remain hard faults.
    for (const bool hardware_error : {false, true}) {
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        yam::Controller limited(config, std::move(io), yam::makeZeroDynamics());
        assert(limited.arm(error));
        if (hardware_error) {
            observed->sample_.motor_error[0] = 0xB; // MOS overtemperature.
        } else {
            observed->sample_.effort[0] = std::numeric_limits<double>::quiet_NaN();
        }
        assert(!limited.step(yam::monotonicNowNs()));
        assert(limited.fault() == yam::FaultCode::kHardwareFault);
        assert(!observed->armed());
        assert(observed->write_count_ == 0);
    }

    // Sustained residual trips on the third check, despite the sensor pass.
    {
        auto residual_config = config;
        residual_config.limits[0].max_effort_residual = 1;
        residual_config.startup_feedforward_ramp_s = 0;
        auto io = std::make_unique<RecordingRobotIo>();
        yam::Controller residual(residual_config, std::move(io),
                                 std::make_unique<ConstantDynamics>());
        assert(residual.arm(error));
        now_ns = yam::monotonicNowNs();
        assert(residual.step(now_ns));
        assert(residual.step(now_ns + 4'000'000ULL));
        assert(!residual.step(now_ns + 8'000'000ULL));
        assert(residual.fault() == yam::FaultCode::kEffortResidual);
        assert(residual.state() == yam::ControllerState::kProtectiveStop);
    }

    // Safety uses fast position evidence even when reported/filtered velocity
    // aliases to zero. Below 4 is tolerated, 4..5 brakes, >=5 disables.
    for (const double speed : {3.2, 4.2, 5.2}) {
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        yam::Controller overspeed(config, std::move(io), yam::makeZeroDynamics());
        assert(overspeed.arm(error));
        now_ns = yam::monotonicNowNs();
        for (int i = 0; i < 3; ++i) {
            now_ns += 4'000'000ULL;
            assert(overspeed.step(now_ns));
        }
        for (int i = 1; i <= 3; ++i) {
            observed->sample_.position[0] = speed * .004 * i;
            now_ns += 4'000'000ULL;
            static_cast<void>(overspeed.step(now_ns));
        }
        if (speed < config.executionVelocityLimit(0)) {
            assert(overspeed.fault() == yam::FaultCode::kNone);
        } else {
            assert(overspeed.fault() == yam::FaultCode::kExcessVelocity);
            assert(overspeed.state() == (speed < 5.0
                ? yam::ControllerState::kProtectiveStop : yam::ControllerState::kFault));
            yam::VelocityFaultDiagnostic event;
            assert(overspeed.pollVelocityFault(event));
            assert(event.hard == (speed >= 5.0));
            assert(std::abs(event.checked_velocity[0] - speed) < 1e-9);
        }
        assert(observed->armed() == (speed < 5.0));
        if (speed > config.executionVelocityLimit(0) && speed < 5.0) {
            const auto writes = observed->write_count_;
            observed->sample_.position[0] += speed * .004;
            now_ns += 4'000'000ULL;
            assert(overspeed.step(now_ns));
            assert(observed->write_count_ == writes + 1);
            // Escalation still disables during an active controlled stop.
            for (int i = 0; i < 3; ++i) {
                observed->sample_.position[0] += 5.2 * .004;
                now_ns += 4'000'000ULL;
                static_cast<void>(overspeed.step(now_ns));
            }
            assert(overspeed.state() == yam::ControllerState::kFault);
            assert(!observed->armed());
        }
    }

    // Freedrive can move between submission and activation. Its first bridge
    // must begin at the fresh measured pose, not the stale submission pose.
    {
        auto cfg = config; cfg.mode_transition_s = .008;
        auto io = std::make_unique<RecordingRobotIo>(); auto* observed = io.get();
        yam::Controller transition(cfg, std::move(io), yam::makeZeroDynamics());
        assert(transition.arm(error));
        now_ns = yam::monotonicNowNs();
        auto free = freedrive;
        free.sequence = 1;
        free.generated_monotonic_ns = now_ns;
        free.start_monotonic_ns = now_ns;
        free.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
        assert(transition.submitCommand(free, now_ns, error));
        assert(transition.step(now_ns));
        now_ns += 8'000'000ULL;
        assert(transition.step(now_ns));
        auto track = command;
        track.sequence = 2;
        track.generated_monotonic_ns = now_ns;
        track.start_monotonic_ns = now_ns + 20'000'000ULL;
        track.valid_until_monotonic_ns = now_ns + 4'000'000'000ULL;
        for (std::size_t i = 0; i < track.num_control_points; ++i) track.control_points[i][6] = -.02;
        assert(transition.submitCommand(track, now_ns, error));
        observed->sample_.position[0] = .01;
        observed->sample_.velocity[0] = .05;
        assert(transition.step(track.start_monotonic_ns));
        assert(transition.state() == yam::ControllerState::kTracking);
        assert(std::abs(observed->last_command_.position[0] - .01) < 1e-12);
    }

    // Exercise ownership transfer under concurrent reference publication.
    {
        yam::SpscLatest<yam::ReferenceSnapshot> exchange;
        std::atomic<bool> done{false};
        std::thread writer([&] {
            for (std::uint64_t i = 1; i <= 20'000; ++i) {
                yam::ReferenceSnapshot snapshot;
                snapshot.generation = i;
                snapshot.hold_position.fill(static_cast<double>(i));
                snapshot.trajectory.segments.back().coefficient[5].fill(static_cast<double>(i));
                exchange.store(snapshot);
            }
            done.store(true, std::memory_order_release);
        });
        yam::ReferenceSnapshot snapshot;
        std::uint64_t previous = 0;
        do {
            if (exchange.load(snapshot)) {
                assert(snapshot.generation >= previous);
                previous = snapshot.generation;
                for (auto q : snapshot.hold_position) assert(q == static_cast<double>(previous));
                for (auto c : snapshot.trajectory.segments.back().coefficient[5])
                    assert(c == static_cast<double>(previous));
            }
        } while (!done.load(std::memory_order_acquire));
        writer.join();
        assert(exchange.load(snapshot));
        assert(snapshot.generation == 20'000);
    }
    // Calibrated startup opens only the gripper, using the same validated
    // trajectory and soft limits as application commands.
    {
        auto startup_config = yam::ControllerConfig::yamDefaults();
        startup_config.open_gripper_on_startup = true;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* observed = io.get();
        observed->sample_.position.fill(0.2);
        observed->sample_.position[6] = 0.0;
        const auto initial = observed->sample_.position;
        yam::Controller startup(startup_config, std::move(io), yam::makeZeroDynamics());
        assert(startup.arm(error));
        std::uint64_t tick_ns = yam::monotonicNowNs();
        yam::CubicBSplineCommandV2 premature;
        assert(!startup.submitCommand(premature, tick_ns, error));
        assert(error.find("startup motion") != std::string::npos);
        yam::SampledTrajectoryCommandV2 premature_samples;
        assert(!startup.submitCommand(premature_samples, tick_ns, error));
        double previous = initial[6];
        for (int tick = 0; tick < 1100; ++tick) {
            tick_ns += 4'000'000;
            assert(startup.step(tick_ns));
            assert(startup.fault() == yam::FaultCode::kNone);
            const auto& q = observed->last_command_.position;
            for (std::size_t joint = 0; joint < yam::kArmDof; ++joint)
                assert(std::abs(q[joint] - initial[joint]) < 1e-10);
            assert(q[6] <= previous + 1e-10);
            assert(q[6] >= startup_config.limits[6].soft_min);
            previous = q[6];
            observed->sample_.position = q; // Ideal measured following.
        }
        assert(startup.state() == yam::ControllerState::kHolding);
        assert(std::abs(previous - (startup_config.limits[6].soft_min + 1e-6)) < 1e-9);
        startup.disarm();
    }
    // A rejected opening cannot leave the robot armed.
    {
        auto startup_config = yam::ControllerConfig::yamDefaults();
        startup_config.open_gripper_on_startup = true;
        startup_config.limits[6].max_segment_displacement = 0.001;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* observed = io.get();
        yam::Controller startup(startup_config, std::move(io), yam::makeZeroDynamics());
        assert(!startup.arm(error));
        assert(!observed->armed());
        assert(error.find("startup motion rejected") != std::string::npos);
    }
    // Stage all six arm joints after opening, or preserve the gripper when
    // opening is disabled. A stop during opening must cancel the arm stage too.
    for (const bool open : {false, true}) {
        for (const bool stop_early : {false, true}) {
            auto startup_config = yam::ControllerConfig::yamDefaults();
            startup_config.open_gripper_on_startup = open;
            startup_config.offset_arm_on_startup = true;
            auto io = std::make_unique<RecordingRobotIo>();
            auto* observed = io.get();
            const auto initial = observed->sample_.position;
            yam::Controller startup(startup_config, std::move(io), yam::makeZeroDynamics());
            assert(startup.arm(error));
            auto tick_ns = yam::monotonicNowNs();
            const auto start_ns = tick_ns;
            std::uint64_t completed_ns = 0;
            bool tracking_started = false;
            for (int tick = 0; tick < 2150; ++tick) {
                tick_ns += 4'000'000;
                if (stop_early && tick == 200) {
                    yam::CubicBSplineCommandV2 stop;
                    stop.sequence = 2;
                    stop.generated_monotonic_ns = tick_ns;
                    stop.start_monotonic_ns = tick_ns + 20'000'000;
                    stop.valid_until_monotonic_ns = tick_ns + 2'000'000'000;
                    stop.control_mode = yam::ControlMode::kStop;
                    stop.speed_scale = 0.0;
                    assert(startup.submitCommand(stop, tick_ns, error));
                }
                assert(startup.step(tick_ns));
                assert(startup.fault() == yam::FaultCode::kNone);
                tracking_started |= startup.state() == yam::ControllerState::kTracking;
                if (tracking_started && completed_ns == 0 && startup.state() == yam::ControllerState::kHolding)
                    completed_ns = tick_ns;
                const auto& q = observed->last_command_.position;
                for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
                    assert(q[joint] >= initial[joint] - 1e-10);
                    assert(q[joint] <= initial[joint] + .2 + 1e-10);
                    if (open && (stop_early || tick_ns - start_ns < 4'000'000'000))
                        assert(std::abs(q[joint] - initial[joint]) < 1e-10);
                }
                if (!open) assert(std::abs(q[6] - initial[6]) < 1e-10);
                if (open && !stop_early && tick_ns - start_ns > 4'100'000'000)
                    assert(std::abs(q[6] - (startup_config.limits[6].soft_min + 1e-6)) < 1e-9);
                observed->sample_.position = q;
            }
            assert(startup.state() == yam::ControllerState::kHolding);
            if (!stop_early) {
                const double expected_s = .05 + (open ? 4.0 : 0.0) + 4.0 / 1.5;
                assert(std::abs(static_cast<double>(completed_ns - start_ns) / 1e9 - expected_s) < .02);
                for (std::size_t joint = 0; joint < yam::kArmDof; ++joint)
                    assert(std::abs(observed->last_command_.position[joint] - initial[joint] - .2) < 1e-9);
            }
            startup.disarm();
        }
    }
    // Reject the full startup trajectory before either opening or offsetting
    // if any arm target would cross its soft limit. Never clip the requested delta.
    for (std::size_t joint = 0; joint < yam::kArmDof; ++joint) {
        auto startup_config = yam::ControllerConfig::yamDefaults();
        startup_config.open_gripper_on_startup = true;
        startup_config.offset_arm_on_startup = true;
        auto io = std::make_unique<RecordingRobotIo>();
        auto* observed = io.get();
        observed->sample_.position[joint] = startup_config.limits[joint].soft_max - .1;
        yam::Controller startup(startup_config, std::move(io), yam::makeZeroDynamics());
        assert(!startup.arm(error));
        assert(!observed->armed() && observed->write_count_ == 0);
        assert(error.find("startup motion rejected") != std::string::npos);
    }
    return 0;
}
