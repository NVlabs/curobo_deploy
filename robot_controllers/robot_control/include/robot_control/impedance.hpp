// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

#include "robot_control/dynamics.hpp"

namespace robot_control {

enum class ImpedanceMode {
    kTracking,
    kFreedrive,
};

template <std::size_t Dof>
struct ImpedanceConfig {
    JointVector<Dof> tracking_kp{};
    JointVector<Dof> tracking_kd{};
    JointVector<Dof> freedrive_damping{};
    JointVector<Dof> feedforward_scale{};
    JointVector<Dof> coulomb_friction{};
    JointVector<Dof> viscous_friction{};
    std::array<bool, Dof> freedrive_enabled{};
    std::array<bool, Dof> feedforward_enabled{};
    AttachedPayload payload{};
    double control_period_s{0.004};
    double payload_min_kg{0.0};
    double payload_max_kg{5.0};
    // Symmetric slew in mass, independent of the allowed payload range.
    double payload_mass_rate_kg_s{1.0};
    double feedforward_ramp_duration_s{0.0};
    double friction_slope{15.0};
    double friction_scale{0.0};
    double friction_velocity_limit{0.2};
};

template <std::size_t Dof>
struct ImpedanceInput {
    JointVector<Dof> measured_position{};
    JointVector<Dof> measured_velocity{};
    JointVector<Dof> desired_position{};
    JointVector<Dof> desired_velocity{};
    JointVector<Dof> desired_acceleration{};
    double requested_payload_mass_kg{0.0};
    ImpedanceMode mode{ImpedanceMode::kTracking};
};

template <std::size_t Dof>
struct ImpedanceCommand {
    JointVector<Dof> position{};
    JointVector<Dof> velocity{};
    JointVector<Dof> feedforward{};
    JointVector<Dof> kp{};
    JointVector<Dof> kd{};
};

template <std::size_t Dof>
struct ImpedanceOutput {
    ImpedanceCommand<Dof> command{};
    JointVector<Dof> gravity_feedforward{};
    JointVector<Dof> friction_feedforward{};
    JointVector<Dof> predicted_effort{};
    double applied_payload_mass_kg{0.0};
};

template <std::size_t Dof>
class JointImpedanceController {
public:
    JointImpedanceController(
        ImpedanceConfig<Dof> config,
        std::unique_ptr<DynamicsModel<Dof>> dynamics) noexcept
        : config_(config), dynamics_(std::move(dynamics)), payload_(config.payload) {}

    [[nodiscard]] bool valid() const noexcept {
        return dynamics_ != nullptr && finite(config_.coulomb_friction) &&
            finite(config_.viscous_friction) &&
            std::all_of(
                config_.coulomb_friction.begin(), config_.coulomb_friction.end(),
                [](double value) { return value >= 0.0; }) &&
            std::all_of(
                config_.viscous_friction.begin(), config_.viscous_friction.end(),
                [](double value) { return value >= 0.0; }) &&
            std::isfinite(config_.payload_mass_rate_kg_s) && config_.payload_mass_rate_kg_s > 0.0 &&
            std::isfinite(config_.friction_slope) && config_.friction_slope > 0.0 &&
            std::isfinite(config_.friction_scale) && config_.friction_scale >= 0.0 &&
            config_.friction_scale <= 1.0 &&
            std::isfinite(config_.friction_velocity_limit) &&
            config_.friction_velocity_limit > 0.0;
    }

    // Restart only the actuator feedforward ramp. Payload mass remains at its
    // last applied value so a re-arm does not silently change the model.
    void resetFeedforwardRamp() noexcept { feedforward_elapsed_s_ = 0.0; }

    [[nodiscard]] bool feedforwardRampComplete() const noexcept {
        return config_.feedforward_ramp_duration_s <= 0.0 ||
            feedforward_elapsed_s_ >= config_.feedforward_ramp_duration_s;
    }

    bool step(
        const ImpedanceInput<Dof>& input,
        ImpedanceOutput<Dof>& output) noexcept {
        output = {};
        if (!valid() || !finite(input.measured_position) ||
            !finite(input.measured_velocity) || !finite(input.desired_position) ||
            !finite(input.desired_velocity) || !finite(input.desired_acceleration) ||
            !updatePayload(input.requested_payload_mass_kg)) {
            return false;
        }

        AttachedPayload payload = payload_;
        payload.inertia.mass_kg = applied_payload_mass_kg_;
        if (!dynamics_->updateAttachedPayload(payload)) {
            return false;
        }

        auto& command = output.command;
        command.position = input.desired_position;
        command.velocity = input.desired_velocity;
        command.kp = config_.tracking_kp;
        command.kd = config_.tracking_kd;

        if (input.mode == ImpedanceMode::kFreedrive) {
            for (std::size_t joint = 0; joint < Dof; ++joint) {
                if (config_.freedrive_enabled[joint]) {
                    command.position[joint] = input.measured_position[joint];
                    command.velocity[joint] = 0.0;
                    command.kp[joint] = 0.0;
                    command.kd[joint] = config_.freedrive_damping[joint];
                }
            }
        }
        // Keep actuator feedforward conservative: tracking and freedrive both
        // compensate gravity only. The motor's MIT-mode PD loop supplies the
        // tracking correction; no inertial or Coriolis torque is injected.
        const bool dynamics_ok = dynamics_->gravity(
            input.measured_position, output.gravity_feedforward);
        if (!dynamics_ok || !finite(output.gravity_feedforward)) {
            command.feedforward.fill(0.0);
            return false;
        }

        const double ramp_scale = feedforwardRampScale();
        for (std::size_t joint = 0; joint < Dof; ++joint) {
            if (!config_.feedforward_enabled[joint]) {
                output.gravity_feedforward[joint] = 0.0;
                output.friction_feedforward[joint] = 0.0;
            } else {
                const double friction_velocity = std::clamp(
                    input.measured_velocity[joint],
                    -config_.friction_velocity_limit,
                    config_.friction_velocity_limit);
                output.gravity_feedforward[joint] *=
                    config_.feedforward_scale[joint] * ramp_scale;
                output.friction_feedforward[joint] =
                    config_.friction_scale * ramp_scale *
                    (config_.coulomb_friction[joint] *
                         std::tanh(
                             config_.friction_slope *
                             friction_velocity) +
                     config_.viscous_friction[joint] *
                         friction_velocity);
            }
            command.feedforward[joint] = output.gravity_feedforward[joint] +
                output.friction_feedforward[joint];
            output.predicted_effort[joint] = command.feedforward[joint] +
                command.kp[joint] *
                    (command.position[joint] - input.measured_position[joint]) +
                command.kd[joint] *
                    (command.velocity[joint] - input.measured_velocity[joint]);
        }
        if (config_.feedforward_ramp_duration_s > 0.0) {
            feedforward_elapsed_s_ = std::min(
                config_.feedforward_ramp_duration_s,
                feedforward_elapsed_s_ + config_.control_period_s);
        }
        output.applied_payload_mass_kg = applied_payload_mass_kg_;
        return finite(output.predicted_effort);
    }

    bool updateLinkMass(std::string_view link_name, double mass_kg) noexcept {
        return dynamics_ && dynamics_->updateLinkMass(link_name, mass_kg);
    }

    bool updatePayloadAttachment(const AttachedPayload& payload) noexcept {
        if (payload.parent_link == kInvalidLinkId ||
            !std::isfinite(payload.inertia.mass_kg) || payload.inertia.mass_kg < 0.0 ||
            !dynamics_ || !dynamics_->updateAttachedPayload(payload)) {
            return false;
        }
        payload_ = payload;
        applied_payload_mass_kg_ = payload.inertia.mass_kg;
        return true;
    }

    bool updatePayloadAttachment(
        std::string_view parent_link,
        const RigidTransform& parent_to_payload,
        const InertialProperties& inertia) noexcept {
        LinkId parent = kInvalidLinkId;
        if (!dynamics_ || !dynamics_->findLink(parent_link, parent)) {
            return false;
        }
        return updatePayloadAttachment(AttachedPayload{
            .parent_link = parent,
            .parent_to_payload = parent_to_payload,
            .inertia = inertia,
        });
    }

private:
    static bool finite(const JointVector<Dof>& vector) noexcept {
        return std::all_of(vector.begin(), vector.end(), [](double value) {
            return std::isfinite(value);
        });
    }

    bool updatePayload(double requested_mass_kg) noexcept {
        if (!std::isfinite(requested_mass_kg) ||
            requested_mass_kg < config_.payload_min_kg ||
            requested_mass_kg > config_.payload_max_kg) {
            return false;
        }
        const double maximum_delta =
            config_.payload_mass_rate_kg_s * config_.control_period_s;
        applied_payload_mass_kg_ += std::clamp(
            requested_mass_kg - applied_payload_mass_kg_, -maximum_delta, maximum_delta);
        return true;
    }

    [[nodiscard]] double feedforwardRampScale() const noexcept {
        if (config_.feedforward_ramp_duration_s <= 0.0) {
            return 1.0;
        }
        return std::clamp(
            (feedforward_elapsed_s_ + config_.control_period_s) /
                config_.feedforward_ramp_duration_s,
            0.0,
            1.0);
    }

    ImpedanceConfig<Dof> config_{};
    std::unique_ptr<DynamicsModel<Dof>> dynamics_;
    AttachedPayload payload_{};
    double applied_payload_mass_kg_{0.0};
    double feedforward_elapsed_s_{0.0};
};

}  // namespace robot_control
