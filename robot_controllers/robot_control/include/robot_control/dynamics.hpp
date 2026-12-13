// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

#include "robot_control/model.hpp"

namespace robot_control {

template <std::size_t Dof>
using JointVector = std::array<double, Dof>;

class RneaModel {
public:
    RneaModel(
        ModelView model,
        const AttachedPayload& payload);
    ~RneaModel();

    RneaModel(RneaModel&&) noexcept;
    RneaModel& operator=(RneaModel&&) noexcept;
    RneaModel(const RneaModel&) = delete;
    RneaModel& operator=(const RneaModel&) = delete;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] std::size_t degreesOfFreedom() const noexcept { return dof_; }

    bool gravity(
        std::span<const double> position,
        std::span<double> output) noexcept;

    bool inverseDynamics(
        std::span<const double> position,
        std::span<const double> velocity,
        std::span<const double> acceleration,
        std::span<double> output) noexcept;

    // These operations are allocation-free but not concurrently safe with an
    // evaluation. Apply them while stopped or on the control thread between
    // calls to gravity()/inverseDynamics().
    bool updateLinkMass(std::string_view link_name, double mass_kg) noexcept;
    bool updateLinkInertia(
        std::string_view link_name,
        const InertialProperties& properties) noexcept;
    bool updateAttachedPayload(const AttachedPayload& payload) noexcept;
    bool findLink(std::string_view link_name, LinkId& output) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> implementation_;
    std::size_t dof_{0};
    bool valid_{false};
};

template <std::size_t Dof>
class DynamicsModel {
public:
    virtual ~DynamicsModel() = default;
    virtual bool gravity(
        const JointVector<Dof>& position,
        JointVector<Dof>& output) noexcept = 0;
    virtual bool inverseDynamics(
        const JointVector<Dof>& position,
        const JointVector<Dof>& velocity,
        const JointVector<Dof>& acceleration,
        JointVector<Dof>& output) noexcept = 0;
    virtual bool updateLinkMass(std::string_view link_name, double mass_kg) noexcept = 0;
    virtual bool updateAttachedPayload(const AttachedPayload& payload) noexcept = 0;
    virtual bool findLink(std::string_view link_name, LinkId& output) const noexcept = 0;
};

template <std::size_t Dof>
class FixedRneaDynamics final : public DynamicsModel<Dof> {
public:
    FixedRneaDynamics(
        ModelView model,
        const AttachedPayload& payload)
        : model_(model, payload) {}

    [[nodiscard]] bool valid() const noexcept {
        return model_.valid() && model_.degreesOfFreedom() == Dof;
    }

    bool gravity(
        const JointVector<Dof>& position,
        JointVector<Dof>& output) noexcept override {
        return valid() && model_.gravity(position, output);
    }

    bool inverseDynamics(
        const JointVector<Dof>& position,
        const JointVector<Dof>& velocity,
        const JointVector<Dof>& acceleration,
        JointVector<Dof>& output) noexcept override {
        return valid() && model_.inverseDynamics(position, velocity, acceleration, output);
    }

    bool updateLinkMass(std::string_view link_name, double mass_kg) noexcept override {
        return valid() && model_.updateLinkMass(link_name, mass_kg);
    }

    bool updateAttachedPayload(const AttachedPayload& payload) noexcept override {
        return valid() && model_.updateAttachedPayload(payload);
    }

    bool findLink(std::string_view link_name, LinkId& output) const noexcept override {
        return valid() && model_.findLink(link_name, output);
    }

    bool updateLinkInertia(
        std::string_view link_name,
        const InertialProperties& properties) noexcept {
        return valid() && model_.updateLinkInertia(link_name, properties);
    }

private:
    RneaModel model_;
};

template <std::size_t Dof>
class ZeroDynamics final : public DynamicsModel<Dof> {
public:
    bool gravity(
        const JointVector<Dof>&,
        JointVector<Dof>& output) noexcept override {
        output.fill(0.0);
        return true;
    }
    bool inverseDynamics(
        const JointVector<Dof>&,
        const JointVector<Dof>&,
        const JointVector<Dof>&,
        JointVector<Dof>& output) noexcept override {
        output.fill(0.0);
        return true;
    }
    bool updateLinkMass(std::string_view, double mass_kg) noexcept override {
        return std::isfinite(mass_kg) && mass_kg >= 0.0;
    }
    bool updateAttachedPayload(const AttachedPayload& payload) noexcept override {
        return payload.parent_link != kInvalidLinkId &&
            std::isfinite(payload.inertia.mass_kg) && payload.inertia.mass_kg >= 0.0;
    }
    bool findLink(std::string_view, LinkId&) const noexcept override { return false; }
};

}  // namespace robot_control
