// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_control/dynamics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace robot_control {
namespace {

using Vector3 = std::array<double, 3>;
using Matrix3 = std::array<double, 9>;
using SpatialVector = std::array<double, 6>;

bool finite(double value) noexcept { return std::isfinite(value); }

template <std::size_t Size>
bool finite(const std::array<double, Size>& values) noexcept {
    return std::all_of(values.begin(), values.end(), [](double value) {
        return std::isfinite(value);
    });
}

bool finite(const RigidTransform& transform) noexcept {
    return finite(transform.rotation) && finite(transform.translation);
}

bool validRotation(const Matrix3& rotation) noexcept {
    constexpr double tolerance = 1e-6;
    for (std::size_t row = 0; row < 3; ++row) {
        double norm = 0.0;
        for (std::size_t column = 0; column < 3; ++column) {
            const double value = rotation[row * 3 + column];
            norm += value * value;
        }
        if (std::abs(norm - 1.0) > tolerance) {
            return false;
        }
        for (std::size_t other = row + 1; other < 3; ++other) {
            double dot = 0.0;
            for (std::size_t column = 0; column < 3; ++column) {
                dot += rotation[row * 3 + column] * rotation[other * 3 + column];
            }
            if (std::abs(dot) > tolerance) {
                return false;
            }
        }
    }
    const double determinant =
        rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7]) -
        rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6]) +
        rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
    return std::abs(determinant - 1.0) <= tolerance;
}

bool finite(const InertialProperties& inertia) noexcept {
    return finite(inertia.mass_kg) && inertia.mass_kg >= 0.0 &&
        finite(inertia.center_of_mass_m) && finite(inertia.inertia_kg_m2);
}

Vector3 cross(const Vector3& left, const Vector3& right) noexcept {
    return {
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    };
}

Vector3 matrixVector(const Matrix3& matrix, const Vector3& vector) noexcept {
    return {
        matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
        matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
        matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2],
    };
}

Vector3 transposeMatrixVector(const Matrix3& matrix, const Vector3& vector) noexcept {
    return {
        matrix[0] * vector[0] + matrix[3] * vector[1] + matrix[6] * vector[2],
        matrix[1] * vector[0] + matrix[4] * vector[1] + matrix[7] * vector[2],
        matrix[2] * vector[0] + matrix[5] * vector[1] + matrix[8] * vector[2],
    };
}

Matrix3 matrixMultiply(const Matrix3& left, const Matrix3& right) noexcept {
    Matrix3 result{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            for (std::size_t inner = 0; inner < 3; ++inner) {
                result[row * 3 + column] +=
                    left[row * 3 + inner] * right[inner * 3 + column];
            }
        }
    }
    return result;
}

Matrix3 axisRotation(const Vector3& axis, double angle) noexcept {
    const double x = axis[0];
    const double y = axis[1];
    const double z = axis[2];
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double one_minus_cosine = 1.0 - cosine;
    return {
        cosine + x * x * one_minus_cosine,
        x * y * one_minus_cosine - z * sine,
        x * z * one_minus_cosine + y * sine,
        y * x * one_minus_cosine + z * sine,
        cosine + y * y * one_minus_cosine,
        y * z * one_minus_cosine - x * sine,
        z * x * one_minus_cosine - y * sine,
        z * y * one_minus_cosine + x * sine,
        cosine + z * z * one_minus_cosine,
    };
}

void computeTransform(
    const LinkModel& link,
    double position,
    Matrix3& rotation,
    Vector3& translation) noexcept {
    rotation = link.parent_to_link.rotation;
    translation = link.parent_to_link.translation;
    if (link.motion == JointMotion::kRevolute) {
        rotation = matrixMultiply(rotation, axisRotation(link.joint_axis, position));
    } else if (link.motion == JointMotion::kPrismatic) {
        Vector3 displacement{
            link.joint_axis[0] * position,
            link.joint_axis[1] * position,
            link.joint_axis[2] * position,
        };
        displacement = matrixVector(link.parent_to_link.rotation, displacement);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            translation[axis] += displacement[axis];
        }
    }
}

SpatialVector jointSpatialVector(
    const LinkModel& link,
    double value) noexcept {
    SpatialVector result{};
    const std::size_t offset = link.motion == JointMotion::kPrismatic ? 3U : 0U;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        result[offset + axis] = link.joint_axis[axis] * value;
    }
    return result;
}

double jointProjection(const LinkModel& link, const SpatialVector& force) noexcept {
    const std::size_t offset = link.motion == JointMotion::kPrismatic ? 3U : 0U;
    double result = 0.0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        result += link.joint_axis[axis] * force[offset + axis];
    }
    return result;
}

SpatialVector spatialTransformMotion(
    const Matrix3& rotation,
    const Vector3& translation,
    const SpatialVector& input) noexcept {
    const Vector3 angular{input[0], input[1], input[2]};
    const Vector3 linear{input[3], input[4], input[5]};
    const Vector3 angular_cross_translation = cross(angular, translation);
    const Vector3 shifted_linear{
        linear[0] + angular_cross_translation[0],
        linear[1] + angular_cross_translation[1],
        linear[2] + angular_cross_translation[2],
    };
    const Vector3 output_angular = transposeMatrixVector(rotation, angular);
    const Vector3 output_linear = transposeMatrixVector(rotation, shifted_linear);
    return {
        output_angular[0], output_angular[1], output_angular[2],
        output_linear[0], output_linear[1], output_linear[2],
    };
}

SpatialVector spatialTransformForceTranspose(
    const Matrix3& rotation,
    const Vector3& translation,
    const SpatialVector& input) noexcept {
    const Vector3 torque{input[0], input[1], input[2]};
    const Vector3 force{input[3], input[4], input[5]};
    const Vector3 parent_force = matrixVector(rotation, force);
    Vector3 parent_torque = matrixVector(rotation, torque);
    const Vector3 moment = cross(translation, parent_force);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        parent_torque[axis] += moment[axis];
    }
    return {
        parent_torque[0], parent_torque[1], parent_torque[2],
        parent_force[0], parent_force[1], parent_force[2],
    };
}

SpatialVector motionCross(
    const SpatialVector& left,
    const SpatialVector& right) noexcept {
    const Vector3 left_angular{left[0], left[1], left[2]};
    const Vector3 left_linear{left[3], left[4], left[5]};
    const Vector3 right_angular{right[0], right[1], right[2]};
    const Vector3 right_linear{right[3], right[4], right[5]};
    const Vector3 angular = cross(left_angular, right_angular);
    Vector3 linear = cross(left_linear, right_angular);
    const Vector3 second_linear = cross(left_angular, right_linear);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        linear[axis] += second_linear[axis];
    }
    return {angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]};
}

SpatialVector forceCross(
    const SpatialVector& motion,
    const SpatialVector& force) noexcept {
    const Vector3 angular{motion[0], motion[1], motion[2]};
    const Vector3 linear{motion[3], motion[4], motion[5]};
    const Vector3 torque{force[0], force[1], force[2]};
    const Vector3 force_linear{force[3], force[4], force[5]};
    Vector3 output_torque = cross(angular, torque);
    const Vector3 linear_moment = cross(linear, force_linear);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        output_torque[axis] += linear_moment[axis];
    }
    const Vector3 output_force = cross(angular, force_linear);
    return {
        output_torque[0], output_torque[1], output_torque[2],
        output_force[0], output_force[1], output_force[2],
    };
}

SpatialVector spatialInertiaTimes(
    const InertialProperties& inertia,
    const SpatialVector& vector) noexcept {
    const Vector3 angular{vector[0], vector[1], vector[2]};
    const Vector3 linear{vector[3], vector[4], vector[5]};
    const Vector3 angular_cross_com = cross(angular, inertia.center_of_mass_m);
    const Vector3 com_velocity{
        linear[0] + angular_cross_com[0],
        linear[1] + angular_cross_com[1],
        linear[2] + angular_cross_com[2],
    };
    const auto& tensor = inertia.inertia_kg_m2;
    Vector3 angular_momentum{
        tensor[0] * angular[0] + tensor[3] * angular[1] + tensor[4] * angular[2],
        tensor[3] * angular[0] + tensor[1] * angular[1] + tensor[5] * angular[2],
        tensor[4] * angular[0] + tensor[5] * angular[1] + tensor[2] * angular[2],
    };
    const Vector3 com_moment = cross(inertia.center_of_mass_m, com_velocity);
    Vector3 linear_momentum{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        angular_momentum[axis] += inertia.mass_kg * com_moment[axis];
        linear_momentum[axis] = inertia.mass_kg * com_velocity[axis];
    }
    return {
        angular_momentum[0], angular_momentum[1], angular_momentum[2],
        linear_momentum[0], linear_momentum[1], linear_momentum[2],
    };
}

}  // namespace

struct RneaModel::Impl {
    explicit Impl(ModelView model, const AttachedPayload& payload)
        : links(model.links.begin(), model.links.end()),
          rotations(links.size() + 1),
          translations(links.size() + 1),
          spatial_velocity(links.size() + 1),
          spatial_acceleration(links.size() + 1),
          spatial_force(links.size() + 1),
          zero(model.degrees_of_freedom, 0.0) {
        LinkModel payload_link{
            .name = "attached_payload",
            .parent = static_cast<std::int32_t>(payload.parent_link),
            .joint_index = -1,
            .motion = JointMotion::kFixed,
            .joint_axis = {0.0, 0.0, 1.0},
            .joint_multiplier = 1.0,
            .joint_offset = 0.0,
            .parent_to_link = payload.parent_to_payload,
            .inertia = payload.inertia,
        };
        links.push_back(payload_link);
    }

    std::vector<LinkModel> links;
    std::vector<Matrix3> rotations;
    std::vector<Vector3> translations;
    std::vector<SpatialVector> spatial_velocity;
    std::vector<SpatialVector> spatial_acceleration;
    std::vector<SpatialVector> spatial_force;
    std::vector<double> zero;
};

RneaModel::RneaModel(ModelView model, const AttachedPayload& payload)
    : implementation_(std::make_unique<Impl>(model, payload)),
      dof_(model.degrees_of_freedom) {
    if (model.links.empty() || dof_ == 0 ||
        payload.parent_link >= model.links.size() || !finite(payload.parent_to_payload) ||
        !validRotation(payload.parent_to_payload.rotation) ||
        !finite(payload.inertia)) {
        return;
    }
    for (std::size_t index = 0; index < model.links.size(); ++index) {
        LinkModel& link = implementation_->links[index];
        if (link.name == nullptr || link.parent >= static_cast<std::int32_t>(index) ||
            link.parent < -1 || !finite(link.parent_to_link) ||
            !validRotation(link.parent_to_link.rotation) || !finite(link.inertia) ||
            !finite(link.joint_multiplier) || !finite(link.joint_offset)) {
            return;
        }
        if (link.motion != JointMotion::kFixed &&
            link.motion != JointMotion::kRevolute &&
            link.motion != JointMotion::kPrismatic) {
            return;
        }
        if (link.motion == JointMotion::kFixed) {
            if (link.joint_index != -1) {
                return;
            }
            continue;
        }
        if (link.joint_index < 0 || static_cast<std::size_t>(link.joint_index) >= dof_ ||
            !finite(link.joint_axis)) {
            return;
        }
        const double norm = std::sqrt(
            link.joint_axis[0] * link.joint_axis[0] +
            link.joint_axis[1] * link.joint_axis[1] +
            link.joint_axis[2] * link.joint_axis[2]);
        if (!finite(norm) || norm < 1e-12) {
            return;
        }
        for (double& component : link.joint_axis) {
            component /= norm;
        }
    }
    valid_ = true;
}

RneaModel::~RneaModel() = default;
RneaModel::RneaModel(RneaModel&&) noexcept = default;
RneaModel& RneaModel::operator=(RneaModel&&) noexcept = default;

bool RneaModel::gravity(
    std::span<const double> position,
    std::span<double> output) noexcept {
    if (!implementation_) {
        return false;
    }
    return inverseDynamics(
        position, implementation_->zero, implementation_->zero, output);
}

bool RneaModel::inverseDynamics(
    std::span<const double> position,
    std::span<const double> velocity,
    std::span<const double> acceleration,
    std::span<double> output) noexcept {
    std::fill(output.begin(), output.end(), 0.0);
    if (!valid_ || position.size() != dof_ || velocity.size() != dof_ ||
        acceleration.size() != dof_ || output.size() != dof_ ||
        !std::all_of(position.begin(), position.end(), [](double value) { return finite(value); }) ||
        !std::all_of(velocity.begin(), velocity.end(), [](double value) { return finite(value); }) ||
        !std::all_of(acceleration.begin(), acceleration.end(), [](double value) { return finite(value); })) {
        return false;
    }

    Impl& workspace = *implementation_;
    constexpr SpatialVector gravity_spatial{0.0, 0.0, 0.0, 0.0, 0.0, 9.81};

    for (std::size_t link_index = 0; link_index < workspace.links.size(); ++link_index) {
        const LinkModel& link = workspace.links[link_index];
        double q = 0.0;
        SpatialVector joint_velocity{};
        SpatialVector joint_acceleration{};
        if (link.motion != JointMotion::kFixed) {
            const std::size_t joint_index = static_cast<std::size_t>(link.joint_index);
            q = link.joint_multiplier * position[joint_index] + link.joint_offset;
            joint_velocity = jointSpatialVector(
                link, link.joint_multiplier * velocity[joint_index]);
            joint_acceleration = jointSpatialVector(
                link, link.joint_multiplier * acceleration[joint_index]);
        }

        computeTransform(
            link, q, workspace.rotations[link_index], workspace.translations[link_index]);
        if (link.parent < 0) {
            workspace.spatial_velocity[link_index] = joint_velocity;
            workspace.spatial_acceleration[link_index] = spatialTransformMotion(
                workspace.rotations[link_index],
                workspace.translations[link_index],
                gravity_spatial);
        } else {
            const std::size_t parent = static_cast<std::size_t>(link.parent);
            workspace.spatial_velocity[link_index] = spatialTransformMotion(
                workspace.rotations[link_index],
                workspace.translations[link_index],
                workspace.spatial_velocity[parent]);
            workspace.spatial_acceleration[link_index] = spatialTransformMotion(
                workspace.rotations[link_index],
                workspace.translations[link_index],
                workspace.spatial_acceleration[parent]);
            for (std::size_t component = 0; component < 6; ++component) {
                workspace.spatial_velocity[link_index][component] += joint_velocity[component];
            }
        }
        for (std::size_t component = 0; component < 6; ++component) {
            workspace.spatial_acceleration[link_index][component] +=
                joint_acceleration[component];
        }
        const SpatialVector coriolis = motionCross(
            workspace.spatial_velocity[link_index], joint_velocity);
        for (std::size_t component = 0; component < 6; ++component) {
            workspace.spatial_acceleration[link_index][component] += coriolis[component];
        }

        const SpatialVector inertia_velocity = spatialInertiaTimes(
            link.inertia, workspace.spatial_velocity[link_index]);
        const SpatialVector inertia_acceleration = spatialInertiaTimes(
            link.inertia, workspace.spatial_acceleration[link_index]);
        const SpatialVector velocity_force = forceCross(
            workspace.spatial_velocity[link_index], inertia_velocity);
        for (std::size_t component = 0; component < 6; ++component) {
            workspace.spatial_force[link_index][component] =
                inertia_acceleration[component] + velocity_force[component];
        }
    }

    for (std::size_t reverse = workspace.links.size(); reverse-- > 0;) {
        const LinkModel& link = workspace.links[reverse];
        if (link.motion != JointMotion::kFixed) {
            const std::size_t joint_index = static_cast<std::size_t>(link.joint_index);
            output[joint_index] += link.joint_multiplier *
                jointProjection(link, workspace.spatial_force[reverse]);
        }
        if (link.parent >= 0) {
            const std::size_t parent = static_cast<std::size_t>(link.parent);
            const SpatialVector parent_force = spatialTransformForceTranspose(
                workspace.rotations[reverse],
                workspace.translations[reverse],
                workspace.spatial_force[reverse]);
            for (std::size_t component = 0; component < 6; ++component) {
                workspace.spatial_force[parent][component] += parent_force[component];
            }
        }
    }
    return std::all_of(output.begin(), output.end(), [](double value) { return finite(value); });
}

bool RneaModel::updateLinkMass(std::string_view link_name, double mass_kg) noexcept {
    if (!valid_ || !finite(mass_kg) || mass_kg < 0.0) {
        return false;
    }
    LinkId link_id = kInvalidLinkId;
    if (!findLink(link_name, link_id)) {
        return false;
    }
    implementation_->links[link_id].inertia.mass_kg = mass_kg;
    return true;
}

bool RneaModel::updateLinkInertia(
    std::string_view link_name,
    const InertialProperties& properties) noexcept {
    if (!valid_ || !finite(properties)) {
        return false;
    }
    LinkId link_id = kInvalidLinkId;
    if (!findLink(link_name, link_id)) {
        return false;
    }
    implementation_->links[link_id].inertia = properties;
    return true;
}

bool RneaModel::updateAttachedPayload(const AttachedPayload& payload) noexcept {
    if (!valid_ || payload.parent_link >= implementation_->links.size() - 1 ||
        !finite(payload.parent_to_payload) || !finite(payload.inertia)) {
        return false;
    }
    if (!validRotation(payload.parent_to_payload.rotation)) {
        return false;
    }
    LinkModel& link = implementation_->links.back();
    link.parent = static_cast<std::int32_t>(payload.parent_link);
    link.parent_to_link = payload.parent_to_payload;
    link.inertia = payload.inertia;
    return true;
}

bool RneaModel::findLink(std::string_view link_name, LinkId& output) const noexcept {
    if (!implementation_) {
        return false;
    }
    const std::size_t model_link_count = implementation_->links.size() - 1;
    for (std::size_t index = 0; index < model_link_count; ++index) {
        if (implementation_->links[index].name != nullptr &&
            link_name == implementation_->links[index].name) {
            output = index;
            return true;
        }
    }
    return false;
}

}  // namespace robot_control
