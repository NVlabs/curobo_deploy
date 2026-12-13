// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/execution.h>
#include <yam_controller/retimed_spline.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace robot_deploy {

void ExecutionSpeeds::validate() const {
  if (!std::isfinite(arm) || arm < 0.1F || arm > 1.0F)
    throw std::invalid_argument("Arm speed must be in [0.1, 1]");
  if (!std::isfinite(grasp_insertion) || grasp_insertion <= 0 || grasp_insertion > 1 || arm * grasp_insertion <= 0)
    throw std::invalid_argument("Grasp insertion speed must be in (0, 1]");
}

float ExecutionSpeeds::for_phase(PhaseKind kind) const {
  validate();
  return arm * ((kind == PhaseKind::Insert || kind == PhaseKind::Lift) ? grasp_insertion : 1.0F);
}

double admit_retimed_controls(std::span<const std::array<double, 6>> spatial,
                             std::span<const double> timing, double speed,
                             double gripper, const JointPosition& held_position) {
  if (spatial.size() < 7 || spatial.size() > yam::kMaxSpatialControls ||
      timing.size() != yam::kTimingControls)
    throw std::invalid_argument("Retimed phase requires 7..70 six-joint controls and 32 timing controls");
  yam::RetimedSplineCommandV2 command;
  command.num_spatial_controls = spatial.size();
  command.speed_scale = speed;
  command.gripper_position = gripper;
  command.valid_until_monotonic_ns = std::numeric_limits<std::uint64_t>::max();
  yam::KinematicState held;
  held.position = held_position;
  for (std::size_t i = 0; i < spatial.size(); ++i)
    std::copy(spatial[i].begin(), spatial[i].end(), command.spatial_controls[i]);
  std::copy(timing.begin(), timing.end(), command.timing_controls);
  const auto admitted = yam::buildRetimedSpline(command, held, yam::ControllerConfig::yamDefaults());
  if (!admitted.ok)
    throw std::invalid_argument("Retimed controller preflight: " + admitted.message);
  return admitted.trajectory.durationS();
}

double admit_phase(const RetimedMotionPhase& phase, double speed, const JointPosition& held) {
  if (!std::isfinite(phase.execution_speed_scale) || !std::isfinite(speed) || speed <= 0 ||
      std::abs(phase.execution_speed_scale - speed) > 1.e-6 * speed)
    throw std::invalid_argument("Execution speed changed since time optimization; replan before execution");
  if (!std::isfinite(phase.duration) || phase.duration < 0 ||
      !std::isfinite(phase.payload_mass_kg) ||
      (phase.payload_mass_kg != 0.0F && phase.payload_mass_kg != 0.1F))
    throw std::invalid_argument("Invalid retimed duration or payload");
  if (phase.spatial_controls.size() > yam::kMaxSpatialControls)
    throw std::invalid_argument("Too many spatial controls");
  std::array<std::array<double, 6>, yam::kMaxSpatialControls> spatial;
  std::array<double, 32> timing;
  for (std::size_t i = 0; i < phase.spatial_controls.size(); ++i)
    std::copy(phase.spatial_controls[i].begin(), phase.spatial_controls[i].end(), spatial[i].begin());
  std::copy(phase.timing_controls.begin(), phase.timing_controls.end(), timing.begin());
  return admit_retimed_controls({spatial.data(), phase.spatial_controls.size()}, timing, speed, held[6], held);
}

void preflight_plan(const RetimedPlan& plan) {
  plan.speeds.validate();
  if (!plan.generation || (plan.phases.size() != 1 && plan.phases.size() != 3))
    throw std::invalid_argument("Plan requires a generation and one or three retimed phases");
  for (std::size_t i = 0; i < plan.phases.size(); ++i) {
    const auto& phase = plan.phases[i];
    if (plan.phases.size() == 3) {
      constexpr std::array kinds{PhaseKind::Approach, PhaseKind::Insert, PhaseKind::Lift};
      if (phase.kind != kinds[i] || phase.payload_mass_kg != (i == 2 ? .1F : 0.F))
        throw std::invalid_argument("Grasp phase order or payload is invalid");
    } else if (phase.kind != PhaseKind::Configuration && phase.kind != PhaseKind::Transfer && phase.kind != PhaseKind::Home) {
      throw std::invalid_argument("Single phase must be configuration, transfer, or home");
    }
    if (phase.spatial_controls.empty()) throw std::invalid_argument("Missing executable controls");
    JointPosition held{};
    std::copy(phase.spatial_controls.front().begin(), phase.spatial_controls.front().end(), held.begin());
    held[6] = -.045;
    admit_phase(phase, plan.speeds.for_phase(phase.kind), held);
    if (i > 0) {
      const auto& previous = plan.phases[i - 1].spatial_controls.back();
      for (std::size_t j = 0; j < 6; ++j)
        if (std::abs(previous[j] - phase.spatial_controls.front()[j]) > 1.e-6F)
          throw std::invalid_argument("Grasp phases do not share a held arm reference");
    }
  }
}
}  // namespace robot_deploy
