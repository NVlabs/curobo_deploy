// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace robot_deploy {

using JointPosition = std::array<double, 7>;
using SpatialControl = std::array<float, 6>;

enum class ExecutionMode { Preview, Execute };
enum class PhaseKind { Configuration, Approach, Insert, Lift, Transfer, Home };

struct ExecutionSpeeds {
  float arm{0.5F};
  float grasp_insertion{0.8F};  // Shared insertion and lift multiplier.
  void validate() const;
  float for_phase(PhaseKind kind) const;
};

// Owns executable controls; planner scratch and preview samples are never borrowed.
struct RetimedMotionPhase {
  std::vector<SpatialControl> spatial_controls;
  std::array<float, 32> timing_controls{};
  float duration{0.0F};
  float execution_speed_scale{0.0F};
  float payload_mass_kg{0.0F};
  PhaseKind kind{PhaseKind::Configuration};
};

struct RetimedPlan {
  std::uint64_t generation{0};
  ExecutionSpeeds speeds;
  std::vector<RetimedMotionPhase> phases;
};

// Native controller admission; no CUDA, IPC, or Python needed.
double admit_retimed_controls(std::span<const std::array<double, 6>> spatial,
                             std::span<const double> timing, double speed,
                             double gripper, const JointPosition& held);
double admit_phase(const RetimedMotionPhase& phase, double speed,
                   const JointPosition& held);
void preflight_plan(const RetimedPlan& plan);

}  // namespace robot_deploy
