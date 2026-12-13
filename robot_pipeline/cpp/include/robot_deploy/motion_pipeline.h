// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <robot_deploy/execution.h>
#include <cuda_runtime_api.h>

#include <array>
#include <filesystem>
#include <memory>
#include <string>

namespace curobo::robot { class Scene; }
namespace robot_deploy {

struct PlanResult {
  bool success{false};
  std::string reason;
  RetimedPlan plan;
};

// The scene owner serializes updates with calls to this pipeline.
class MotionPipeline final {
 public:
  MotionPipeline(const std::filesystem::path& artifacts, const curobo::robot::Scene& scene);
  ~MotionPipeline();
  MotionPipeline(const MotionPipeline&) = delete;
  MotionPipeline& operator=(const MotionPipeline&) = delete;
  void set_speeds(ExecutionSpeeds speeds);
  JointPosition home() const;
  PlanResult plan_configuration(const JointPosition& start, const JointPosition& goal);
  PlanResult plan_home(const JointPosition& start);
  int attachment_sphere_capacity() const;
  // Sphere centers are in the attached_object link frame; radii must be positive.
  void attach_payload(const std::vector<std::array<float, 4>>& spheres);
  void detach_payload();
  PlanResult plan_pose(const JointPosition& start, const std::array<float, 16>& robot_from_goal);
  // Transforms are CUDA float32[count,4,4]; producer must finish before this call.
  PlanResult plan_grasp(const JointPosition& start, const float* device_grasps, int count);
  // Checks this planner generation; scene owners discard plans on scene updates.
  bool current(const RetimedPlan& plan) const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace robot_deploy
