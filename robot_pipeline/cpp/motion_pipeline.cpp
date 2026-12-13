// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/motion_pipeline.h>
#include "motion_runtime.h"
#include <yam_controller/config.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace robot_deploy {
namespace {
void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
std::atomic<std::uint64_t> next_generation{0};
std::uint64_t new_generation() {
  const auto value = next_generation.fetch_add(1);
  if (value == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("Plan generation exhausted");
  return value + 1;
}
void validate_pose(const std::array<float, 16>& t) {
  for (float v : t) if (!std::isfinite(v)) throw std::invalid_argument("Pose must be finite");
  for (int j = 0; j < 4; ++j) if (std::abs(t[12+j] - (j == 3 ? 1.F : 0.F)) > 1.e-5F)
    throw std::invalid_argument("Invalid homogeneous pose");
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    float dot = 0; for (int k = 0; k < 3; ++k) dot += t[k*4+i]*t[k*4+j];
    if (std::abs(dot - (i == j ? 1.F : 0.F)) > 1.e-4F) throw std::invalid_argument("Pose rotation must be orthonormal");
  }
  const float determinant = t[0]*(t[5]*t[10]-t[6]*t[9])-t[1]*(t[4]*t[10]-t[6]*t[8])+t[2]*(t[4]*t[9]-t[5]*t[8]);
  if (std::abs(determinant-1.F)>1.e-4F) throw std::invalid_argument("Pose rotation must be proper");
}
constexpr std::array<float, 16> kIdentity{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
}
class MotionPipeline::Impl {
 public:
  Impl(const std::filesystem::path& artifacts, const curobo::robot::Scene& scene) {
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&start_device), 7 * sizeof(float)));
      check_cuda(cudaMalloc(reinterpret_cast<void**>(&goal_device), 7 * sizeof(float)));
      motion = std::make_unique<MotionRuntime>(artifacts.string(), &scene, 100, stream);
      std::array<float, 7> joints;
      check_cuda(cudaMemcpyAsync(joints.data(), motion->default_joint_position(), sizeof(joints), cudaMemcpyDeviceToHost, stream));
      check_cuda(cudaStreamSynchronize(stream));
      std::copy(joints.begin(), joints.end(), home.begin());
    } catch (...) { cleanup(); throw; }
  }
  ~Impl() { cleanup(); }
  void cleanup() noexcept {
    if (stream) cudaStreamSynchronize(stream);
    motion.reset(); cudaFree(goal_device); cudaFree(start_device);
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr; goal_device = start_device = nullptr;
  }
  void upload(const JointPosition& joints, float* device) {
    const auto config = yam::ControllerConfig::yamDefaults();
    std::array<float, 7> values;
    for (std::size_t i = 0; i < 7; ++i) {
      if (!std::isfinite(joints[i]) || joints[i] < config.limits[i].soft_min || joints[i] > config.limits[i].soft_max)
        throw std::invalid_argument("Planning joints exceed canonical controller limits");
      values[i] = joints[i];
    }
    check_cuda(cudaMemcpyAsync(device, values.data(), sizeof(values), cudaMemcpyHostToDevice, stream));
    check_cuda(cudaStreamSynchronize(stream));
  }
  PlanResult finish(bool success, int count, PhaseKind kind) {
    PlanResult result;
    result.plan.generation = generation;
    result.plan.speeds = speeds;
    if (!success) { result.reason = "Planner did not find a feasible retimed path"; return result; }
    result.plan.phases = motion->download_retimed_phases(count);
    constexpr std::array kinds{PhaseKind::Approach, PhaseKind::Insert, PhaseKind::Lift};
    for (int i = 0; i < count; ++i) {
      auto& phase = result.plan.phases[i];
      phase.kind = count == 3 ? kinds[i] : kind;
      if (!phase.spatial_controls.empty() && std::all_of(phase.spatial_controls.begin(), phase.spatial_controls.end(),
          [&](const auto& control) { return control == phase.spatial_controls.front(); })) phase.duration = 0;
    }
    preflight_plan(result.plan);
    result.success = true;
    return result;
  }
  mutable std::mutex mutex;
  ExecutionSpeeds speeds;
  std::uint64_t generation{0};
  cudaStream_t stream{nullptr};
  float* start_device{nullptr};
  float* goal_device{nullptr};
  JointPosition home;
  std::unique_ptr<MotionRuntime> motion;
};
MotionPipeline::MotionPipeline(const std::filesystem::path& artifacts, const curobo::robot::Scene& scene)
    : impl_(std::make_unique<Impl>(artifacts, scene)) {}
MotionPipeline::~MotionPipeline() = default;
void MotionPipeline::set_speeds(ExecutionSpeeds speeds) {
  speeds.validate();
  std::lock_guard lock(impl_->mutex);
  impl_->motion->set_execution_speed_scale(speeds.arm, speeds.grasp_insertion);
  impl_->speeds = speeds; impl_->generation = new_generation();
}
JointPosition MotionPipeline::home() const { return impl_->home; }
bool MotionPipeline::current(const RetimedPlan& plan) const {
  std::lock_guard lock(impl_->mutex);
  return plan.generation && plan.generation == impl_->generation;
}
PlanResult MotionPipeline::plan_configuration(const JointPosition& start, const JointPosition& goal) {
  std::lock_guard lock(impl_->mutex);
  impl_->generation = new_generation(); // Invalidate retained tokens even if a new solve throws.
  impl_->upload(start, impl_->start_device); impl_->upload(goal, impl_->goal_device);
  const auto result = impl_->motion->plan_configuration(impl_->goal_device, impl_->start_device);
  return impl_->finish(result.success, 1, PhaseKind::Configuration);
}
PlanResult MotionPipeline::plan_home(const JointPosition& start) {
  std::lock_guard lock(impl_->mutex);
  impl_->generation = new_generation();
  impl_->upload(start, impl_->start_device);
  const auto result = impl_->motion->plan_home(impl_->start_device);
  return impl_->finish(result.success, 1, PhaseKind::Home);
}
int MotionPipeline::attachment_sphere_capacity() const {
  std::lock_guard lock(impl_->mutex); return impl_->motion->attachment_sphere_capacity();
}
void MotionPipeline::attach_payload(const std::vector<std::array<float, 4>>& spheres) {
  std::lock_guard lock(impl_->mutex);
  impl_->generation = new_generation();
  if (spheres.empty() || spheres.size() > static_cast<std::size_t>(impl_->motion->attachment_sphere_capacity()))
    throw std::invalid_argument("Attachment sphere count exceeds planner capacity");
  for (const auto& sphere : spheres) {
    for (float v : sphere) if (!std::isfinite(v)) throw std::invalid_argument("Attachment spheres must be finite");
    if (sphere[3] <= 0) throw std::invalid_argument("Attachment sphere radius must be positive");
  }
  impl_->motion->attach_payload(spheres);
}
void MotionPipeline::detach_payload() {
  std::lock_guard lock(impl_->mutex); impl_->generation = new_generation(); impl_->motion->detach_payload();
}
PlanResult MotionPipeline::plan_pose(const JointPosition& start, const std::array<float, 16>& target) {
  std::lock_guard lock(impl_->mutex);
  impl_->generation = new_generation();
  validate_pose(target);
  impl_->upload(start, impl_->start_device);
  const auto result = impl_->motion->plan_pose(target, impl_->start_device);
  return impl_->finish(result.success, 1, PhaseKind::Transfer);
}
PlanResult MotionPipeline::plan_grasp(const JointPosition& start, const float* grasps, int count) {
  std::lock_guard lock(impl_->mutex);
  impl_->generation = new_generation();
  if (!grasps || count < 1 || count > 100) throw std::invalid_argument("Grasp input requires 1..100 CUDA transforms");
  impl_->upload(start, impl_->start_device);
  GraspMotionOptions options;
  options.approach_offset = -.15F; options.lift_offset = .15F;
  options.lift_in_robot_z = true; options.double_pass_constrained_phases = false;
  options.objects_only_finger_collision = true;
  const auto result = impl_->motion->plan_grasp(grasps, count, impl_->start_device, kIdentity, options);
  const bool success = result.status == 0 && std::all_of(result.phase_success.begin(), result.phase_success.end(), [](auto value) { return value != 0; });
  auto output = impl_->finish(success, 3, PhaseKind::Approach);
  if (!success) {
    output.reason += "; grasp status=" + std::to_string(result.status) +
        ", goal=" + std::to_string(result.goalset_index) + ", phases=" +
        std::to_string(result.phase_success[0]) + "," +
        std::to_string(result.phase_success[1]) + "," +
        std::to_string(result.phase_success[2]);
  }
  return output;
}
}  // namespace robot_deploy
