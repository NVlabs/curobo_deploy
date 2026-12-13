// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "motion_runtime.h"

#include "motion_kernels.h"
#include "drop_goalset.h"

#include <curobo_robot_runtime/kinematics.h>
#include <curobo_robot_runtime/motion_planner.h>
#include <curobo_robot_runtime/scene.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace robot_deploy {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class DeviceAllocation final {
 public:
  DeviceAllocation() = default;
  explicit DeviceAllocation(std::size_t bytes) { allocate(bytes); }
  ~DeviceAllocation() { cudaFree(pointer_); }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  void allocate(std::size_t bytes) {
    cudaFree(pointer_);
    pointer_ = nullptr;
    bytes_ = bytes;
    check_cuda(cudaMalloc(&pointer_, std::max<std::size_t>(bytes, 1)),
               "allocate motion buffer");
  }
  void* data() const noexcept { return pointer_; }
  std::size_t bytes() const noexcept { return bytes_; }

  template <typename T>
  T* as(std::size_t offset = 0) const noexcept {
    return static_cast<T*>(pointer_) + offset;
  }

 private:
  void* pointer_{nullptr};
  std::size_t bytes_{0};
};

std::vector<float> read_default_joint_position(
    const std::filesystem::path& artifact_directory, int joint_count) {
  const auto path = artifact_directory / "default_joint_position.f32";
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() !=
                     static_cast<std::streamoff>(joint_count * sizeof(float))) {
    throw std::runtime_error("Invalid default joint position: " + path.string());
  }
  std::vector<float> values(static_cast<std::size_t>(joint_count));
  stream.seekg(0);
  stream.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!stream) {
    throw std::runtime_error("Could not read default joint position: " +
                             path.string());
  }
  return values;
}

std::array<float, 4> quaternion_wxyz(
    const std::array<float, 16>& transform) {
  std::array<float, 4> quaternion{};
  const float trace = transform[0] + transform[5] + transform[10];
  if (trace > 0.0F) {
    const float scale = 2.0F * std::sqrt(trace + 1.0F);
    quaternion = {0.25F * scale, (transform[9] - transform[6]) / scale,
                  (transform[2] - transform[8]) / scale,
                  (transform[4] - transform[1]) / scale};
  } else if (transform[0] > transform[5] && transform[0] > transform[10]) {
    const float scale =
        2.0F * std::sqrt(1.0F + transform[0] - transform[5] - transform[10]);
    quaternion = {(transform[9] - transform[6]) / scale, 0.25F * scale,
                  (transform[1] + transform[4]) / scale,
                  (transform[2] + transform[8]) / scale};
  } else if (transform[5] > transform[10]) {
    const float scale =
        2.0F * std::sqrt(1.0F + transform[5] - transform[0] - transform[10]);
    quaternion = {(transform[2] - transform[8]) / scale,
                  (transform[1] + transform[4]) / scale, 0.25F * scale,
                  (transform[6] + transform[9]) / scale};
  } else {
    const float scale =
        2.0F * std::sqrt(1.0F + transform[10] - transform[0] - transform[5]);
    quaternion = {(transform[4] - transform[1]) / scale,
                  (transform[2] + transform[8]) / scale,
                  (transform[6] + transform[9]) / scale, 0.25F * scale};
  }
  float norm_squared = 0.0F;
  for (float value : quaternion) norm_squared += value * value;
  const float inverse_norm = 1.0F / std::sqrt(std::max(norm_squared, 1.0e-12F));
  for (float& value : quaternion) value *= inverse_norm;
  return quaternion;
}

}  // namespace

class MotionRuntime::Impl {
 public:
  Impl(const std::string& artifact_directory,
       const curobo::robot::Scene* scene, int maximum_grasps,
       cudaStream_t stream)
      : maximum_grasps_(maximum_grasps), stream_(stream) {
    if (scene == nullptr || stream_ == nullptr || maximum_grasps_ <= 0) {
      throw std::invalid_argument(
          "Motion planning requires a scene, stream, and positive grasp capacity");
    }
    curobo::robot::MotionPlanningConfig config;
    config.trajectory_optimization.enable_timeopt = true;
    config.trajectory_optimization.execution_speed_scale = execution_speed_scale_;
    config.inverse_kinematics.check_effort_limits = true;
    config.rrt.check_effort_limits = true;
    config.trajectory_optimization.check_effort_limits = true;
    // Use cuRobo's initial budget: up to 100 iterations, checked every 50.
    config.trajectory_optimization.refinement_iterations = 25;
    config.trajectory_optimization.finetune_attempts = 1;
    config.trajectory_optimization.initial_dt_scale = 1.25F;
    config.trajectory_optimization.finetune_dt_scale = 0.6F;
    config.trajectory_optimization.collision_activation_distance = 0.01F;
    config.inverse_kinematics.max_goalset = maximum_grasps_;
    planner_ = std::make_unique<curobo::robot::MotionPlanner>(
        artifact_directory, config, scene);
    const auto payload_path = std::filesystem::path(artifact_directory) / "payload_com.f32";
    std::ifstream payload_file(payload_path, std::ios::binary | std::ios::ate);
    if (!payload_file || payload_file.tellg() != sizeof(payload_com_)) {
      throw std::runtime_error("Regenerate planning artifacts: missing payload COM");
    }
    payload_file.seekg(0);
    payload_file.read(reinterpret_cast<char*>(payload_com_.data()), sizeof(payload_com_));
    if (!payload_file || !std::all_of(payload_com_.begin(), payload_com_.end(),
                                     [](float v) { return std::isfinite(v); })) {
      throw std::runtime_error("Invalid planning payload COM");
    }
    planner_->set_collision_mask(1U | 2U);  // COMMON + full robot-filtered ESDF.
    kinematics_ =
        std::make_unique<curobo::robot::Kinematics>(artifact_directory, 0);
    const auto robot = planner_->robot_info();
    const auto kinematics_info = kinematics_->info();
    const auto planner_info = planner_->info();
    if (robot.num_tool_frames != 1 || robot.num_dof <= 0 ||
        kinematics_info.num_tool_frames != 1 ||
        kinematics_info.num_dof != robot.num_dof ||
        planner_info.trajectory_steps <= 0 || planner_info.num_knots <= 0) {
      throw std::runtime_error(
          "Motion artifact must have one tool frame and fixed trajectories");
    }
    if (robot.num_dof != 6) {
      throw std::runtime_error("Planning requires six arm joints with fixed-open jaws");
    }
    // External buffers retain the measured/commanded gripper for rendering and
    // controller handoff. cuRobo consumes only the first six arm coordinates.
    info_.joint_count = 7;
    info_.trajectory_steps = planner_info.trajectory_steps;
    info_.maximum_grasps = maximum_grasps_;
    knot_elements_ = static_cast<std::size_t>(planner_info.num_knots) *
                     6;
    trajectory_elements_ =
        static_cast<std::size_t>(info_.trajectory_steps) * 6;

    goal_positions_.allocate(static_cast<std::size_t>(maximum_grasps_) * 3 *
                             sizeof(float));
    goal_quaternions_.allocate(
        static_cast<std::size_t>(maximum_grasps_) * 4 * sizeof(float));
    robot_from_source_.allocate(16 * sizeof(float));
    default_joint_position_.allocate(
        static_cast<std::size_t>(info_.joint_count) * sizeof(float));
    current_joint_position_.allocate(
        static_cast<std::size_t>(info_.joint_count) * sizeof(float));
    tool_position_.allocate(3 * sizeof(float));
    tool_quaternion_.allocate(4 * sizeof(float));
    tool_jacobian_.allocate(
        static_cast<std::size_t>(6 * info_.joint_count) * sizeof(float));
    phase_knots_.allocate(3 * knot_elements_ * sizeof(float));
    spatial_control_count_ = planner_info.num_knots + 6;
    phase_spatial_controls_.allocate(3 * spatial_control_count_ * 6 * sizeof(float));
    phase_timing_controls_.allocate(3 * 32 * sizeof(float));
    phase_retimed_duration_.allocate(3 * sizeof(float));
    phase_positions_.allocate(3 * trajectory_elements_ * sizeof(float));
    phase_velocities_.allocate(3 * trajectory_elements_ * sizeof(float));
    phase_accelerations_.allocate(3 * trajectory_elements_ * sizeof(float));
    phase_jerks_.allocate(3 * trajectory_elements_ * sizeof(float));
    full_positions_.allocate(3 * info_.trajectory_steps * 7 * sizeof(float));
    full_velocities_.allocate(3 * info_.trajectory_steps * 7 * sizeof(float));
    full_accelerations_.allocate(3 * info_.trajectory_steps * 7 * sizeof(float));
    phase_success_.allocate(3 * sizeof(std::uint8_t));
    phase_cost_.allocate(3 * sizeof(float));
    phase_collision_cost_.allocate(3 * sizeof(float));
    phase_dt_.allocate(3 * sizeof(float));
    phase_used_rrt_.allocate(3 * sizeof(std::uint8_t));
    phase_rrt_iterations_.allocate(3 * sizeof(std::int32_t));
    phase_selected_seed_.allocate(3 * sizeof(std::int32_t));
    phase_planning_attempts_.allocate(3 * sizeof(std::int32_t));
    success_.allocate(sizeof(std::uint8_t));
    goalset_success_.allocate(sizeof(std::uint8_t));
    goalset_index_.allocate(sizeof(std::int32_t));
    selected_grasp_configuration_.allocate(
        static_cast<std::size_t>(info_.joint_count) * sizeof(float));
    goalset_position_error_.allocate(sizeof(float));
    goalset_orientation_error_.allocate(sizeof(float));
    goalset_collision_cost_.allocate(sizeof(float));

    auto default_position = read_default_joint_position(
        std::filesystem::path(artifact_directory), 6);
    default_position.push_back(-0.045499F);
    check_cuda(cudaMemcpyAsync(default_joint_position_.data(),
                               default_position.data(),
                               default_joint_position_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload default joint position");
    set_current_joint_position(default_joint_position_.as<float>());
    check_cuda(cudaStreamSynchronize(stream_),
               "wait for motion initialization");
  }

  curobo::robot::GraspPhaseOutput phase(int index) const {
    const auto phase_index = static_cast<std::size_t>(index);
    curobo::robot::GraspPhaseOutput output;
    output.optimized_knots = phase_knots_.as<float>(phase_index * knot_elements_);
    output.trajectory_position =
        phase_positions_.as<float>(phase_index * trajectory_elements_);
    output.trajectory_velocity =
        phase_velocities_.as<float>(phase_index * trajectory_elements_);
    output.trajectory_acceleration =
        phase_accelerations_.as<float>(phase_index * trajectory_elements_);
    output.trajectory_jerk =
        phase_jerks_.as<float>(phase_index * trajectory_elements_);
    output.success = phase_success_.as<std::uint8_t>(phase_index);
    output.cost = phase_cost_.as<float>(phase_index);
    output.collision_cost = phase_collision_cost_.as<float>(phase_index);
    output.trajectory_dt = phase_dt_.as<float>(phase_index);
    output.used_rrt = phase_used_rrt_.as<std::uint8_t>(phase_index);
    output.rrt_iterations =
        phase_rrt_iterations_.as<std::int32_t>(phase_index);
    output.selected_seed =
        phase_selected_seed_.as<std::int32_t>(phase_index);
    output.planning_attempts =
        phase_planning_attempts_.as<std::int32_t>(phase_index);
    output.spatial_controls = phase_spatial_controls_.as<float>(phase_index * spatial_control_count_ * 6);
    output.timing_controls = phase_timing_controls_.as<float>(phase_index * 32);
    output.timeopt_duration = phase_retimed_duration_.as<float>(phase_index);
    return output;
  }

  GraspMotionResult plan(const float* source_from_grasp, int grasp_count,
                         const float* current_joint_position,
                         const std::array<float, 16>& robot_from_source,
                         const GraspMotionOptions& options) {
    set_planning_payload(0.1F);
    if (source_from_grasp == nullptr || grasp_count <= 0 ||
        grasp_count > maximum_grasps_) {
      throw std::invalid_argument("Invalid grasp pose buffer or count");
    }
    if (!std::isfinite(options.approach_offset) ||
        !std::isfinite(options.lift_offset)) {
      throw std::invalid_argument("Grasp offsets must be finite");
    }
    if (current_joint_position == nullptr) {
      current_joint_position = current_joint_position_.as<float>();
    }
    check_cuda(cudaMemsetAsync(phase_success_.data(), 0, phase_success_.bytes(),
                               stream_),
               "clear grasp phase status");
    check_cuda(cudaMemsetAsync(success_.data(), 0, success_.bytes(), stream_),
               "clear grasp status");
    check_cuda(cudaMemsetAsync(goalset_success_.data(), 0,
                               goalset_success_.bytes(), stream_),
               "clear grasp goalset status");
    check_cuda(cudaMemcpyAsync(robot_from_source_.data(),
                               robot_from_source.data(),
                               robot_from_source_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload robot-from-grasp-source transform");
    launch_pack_pose_goals(
        source_from_grasp, robot_from_source_.as<float>(), grasp_count,
        maximum_grasps_,
        goal_positions_.as<float>(), goal_quaternions_.as<float>(), stream_);
    check_cuda(cudaGetLastError(), "pack grasp motion goals");

    curobo::robot::GraspPlanningRequest request;
    request.use_default_collision_links = false;
    if (options.objects_only_finger_collision) {
      request.collision_policy.enabled = true;
      request.collision_policy.contact_links = {"tip_left", "tip_right"};
      request.collision_policy.contact_layer = 4U;
    }
    request.grasp_positions = goal_positions_.as<float>();
    request.grasp_quaternions = goal_quaternions_.as<float>();
    request.current_position = current_joint_position;
    request.num_grasps = maximum_grasps_;
    request.approach = phase(0);
    request.grasp = phase(1);
    request.lift = phase(2);
    request.success = success_.as<std::uint8_t>();
    request.goalset_success = goalset_success_.as<std::uint8_t>();
    request.goalset_index = goalset_index_.as<std::int32_t>();
    request.selected_grasp_configuration =
        selected_grasp_configuration_.as<float>();
    request.goalset_position_error = goalset_position_error_.as<float>();
    request.goalset_orientation_error = goalset_orientation_error_.as<float>();
    request.goalset_collision_cost = goalset_collision_cost_.as<float>();
    request.stream = stream_;
    request.grasp_approach_offset = options.approach_offset;
    request.grasp_lift_offset = options.lift_in_robot_z
        ? std::abs(options.lift_offset)
        : options.lift_offset;
    request.grasp_lift_in_tool_frame = !options.lift_in_robot_z;
    // curobo_dev tracks Cartesian waypoint references for insertion and lift.
    // Keep its native 2 cm / 10 degree path tolerances explicit at this boundary.
    request.grasp_path_position_tolerance = 0.02F;
    request.grasp_path_orientation_tolerance = 0.174532925F;
    request.lift_path_position_tolerance = 0.02F;
    request.lift_path_orientation_tolerance = 0.174532925F;
    request.use_double_pass_trajopt_for_constrained_phases =
        options.double_pass_constrained_phases;
    request.phase_execution_speed_scales = {execution_speed_scale_,
        execution_speed_scale_ * grasp_insertion_scale_,
        execution_speed_scale_ * grasp_insertion_scale_};
    phase_execution_speeds_ = request.phase_execution_speed_scales;
    for (int i = 0; i < 3; ++i) {
      curobo::robot::LinkInertialUpdate update;
      update.link_name = "attached_object";
      update.mass = i == 2 ? 0.1F : 0.0F;
      update.center_of_mass = payload_com_;
      update.inertia = std::array<float, 6>{};
      request.phase_inertial_updates[i] = {update};
    }

    const auto started = std::chrono::steady_clock::now();
    const auto status = planner_->plan_grasp(request);
    const auto finished = std::chrono::steady_clock::now();
    GraspMotionResult result;
    result.status = static_cast<int>(status);
    result.elapsed_ms = std::chrono::duration<float, std::milli>(finished - started)
                            .count();
    check_cuda(cudaMemcpyAsync(&result.goalset_index, goalset_index_.data(),
                               sizeof(result.goalset_index),
                               cudaMemcpyDeviceToHost, stream_),
               "download grasp goal index");
    check_cuda(cudaMemcpyAsync(result.phase_success.data(),
                               phase_success_.data(), phase_success_.bytes(),
                               cudaMemcpyDeviceToHost, stream_),
               "download grasp phase status");
    check_cuda(cudaMemcpyAsync(result.trajectory_dt.data(), phase_dt_.data(),
                               phase_dt_.bytes(), cudaMemcpyDeviceToHost,
                               stream_),
               "download grasp trajectory dt");
    check_cuda(cudaMemcpyAsync(result.used_rrt.data(), phase_used_rrt_.data(),
                               phase_used_rrt_.bytes(), cudaMemcpyDeviceToHost,
                               stream_),
               "download grasp RRT status");
    check_cuda(cudaMemcpyAsync(result.rrt_iterations.data(),
                               phase_rrt_iterations_.data(),
                               phase_rrt_iterations_.bytes(),
                               cudaMemcpyDeviceToHost, stream_),
               "download grasp RRT iterations");
    check_cuda(cudaStreamSynchronize(stream_), "wait for grasp motion outputs");
    if (result.goalset_index >= 0) result.goalset_index %= grasp_count;
    expand_trajectory(3, current_joint_position);
    result.trajectory_positions = full_positions_.as<float>();
    result.trajectory_velocities = full_velocities_.as<float>();
    result.trajectory_accelerations = full_accelerations_.as<float>();
    result.default_joint_position = default_joint_position_.as<float>();
    return result;
  }

  PoseMotionResult plan_pose(
      const std::array<float, 16>& robot_from_goal,
      const float* current_joint_position) {
    set_planning_payload(0.1F);
    if (current_joint_position == nullptr) {
      current_joint_position = current_joint_position_.as<float>();
    }
    const std::array<float, 3> position{
        robot_from_goal[3], robot_from_goal[7], robot_from_goal[11]};
    const auto quaternion = quaternion_wxyz(robot_from_goal);
    check_cuda(cudaMemcpyAsync(goal_positions_.data(), position.data(),
                               sizeof(position), cudaMemcpyHostToDevice,
                               stream_),
               "upload pose target position");
    check_cuda(cudaMemcpyAsync(goal_quaternions_.data(), quaternion.data(),
                               sizeof(quaternion), cudaMemcpyHostToDevice,
                               stream_),
               "upload pose target orientation");
    check_cuda(cudaMemsetAsync(phase_success_.data(), 0, sizeof(std::uint8_t),
                               stream_),
               "clear pose plan status");
    const auto output = phase(0);
    curobo::robot::PoseMotionPlanningRequest request;
    request.finetune_attempts = 1;
    request.finetune_dt_scale = 0.6F;
    request.goal_positions = goal_positions_.as<float>();
    request.goal_quaternions = goal_quaternions_.as<float>();
    request.current_position = current_joint_position;
    request.selected_goal_position = selected_grasp_configuration_.as<float>();
    request.optimized_knots = output.optimized_knots;
    request.trajectory_position = output.trajectory_position;
    request.trajectory_velocity = output.trajectory_velocity;
    request.trajectory_acceleration = output.trajectory_acceleration;
    request.trajectory_jerk = output.trajectory_jerk;
    request.success = output.success;
    request.cost = output.cost;
    request.collision_cost = output.collision_cost;
    request.trajectory_dt = output.trajectory_dt;
    request.position_error = goalset_position_error_.as<float>();
    request.orientation_error = goalset_orientation_error_.as<float>();
    request.used_rrt = output.used_rrt;
    request.rrt_iterations = output.rrt_iterations;
    request.selected_seed = output.selected_seed;
    request.planning_attempts = output.planning_attempts;
    request.stream = stream_;

    const auto started = std::chrono::steady_clock::now();
    planner_->plan_pose(request);
    copy_retimed_phase(0);
    const auto finished = std::chrono::steady_clock::now();
    PoseMotionResult result;
    std::uint8_t success = 0;
    std::uint8_t used_rrt = 0;
    result.elapsed_ms =
        std::chrono::duration<float, std::milli>(finished - started).count();
    check_cuda(cudaMemcpyAsync(&success, output.success,
                               sizeof(std::uint8_t), cudaMemcpyDeviceToHost,
                               stream_),
               "download pose plan status");
    check_cuda(cudaMemcpyAsync(&result.cost, output.cost, sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "download pose plan cost");
    check_cuda(cudaMemcpyAsync(&result.collision_cost, output.collision_cost,
                               sizeof(float), cudaMemcpyDeviceToHost, stream_),
               "download pose collision cost");
    check_cuda(cudaMemcpyAsync(&result.trajectory_dt, output.trajectory_dt,
                               sizeof(float), cudaMemcpyDeviceToHost, stream_),
               "download pose trajectory dt");
    check_cuda(cudaMemcpyAsync(&result.position_error,
                               goalset_position_error_.data(), sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "download pose position error");
    check_cuda(cudaMemcpyAsync(&result.orientation_error,
                               goalset_orientation_error_.data(), sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "download pose orientation error");
    check_cuda(cudaMemcpyAsync(&used_rrt, output.used_rrt,
                               sizeof(std::uint8_t), cudaMemcpyDeviceToHost,
                               stream_),
               "download pose RRT status");
    check_cuda(cudaMemcpyAsync(&result.rrt_iterations,
                               output.rrt_iterations, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream_),
               "download pose RRT iterations");
    check_cuda(cudaMemcpyAsync(&result.planning_attempts,
                               output.planning_attempts, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream_),
               "download pose planning attempts");
    check_cuda(cudaStreamSynchronize(stream_), "wait for pose motion outputs");
    result.success = success != 0;
    result.used_rrt = used_rrt != 0;
    expand_trajectory(1, current_joint_position);
    result.trajectory_positions = full_positions_.as<float>();
    result.trajectory_velocities = full_velocities_.as<float>();
    result.trajectory_accelerations = full_accelerations_.as<float>();
    result.default_joint_position = default_joint_position_.as<float>();
    return result;
  }

  std::vector<std::array<float, 16>> prepare_drop_goalset(
      const std::array<float, 16>& center, bool force) {
    if (!force && drop_cache_valid_ && center == drop_center_) return drop_goals_;
    drop_cache_valid_ = false;
    drop_goals_.clear();
    set_planning_payload(.1F);
    if (!drop_setup_ik_) {
      auto config = planner_->config().inverse_kinematics;
      config.max_batch_size = 100;
      config.max_goalset = 1;
      // Setup and live selection share scene, spheres, and inertial updates.
      drop_setup_ik_ = planner_->create_inverse_kinematics(config);
      config.max_batch_size = 1;
      config.max_goalset = 50;
      drop_live_ik_ = planner_->create_inverse_kinematics(config);
      drop_positions_.allocate(100 * 3 * sizeof(float));
      drop_quaternions_.allocate(100 * 4 * sizeof(float));
      drop_current_.allocate(100 * 6 * sizeof(float));
      drop_solutions_.allocate(100 * 6 * sizeof(float));
      drop_success_.allocate(100 * sizeof(std::uint8_t));
      drop_metrics_.allocate(100 * 3 * sizeof(float));
      drop_index_.allocate(sizeof(std::int32_t));
    }
    const auto candidates = drop_pose_candidates(center);
    std::vector<float> positions(300), quaternions(400), current(600), solutions(600);
    std::array<float, 6> joints{};
    check_cuda(cudaMemcpyAsync(joints.data(), current_joint_position_.data(), sizeof(joints),
                               cudaMemcpyDeviceToHost, stream_), "read drop setup joints");
    check_cuda(cudaStreamSynchronize(stream_), "wait for drop setup joints");
    for (int i = 0; i < 100; ++i) {
      for (int j = 0; j < 3; ++j) positions[i * 3 + j] = candidates[i][j * 4 + 3];
      const auto quaternion = quaternion_wxyz(candidates[i]);
      std::copy(quaternion.begin(), quaternion.end(), quaternions.begin() + i * 4);
      std::copy(joints.begin(), joints.end(), current.begin() + i * 6);
    }
    auto upload = [&](DeviceAllocation& target, const std::vector<float>& values) {
      check_cuda(cudaMemcpyAsync(target.data(), values.data(), values.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_), "upload drop goalset");
    };
    upload(drop_positions_, positions);
    upload(drop_quaternions_, quaternions);
    upload(drop_current_, current);
    curobo::robot::IkSolveRequest request;
    request.goal_positions = drop_positions_.as<float>();
    request.goal_quaternions = drop_quaternions_.as<float>();
    request.current_positions = drop_current_.as<float>();
    request.solution = drop_solutions_.as<float>();
    request.success = drop_success_.as<std::uint8_t>();
    request.position_error = drop_metrics_.as<float>();
    request.orientation_error = drop_metrics_.as<float>(100);
    request.collision_cost = drop_metrics_.as<float>(200);
    request.batch_size = 100;
    request.stream = stream_;
    drop_setup_ik_->solve(request);
    std::array<std::uint8_t, 100> success{};
    check_cuda(cudaMemcpyAsync(success.data(), drop_success_.data(), sizeof(success),
                               cudaMemcpyDeviceToHost, stream_), "read drop IK validity");
    check_cuda(cudaMemcpyAsync(solutions.data(), drop_solutions_.data(), solutions.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_), "read drop IK solutions");
    check_cuda(cudaStreamSynchronize(stream_), "wait for drop setup IK");
    std::vector<std::pair<float, int>> ranked;
    for (int i = 0; i < 100; ++i) {
      if (!success[i]) continue;
      float distance = 0;
      for (int j = 0; j < 6; ++j) {
        const float delta = solutions[i * 6 + j] - joints[j];
        distance += delta * delta;
      }
      if (std::isfinite(distance)) ranked.emplace_back(distance, i);
    }
    std::sort(ranked.begin(), ranked.end());
    for (std::size_t i = 0; i < std::min<std::size_t>(50, ranked.size()); ++i)
      drop_goals_.push_back(candidates[ranked[i].second]);
    // Keep the live graph dimensions fixed; duplicate only successful goals.
    if (!drop_goals_.empty()) {
      positions.resize(50 * 3);
      quaternions.resize(50 * 4);
      for (int i = 0; i < 50; ++i) {
        const auto& pose = drop_goals_[i % drop_goals_.size()];
        for (int j = 0; j < 3; ++j) positions[i * 3 + j] = pose[j * 4 + 3];
        const auto quaternion = quaternion_wxyz(pose);
        std::copy(quaternion.begin(), quaternion.end(), quaternions.begin() + i * 4);
      }
      upload(drop_positions_, positions);
      upload(drop_quaternions_, quaternions);
    }
    check_cuda(cudaStreamSynchronize(stream_), "finish drop goalset upload");
    drop_center_ = center;
    drop_cache_valid_ = true;
    return drop_goals_;
  }

  PoseMotionResult plan_drop_pose(const std::array<float, 16>& center,
                                 const float* current_joint_position) {
    if (!drop_cache_valid_ || center != drop_center_)
      throw std::logic_error("Prepare the changed drop pose before planning");
    if (drop_goals_.empty()) throw std::runtime_error("No reachable drop pose candidates");
    set_planning_payload(.1F);
    if (current_joint_position == nullptr) current_joint_position = current_joint_position_.as<float>();
    const auto started = std::chrono::steady_clock::now();
    curobo::robot::IkSolveRequest request;
    request.goal_positions = drop_positions_.as<float>();
    request.goal_quaternions = drop_quaternions_.as<float>();
    request.current_positions = current_joint_position;
    request.solution = drop_solutions_.as<float>();
    request.success = drop_success_.as<std::uint8_t>();
    request.goalset_index = drop_index_.as<std::int32_t>();
    request.position_error = drop_metrics_.as<float>();
    request.orientation_error = drop_metrics_.as<float>(100);
    request.collision_cost = drop_metrics_.as<float>(200);
    request.num_goalset = 50;
    request.stream = stream_;
    drop_live_ik_->solve(request);
    std::uint8_t success = 0;
    std::int32_t index = -1;
    check_cuda(cudaMemcpyAsync(&success, request.success, sizeof(success), cudaMemcpyDeviceToHost, stream_),
               "read drop goalset success");
    check_cuda(cudaMemcpyAsync(&index, request.goalset_index, sizeof(index), cudaMemcpyDeviceToHost, stream_),
               "read selected drop goal");
    check_cuda(cudaStreamSynchronize(stream_), "wait for drop goalset selection");
    PoseMotionResult result;
    if (success && index >= 0 && index < 50) {
      index %= static_cast<int>(drop_goals_.size());
      result = plan_pose(drop_goals_[index], current_joint_position);
      result.drop_goal_index = index;
      result.failure_stage = result.success ? "" : "motion_plan";
    } else {
      result.cost = result.collision_cost = result.trajectory_dt =
          result.position_error = result.orientation_error = std::numeric_limits<float>::infinity();
      result.trajectory_positions = full_positions_.as<float>();
      result.trajectory_velocities = full_velocities_.as<float>();
      result.trajectory_accelerations = full_accelerations_.as<float>();
      result.default_joint_position = default_joint_position_.as<float>();
      result.failure_stage = "goalset_ik";
    }
    result.drop_goal_count = static_cast<int>(drop_goals_.size());
    result.elapsed_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return result;
  }

  ConfigurationMotionResult plan_configuration(
      const float* goal_joint_position,
      const float* current_joint_position, bool with_payload = true) {
    set_planning_payload(with_payload ? 0.1F : 0.0F);
    if (goal_joint_position == nullptr) {
      throw std::invalid_argument("goal joint position is null");
    }
    if (current_joint_position == nullptr) {
      current_joint_position = current_joint_position_.as<float>();
    }
    const auto output = phase(0);
    check_cuda(cudaMemsetAsync(output.success, 0, sizeof(std::uint8_t), stream_),
               "clear configuration plan status");
    curobo::robot::MotionPlanningRequest request;
    request.start_position = current_joint_position;
    request.goal_position = goal_joint_position;
    request.optimized_knots = output.optimized_knots;
    request.trajectory_position = output.trajectory_position;
    request.trajectory_velocity = output.trajectory_velocity;
    request.trajectory_acceleration = output.trajectory_acceleration;
    request.trajectory_jerk = output.trajectory_jerk;
    request.success = output.success;
    request.cost = output.cost;
    request.collision_cost = output.collision_cost;
    request.trajectory_dt = output.trajectory_dt;
    request.used_rrt = output.used_rrt;
    request.rrt_iterations = output.rrt_iterations;
    request.selected_seed = output.selected_seed;
    request.stream = stream_;

    const auto started = std::chrono::steady_clock::now();
    planner_->plan(request);
    copy_retimed_phase(0);
    const auto finished = std::chrono::steady_clock::now();
    ConfigurationMotionResult result;
    std::uint8_t success = 0;
    std::uint8_t used_rrt = 0;
    result.elapsed_ms =
        std::chrono::duration<float, std::milli>(finished - started).count();
    check_cuda(cudaMemcpyAsync(&success, output.success, sizeof(success),
                               cudaMemcpyDeviceToHost, stream_),
               "download configuration plan status");
    check_cuda(cudaMemcpyAsync(&result.cost, output.cost, sizeof(float),
                               cudaMemcpyDeviceToHost, stream_),
               "download configuration plan cost");
    check_cuda(cudaMemcpyAsync(&result.collision_cost, output.collision_cost,
                               sizeof(float), cudaMemcpyDeviceToHost, stream_),
               "download configuration collision cost");
    check_cuda(cudaMemcpyAsync(&result.trajectory_dt, output.trajectory_dt,
                               sizeof(float), cudaMemcpyDeviceToHost, stream_),
               "download configuration trajectory dt");
    check_cuda(cudaMemcpyAsync(&used_rrt, output.used_rrt, sizeof(used_rrt),
                               cudaMemcpyDeviceToHost, stream_),
               "download configuration RRT status");
    check_cuda(cudaMemcpyAsync(&result.rrt_iterations, output.rrt_iterations,
                               sizeof(result.rrt_iterations),
                               cudaMemcpyDeviceToHost, stream_),
               "download configuration RRT iterations");
    check_cuda(cudaStreamSynchronize(stream_),
               "wait for configuration motion outputs");
    result.success = success != 0;
    result.used_rrt = used_rrt != 0;
    if (result.success) {
      launch_preserve_configuration_hold(
          current_joint_position, goal_joint_position, output.optimized_knots,
          static_cast<int>(knot_elements_ / 6), output.trajectory_position,
          output.trajectory_velocity, output.trajectory_acceleration,
          output.trajectory_jerk, info_.trajectory_steps, stream_);
      check_cuda(cudaGetLastError(), "preserve stationary configuration hold");
    }
    expand_trajectory(1, current_joint_position);
    result.trajectory_positions = full_positions_.as<float>();
    result.trajectory_velocities = full_velocities_.as<float>();
    result.trajectory_accelerations = full_accelerations_.as<float>();
    result.default_joint_position = default_joint_position_.as<float>();
    return result;
  }

  ConfigurationMotionResult plan_home(const float* current_joint_position) {
    return plan_configuration(default_joint_position_.as<float>(),
                              current_joint_position, false);
  }

  void set_planning_payload(float mass) {
    if (planning_payload_mass_ == mass) return;
    curobo::robot::LinkInertialUpdate update;
    update.link_name = "attached_object";
    update.mass = mass;
    update.center_of_mass = payload_com_;
    update.inertia = std::array<float, 6>{};
    planner_->update_link_inertial(update);
    planning_payload_mass_ = mass;
  }

  void copy_retimed_phase(int index) {
    const auto executable = planner_->timeopt_trajectory();
    if (!executable.spatial_controls || !executable.timing_controls ||
        executable.num_spatial_controls != spatial_control_count_ || executable.num_timing_controls != 32) {
      throw std::runtime_error("Post-TrajOpt optimizer did not expose executable controls");
    }
    const auto output = phase(index);
    check_cuda(cudaMemcpyAsync(output.spatial_controls, executable.spatial_controls,
        spatial_control_count_ * 6 * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "copy retimed spatial controls");
    check_cuda(cudaMemcpyAsync(output.timing_controls, executable.timing_controls,
        32 * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "copy retimed timing controls");
    check_cuda(cudaMemcpyAsync(output.timeopt_duration, executable.duration,
        sizeof(float), cudaMemcpyDeviceToDevice, stream_), "copy retimed duration");
    phase_execution_speeds_[index] = execution_speed_scale_;
  }

  void set_current_joint_position(const float* joint_position) {
    if (joint_position == nullptr) {
      throw std::invalid_argument("current joint position is null");
    }
    if (joint_position != current_joint_position_.as<float>()) {
      check_cuda(cudaMemcpyAsync(current_joint_position_.data(), joint_position,
                                 current_joint_position_.bytes(),
                                 cudaMemcpyDeviceToDevice, stream_),
                 "update current joint position");
    }
    kinematics_->forward(current_joint_position_.as<float>(),
                         tool_position_.as<float>(), tool_quaternion_.as<float>(),
                         tool_jacobian_.as<float>(), 1, 1, stream_);
  }

  int attachment_sphere_capacity() const {
    return planner_->attachment_sphere_capacity("attached_object");
  }

  void attach_payload(const std::vector<std::array<float, 4>>& spheres) {
    curobo::robot::SphereAttachment attachment;
    attachment.link_name = "attached_object";
    attachment.object_in_link.position = {0.0F, 0.0F, 0.0F};
    attachment.object_in_link.quaternion = {1.0F, 0.0F, 0.0F, 0.0F};
    attachment.spheres.reserve(spheres.size());
    for (const auto& value : spheres) {
      attachment.spheres.push_back(
          curobo::robot::CollisionSphere{{value[0], value[1], value[2]},
                                         value[3]});
    }
    planner_->attach_object(attachment);
  }

  void detach_payload() { planner_->detach_object("attached_object"); }

  void expand_trajectory(int phases, const float* start) {
    const int rows = phases * info_.trajectory_steps;
    launch_expand_arm_trajectory(phase_positions_.as<float>(), start + 6,
                                full_positions_.as<float>(), rows, stream_);
    launch_expand_arm_trajectory(phase_velocities_.as<float>(), nullptr,
                                full_velocities_.as<float>(), rows, stream_);
    launch_expand_arm_trajectory(phase_accelerations_.as<float>(), nullptr,
                                full_accelerations_.as<float>(), rows, stream_);
    check_cuda(cudaGetLastError(), "expand arm trajectory");
  }

  PoseIkPreview preview_pose_ik(const std::array<float, 16>& goal) {
    if (!preview_ik_) {
      auto config = planner_->config().inverse_kinematics;
      config.max_batch_size = 1; config.max_goalset = 1;
      preview_ik_ = planner_->create_inverse_kinematics(config);
      preview_input_.allocate(13 * sizeof(float));
      preview_output_.allocate(9 * sizeof(float));
      preview_success_.allocate(sizeof(std::uint8_t));
    }
    PoseIkPreview result;
    check_cuda(cudaMemcpyAsync(result.joints.data(), current_joint_position_.data(),
        7 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "read IK preview joints");
    check_cuda(cudaStreamSynchronize(stream_), "wait for preview seed");
    std::array<float, 13> input{};
    for (int i = 0; i < 3; ++i) input[i] = goal[i * 4 + 3];
    const auto quaternion = quaternion_wxyz(goal);
    std::copy(quaternion.begin(), quaternion.end(), input.begin() + 3);
    std::copy_n(preview_seed_valid_ ? preview_seed_.data() : result.joints.data(), 6, input.begin() + 7);
    check_cuda(cudaMemcpyAsync(preview_input_.data(), input.data(), sizeof(input),
        cudaMemcpyHostToDevice, stream_), "upload IK preview");
    curobo::robot::IkSolveRequest request;
    request.goal_positions = preview_input_.as<float>();
    request.goal_quaternions = preview_input_.as<float>(3);
    request.current_positions = preview_input_.as<float>(7);
    request.solution = preview_output_.as<float>();
    request.success = preview_success_.as<std::uint8_t>();
    request.position_error = preview_output_.as<float>(6);
    request.orientation_error = preview_output_.as<float>(7);
    request.collision_cost = preview_output_.as<float>(8);
    request.batch_size = 1; request.stream = stream_;
    preview_ik_->solve(request);
    std::array<float, 9> output{}; std::uint8_t success{};
    check_cuda(cudaMemcpyAsync(output.data(), preview_output_.data(), sizeof(output),
        cudaMemcpyDeviceToHost, stream_), "download IK preview");
    check_cuda(cudaMemcpyAsync(&success, preview_success_.data(), 1,
        cudaMemcpyDeviceToHost, stream_), "download IK preview validity");
    check_cuda(cudaStreamSynchronize(stream_), "finish IK preview");
    result.success = success && std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); });
    if (result.success) {
      std::copy_n(output.begin(), 6, result.joints.begin());
      std::copy_n(output.begin(), 6, preview_seed_.begin());
      preview_seed_valid_ = true;
    }
    return result;
  }

  std::unique_ptr<curobo::robot::InverseKinematics> preview_ik_;
  DeviceAllocation preview_input_, preview_output_, preview_success_;
  std::array<float, 6> preview_seed_{};
  bool preview_seed_valid_{false};
  int maximum_grasps_{0};
  cudaStream_t stream_{nullptr};
  MotionInfo info_{};
  int spatial_control_count_{0};
  float execution_speed_scale_{0.5F};
  float grasp_insertion_scale_{0.8F};
  std::array<float, 3> phase_execution_speeds_{};
  DeviceAllocation phase_spatial_controls_, phase_timing_controls_, phase_retimed_duration_;
  std::size_t knot_elements_{0};
  std::size_t trajectory_elements_{0};
  std::unique_ptr<curobo::robot::MotionPlanner> planner_;
  std::unique_ptr<curobo::robot::Kinematics> kinematics_;
  std::unique_ptr<curobo::robot::InverseKinematics> drop_setup_ik_;
  std::unique_ptr<curobo::robot::InverseKinematics> drop_live_ik_;
  bool drop_cache_valid_{false};
  std::array<float, 16> drop_center_{};
  std::vector<std::array<float, 16>> drop_goals_;
  DeviceAllocation drop_positions_, drop_quaternions_, drop_current_, drop_solutions_;
  DeviceAllocation drop_success_, drop_metrics_, drop_index_;
  std::array<float, 3> payload_com_{};
  float planning_payload_mass_{-1.0F};
  DeviceAllocation goal_positions_;
  DeviceAllocation goal_quaternions_;
  DeviceAllocation robot_from_source_;
  DeviceAllocation default_joint_position_;
  DeviceAllocation current_joint_position_;
  DeviceAllocation tool_position_;
  DeviceAllocation tool_quaternion_;
  DeviceAllocation tool_jacobian_;
  DeviceAllocation phase_knots_;
  DeviceAllocation phase_positions_;
  DeviceAllocation phase_velocities_;
  DeviceAllocation phase_accelerations_;
  DeviceAllocation phase_jerks_;
  DeviceAllocation full_positions_;
  DeviceAllocation full_velocities_;
  DeviceAllocation full_accelerations_;
  DeviceAllocation phase_success_;
  DeviceAllocation phase_cost_;
  DeviceAllocation phase_collision_cost_;
  DeviceAllocation phase_dt_;
  DeviceAllocation phase_used_rrt_;
  DeviceAllocation phase_rrt_iterations_;
  DeviceAllocation phase_selected_seed_;
  DeviceAllocation phase_planning_attempts_;
  DeviceAllocation success_;
  DeviceAllocation goalset_success_;
  DeviceAllocation goalset_index_;
  DeviceAllocation selected_grasp_configuration_;
  DeviceAllocation goalset_position_error_;
  DeviceAllocation goalset_orientation_error_;
  DeviceAllocation goalset_collision_cost_;
};

MotionRuntime::MotionRuntime(
    const std::string& artifact_directory,
    const curobo::robot::Scene* scene, int maximum_grasps,
    cudaStream_t stream)
    : impl_(std::make_unique<Impl>(artifact_directory, scene, maximum_grasps,
                                   stream)) {}

MotionRuntime::~MotionRuntime() = default;

const MotionInfo& MotionRuntime::info() const noexcept {
  return impl_->info_;
}

PoseIkPreview MotionRuntime::preview_pose_ik(const std::array<float, 16>& goal) {
  return impl_->preview_pose_ik(goal);
}

void MotionRuntime::set_execution_speed_scale(float scale, float grasp_insertion_scale) {
  if (!std::isfinite(grasp_insertion_scale) || grasp_insertion_scale <= 0.0F || grasp_insertion_scale > 1.0F)
    throw std::invalid_argument("Grasp insertion speed scale must be in (0, 1]");
  impl_->planner_->set_execution_speed_scale(scale);
  impl_->execution_speed_scale_ = scale;
  impl_->grasp_insertion_scale_ = grasp_insertion_scale;
}

std::vector<RetimedMotionPhase> MotionRuntime::download_retimed_phases(int phases) const {
  if (phases < 1 || phases > 3) throw std::invalid_argument("Invalid retimed phase count");
  std::vector<RetimedMotionPhase> result(phases);
  for (int i = 0; i < phases; ++i) {
    auto& phase = result[i];
    phase.spatial_controls.resize(impl_->spatial_control_count_);
    const auto output = impl_->phase(i);
    check_cuda(cudaMemcpyAsync(phase.spatial_controls.data(), output.spatial_controls,
        phase.spatial_controls.size() * sizeof(phase.spatial_controls[0]), cudaMemcpyDeviceToHost, impl_->stream_), "download retimed spatial controls");
    check_cuda(cudaMemcpyAsync(phase.timing_controls.data(), output.timing_controls,
        32 * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream_), "download retimed timing controls");
    check_cuda(cudaMemcpyAsync(&phase.duration, output.timeopt_duration,
        sizeof(float), cudaMemcpyDeviceToHost, impl_->stream_), "download retimed duration");
    phase.execution_speed_scale = impl_->phase_execution_speeds_[i];
    phase.payload_mass_kg = phases == 3 ? (i == 2 ? .1F : 0.F) : impl_->planning_payload_mass_;
  }
  check_cuda(cudaStreamSynchronize(impl_->stream_), "retimed controls ready");
  return result;
}

const float* MotionRuntime::default_joint_position() const noexcept {
  return impl_->default_joint_position_.as<float>();
}

GraspMotionResult MotionRuntime::plan_grasp(
    const float* source_from_grasp, int grasp_count,
    const float* current_joint_position,
    const std::array<float, 16>& robot_from_source,
    const GraspMotionOptions& options) {
  return impl_->plan(source_from_grasp, grasp_count, current_joint_position,
                     robot_from_source, options);
}

PoseMotionResult MotionRuntime::plan_pose(
    const std::array<float, 16>& robot_from_goal,
    const float* current_joint_position) {
  return impl_->plan_pose(robot_from_goal, current_joint_position);
}

std::vector<std::array<float, 16>> MotionRuntime::prepare_drop_goalset(
    const std::array<float, 16>& robot_from_goal, bool force) {
  return impl_->prepare_drop_goalset(robot_from_goal, force);
}

PoseMotionResult MotionRuntime::plan_drop_pose(
    const std::array<float, 16>& robot_from_goal, const float* current_joint_position) {
  return impl_->plan_drop_pose(robot_from_goal, current_joint_position);
}

ConfigurationMotionResult MotionRuntime::plan_home(
    const float* current_joint_position) {
  return impl_->plan_home(current_joint_position);
}

ConfigurationMotionResult MotionRuntime::plan_configuration(
    const float* goal_joint_position,
    const float* current_joint_position) {
  return impl_->plan_configuration(goal_joint_position,
                                   current_joint_position);
}

void MotionRuntime::set_current_joint_position(const float* joint_position) {
  impl_->set_current_joint_position(joint_position);
}

const float* MotionRuntime::current_joint_position() const noexcept {
  return impl_->current_joint_position_.as<float>();
}

const float* MotionRuntime::robot_from_tool_position() const noexcept {
  return impl_->tool_position_.as<float>();
}

const float* MotionRuntime::robot_from_tool_quaternion() const noexcept {
  return impl_->tool_quaternion_.as<float>();
}

int MotionRuntime::attachment_sphere_capacity() const {
  return impl_->attachment_sphere_capacity();
}

void MotionRuntime::attach_payload(
    const std::vector<std::array<float, 4>>& spheres) {
  impl_->attach_payload(spheres);
}

void MotionRuntime::detach_payload() { impl_->detach_payload(); }

}  // namespace robot_deploy
