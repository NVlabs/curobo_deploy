// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "planning_runtime.h"

#include "motion_runtime.h"

#include <cuda_runtime_api.h>
#include <curobo_robot_runtime/scene.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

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
  ~DeviceAllocation() {
    if (pointer_ != nullptr) cudaFree(pointer_);
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  void allocate(std::size_t bytes) {
    if (pointer_ != nullptr) check_cuda(cudaFree(pointer_), "cudaFree(planning)");
    pointer_ = nullptr;
    bytes_ = bytes;
    check_cuda(cudaMalloc(&pointer_, std::max<std::size_t>(bytes, 1)),
               "cudaMalloc(planning)");
  }

  template <typename T>
  T* as() const {
    return static_cast<T*>(pointer_);
  }

  std::uint64_t address() const {
    return reinterpret_cast<std::uint64_t>(pointer_);
  }

  std::size_t bytes() const { return bytes_; }

 private:
  void* pointer_{nullptr};
  std::size_t bytes_{0};
};

py::dict buffer_descriptor(std::uint64_t pointer,
                           std::vector<py::ssize_t> shape,
                           const char* dtype,
                           std::size_t bytes) {
  py::dict result;
  result["ptr"] = pointer;
  result["shape"] = std::move(shape);
  result["dtype"] = dtype;
  result["nbytes"] = bytes;
  result["readonly"] = true;
  return result;
}

void validate_joint_array(const py::array_t<float>& joints,
                          int joint_count,
                          const char* label) {
  if (joints.ndim() != 1 || joints.shape(0) != joint_count) {
    throw std::invalid_argument(std::string(label) + " must have shape [" +
                                std::to_string(joint_count) + "]");
  }
  for (int joint = 0; joint < joint_count; ++joint) {
    if (!std::isfinite(joints.data()[joint])) {
      throw std::invalid_argument(std::string(label) + " must be finite");
    }
  }
}

void validate_transform(const py::array_t<float>& transform,
                        const char* label) {
  if (transform.ndim() != 2 || transform.shape(0) != 4 ||
      transform.shape(1) != 4) {
    throw std::invalid_argument(std::string(label) + " must have shape [4,4]");
  }
  const float* matrix = transform.data();
  for (int index = 0; index < 16; ++index) {
    if (!std::isfinite(matrix[index])) {
      throw std::invalid_argument(std::string(label) + " must be finite");
    }
  }
  if (std::abs(matrix[12]) > 1.0e-5F ||
      std::abs(matrix[13]) > 1.0e-5F ||
      std::abs(matrix[14]) > 1.0e-5F ||
      std::abs(matrix[15] - 1.0F) > 1.0e-5F) {
    throw std::invalid_argument(std::string(label) +
                                " must be a homogeneous transform");
  }
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      float dot = 0.0F;
      for (int inner = 0; inner < 3; ++inner) {
        dot += matrix[inner * 4 + row] * matrix[inner * 4 + column];
      }
      const float expected = row == column ? 1.0F : 0.0F;
      if (std::abs(dot - expected) > 5.0e-3F) {
        throw std::invalid_argument(std::string(label) +
                                    " rotation must be orthonormal");
      }
    }
  }
  const float determinant =
      matrix[0] * (matrix[5] * matrix[10] - matrix[6] * matrix[9]) -
      matrix[1] * (matrix[4] * matrix[10] - matrix[6] * matrix[8]) +
      matrix[2] * (matrix[4] * matrix[9] - matrix[5] * matrix[8]);
  if (std::abs(determinant - 1.0F) > 5.0e-3F) {
    throw std::invalid_argument(std::string(label) +
                                " rotation must be right-handed");
  }
}

std::array<float, 16> identity_transform() {
  return {1.0F, 0.0F, 0.0F, 0.0F,
          0.0F, 1.0F, 0.0F, 0.0F,
          0.0F, 0.0F, 1.0F, 0.0F,
          0.0F, 0.0F, 0.0F, 1.0F};
}

class NativePlanningRuntime final {
 public:
  NativePlanningRuntime(const std::string& artifact_directory,
                        float table_width,
                        float table_depth,
                        float table_thickness,
                        float table_top_z,
                        const std::vector<std::array<float, 6>>& static_cuboids)
      : table_width_(table_width),
        table_depth_(table_depth),
        table_thickness_(table_thickness),
        table_top_z_(table_top_z) {
    if (!(std::isfinite(table_width_) && table_width_ > 0.0F) ||
        !(std::isfinite(table_depth_) && table_depth_ > 0.0F) ||
        !(std::isfinite(table_thickness_) && table_thickness_ > 0.0F) ||
        !std::isfinite(table_top_z_)) {
      throw std::invalid_argument(
          "table dimensions must be positive and all values finite");
    }
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "create planning stream");
    try {
      curobo::robot::SceneConfig config;
      config.device_ordinal = 0;
      config.max_cuboids = static_cuboids.empty() ? 1 : static_cast<int>(static_cuboids.size());
      config.max_capsules = 0;
      config.max_cylinders = 0;
      config.max_meshes = 0;
      config.max_voxel_grids = 0;
      scene_ = std::make_unique<curobo::robot::Scene>(config);
      auto obstacles = static_cuboids;
      if (obstacles.empty()) obstacles.push_back({0.0F, 0.0F,
          table_top_z_ - 0.5F * table_thickness_, table_width_, table_depth_, table_thickness_});
      obstacle_count_ = static_cast<int>(obstacles.size());
      std::vector<float> boxes;
      std::vector<std::uint8_t> colors;
      for (std::size_t index=0; index<obstacles.size(); ++index) {
        const auto& box=obstacles[index];
        for (int axis=0; axis<6; ++axis) {
          if (!std::isfinite(box[axis]) || (axis>=3 && box[axis]<=0))
            throw std::invalid_argument("Invalid static calibration obstacle");
        }
        curobo::robot::Cuboid obstacle;
        obstacle.name="static_"+std::to_string(index);
        obstacle.pose.position={box[0],box[1],box[2]};
        obstacle.dimensions={box[3],box[4],box[5]};
        scene_->add_cuboid(obstacle);
        boxes.insert(boxes.end(), {box[0],box[1],box[2],box[3]*.5F,box[4]*.5F,box[5]*.5F,0,0,0,1});
        colors.insert(colors.end(), {100,105,112,255});
      }
      motion_ = std::make_unique<MotionRuntime>(artifact_directory, scene_.get(),
                                                1, stream_);
      const auto& info = motion_->info();
      const std::size_t joint_bytes =
          static_cast<std::size_t>(info.joint_count) * sizeof(float);
      goal_joint_position_.allocate(joint_bytes);
      preview_joint_position_.allocate(joint_bytes);
      grasp_transform_.allocate(16 * sizeof(float));
      table_box_.allocate(boxes.size() * sizeof(float));
      table_rgba_.allocate(colors.size() * sizeof(std::uint8_t));
      default_joint_position_host_.resize(info.joint_count);
      check_cuda(cudaMemcpyAsync(default_joint_position_host_.data(),
                                 motion_->default_joint_position(), joint_bytes,
                                 cudaMemcpyDeviceToHost, stream_),
                 "download default joint position");
      check_cuda(cudaMemcpyAsync(table_box_.as<float>(), boxes.data(),
                                 table_box_.bytes(), cudaMemcpyHostToDevice, stream_), "upload static boxes");
      check_cuda(cudaMemcpyAsync(table_rgba_.as<std::uint8_t>(), colors.data(),
                                 table_rgba_.bytes(), cudaMemcpyHostToDevice, stream_), "upload static colors");
      check_cuda(cudaStreamSynchronize(stream_),
                 "finish planning runtime initialization");
      motion_->set_current_joint_position(motion_->default_joint_position());
      check_cuda(cudaStreamSynchronize(stream_),
                 "initialize current robot pose");
    } catch (...) {
      motion_.reset();
      scene_.reset();
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
      throw;
    }
  }

  ~NativePlanningRuntime() {
    motion_.reset();
    scene_.reset();
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  NativePlanningRuntime(const NativePlanningRuntime&) = delete;
  NativePlanningRuntime& operator=(const NativePlanningRuntime&) = delete;

  py::dict config() const {
    const auto& info = motion_->info();
    py::dict result;
    result["joint_count"] = info.joint_count;
    result["trajectory_steps"] = info.trajectory_steps;
    result["phase_count"] = info.phase_count;
    result["default_joint_position"] = default_joint_position_host_;
    result["table_width"] = table_width_;
    result["table_depth"] = table_depth_;
    result["table_thickness"] = table_thickness_;
    result["table_top_z"] = table_top_z_;
    return result;
  }

  void set_execution_speed_scale(float scale, float grasp_insertion_scale) {
    std::lock_guard<std::mutex> lock(mutex_);
    motion_->set_execution_speed_scale(scale, grasp_insertion_scale);
  }

  py::dict cuda_buffers() const {
    const auto& info = motion_->info();
    py::dict result;
    result["default_joint_position"] = buffer_descriptor(
        reinterpret_cast<std::uint64_t>(motion_->default_joint_position()),
        {info.joint_count}, "float32",
        static_cast<std::size_t>(info.joint_count) * sizeof(float));
    result["current_joint_position"] = buffer_descriptor(
        reinterpret_cast<std::uint64_t>(motion_->current_joint_position()),
        {info.joint_count}, "float32",
        static_cast<std::size_t>(info.joint_count) * sizeof(float));
    result["table_box"] = buffer_descriptor(table_box_.address(), {obstacle_count_, 10},
                                             "float32", table_box_.bytes());
    result["table_rgba"] = buffer_descriptor(table_rgba_.address(), {obstacle_count_, 4},
                                              "uint8", table_rgba_.bytes());
    return result;
  }

  std::uint64_t cuda_stream() const {
    return reinterpret_cast<std::uint64_t>(stream_);
  }

  py::dict set_current_joint_position(
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          joints) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& info = motion_->info();
    validate_joint_array(joints, info.joint_count, "current_joint_position");
    check_cuda(cudaMemcpyAsync(goal_joint_position_.as<float>(), joints.data(),
                               goal_joint_position_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload current joint position");
    motion_->set_current_joint_position(goal_joint_position_.as<float>());
    check_cuda(cudaStreamSynchronize(stream_), "update current robot pose");
    return cuda_buffers();
  }

  py::dict plan_configuration(
      const py::array_t<float, py::array::c_style | py::array::forcecast>& goal) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& info = motion_->info();
    validate_joint_array(goal, info.joint_count, "goal_joint_position");
    check_cuda(cudaMemcpyAsync(goal_joint_position_.as<float>(), goal.data(),
                               goal_joint_position_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload goal joint position");
    const auto result = motion_->plan_configuration(
        goal_joint_position_.as<float>(), nullptr);
    latest_ = LatestPlan{++generation_, "configuration", 1, result.success,
                         {result.trajectory_dt, 0.0F, 0.0F},
                         result.trajectory_positions,
                         result.trajectory_velocities,
                         result.trajectory_accelerations};
    py::dict output = plan_output(latest_);
    output["cost"] = result.cost;
    output["collision_cost"] = result.collision_cost;
    output["used_rrt"] = result.used_rrt;
    output["rrt_iterations"] = result.rrt_iterations;
    output["elapsed_ms"] = result.elapsed_ms;
    return output;
  }

  py::dict plan_pose(
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          robot_from_goal) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate_transform(robot_from_goal, "robot_from_goal");
    std::array<float, 16> transform;
    std::copy_n(robot_from_goal.data(), transform.size(), transform.begin());
    const auto result = motion_->plan_pose(transform, nullptr);
    latest_ = LatestPlan{++generation_, "pose", 1, result.success,
                         {result.trajectory_dt, 0.0F, 0.0F},
                         result.trajectory_positions,
                         result.trajectory_velocities,
                         result.trajectory_accelerations};
    py::dict output = plan_output(latest_);
    output["cost"] = result.cost;
    output["collision_cost"] = result.collision_cost;
    output["position_error"] = result.position_error;
    output["orientation_error"] = result.orientation_error;
    output["used_rrt"] = result.used_rrt;
    output["rrt_iterations"] = result.rrt_iterations;
    output["planning_attempts"] = result.planning_attempts;
    output["elapsed_ms"] = result.elapsed_ms;
    return output;
  }

  py::dict plan_grasp(
      const py::array_t<float, py::array::c_style | py::array::forcecast>&
          robot_from_grasp,
      float approach_offset,
      float lift_offset,
      bool double_pass_constrained_phases) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate_transform(robot_from_grasp, "robot_from_grasp");
    if (!std::isfinite(approach_offset) || !std::isfinite(lift_offset)) {
      throw std::invalid_argument("grasp offsets must be finite");
    }
    check_cuda(cudaMemcpyAsync(grasp_transform_.as<float>(),
                               robot_from_grasp.data(),
                               grasp_transform_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload grasp transform");
    GraspMotionOptions options;
    options.approach_offset = approach_offset;
    options.lift_offset = lift_offset;
    options.double_pass_constrained_phases =
        double_pass_constrained_phases;
    const auto result = motion_->plan_grasp(
        grasp_transform_.as<float>(), 1, nullptr, identity_transform(), options);
    const bool success = result.status == 0;
    latest_ = LatestPlan{++generation_, "grasp", 3, success,
                         result.trajectory_dt,
                         result.trajectory_positions,
                         result.trajectory_velocities,
                         result.trajectory_accelerations};
    py::dict output = plan_output(latest_);
    output["status"] = result.status;
    output["goalset_index"] = result.goalset_index;
    output["phase_success"] = result.phase_success;
    output["used_rrt"] = result.used_rrt;
    output["rrt_iterations"] = result.rrt_iterations;
    output["elapsed_ms"] = result.elapsed_ms;
    return output;
  }

  py::dict preview_joint_position(std::uint64_t generation, int sample,
                                  float gripper_position) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& info = motion_->info();
    if (generation != latest_.generation || !latest_.success ||
        latest_.generation == 0 || sample < 0 ||
        sample >= latest_.phase_count * info.trajectory_steps ||
        info.joint_count != 7 || !std::isfinite(gripper_position)) {
      throw std::invalid_argument("invalid YAM trajectory preview request");
    }
    check_cuda(cudaMemcpyAsync(preview_joint_position_.as<float>(),
                               latest_.positions + sample * info.joint_count,
                               preview_joint_position_.bytes(),
                               cudaMemcpyDeviceToDevice, stream_),
               "copy preview trajectory sample");
    check_cuda(cudaMemcpyAsync(preview_joint_position_.as<float>() + 6,
                               &gripper_position, sizeof(float),
                               cudaMemcpyHostToDevice, stream_),
               "set preview gripper hold");
    check_cuda(cudaStreamSynchronize(stream_), "finish preview joint state");
    return buffer_descriptor(preview_joint_position_.address(), {1, 7},
                             "float32", preview_joint_position_.bytes());
  }

  py::dict download_plan(std::uint64_t generation) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latest_.generation == 0 || generation != latest_.generation) {
      throw std::invalid_argument("plan generation is stale or unknown");
    }
    if (!latest_.success) {
      throw std::logic_error("failed plans cannot be sent");
    }
    const auto& info = motion_->info();
    const std::size_t elements = static_cast<std::size_t>(latest_.phase_count) *
                                 info.trajectory_steps * info.joint_count;
    const std::vector<py::ssize_t> shape{latest_.phase_count,
                                         info.trajectory_steps,
                                         info.joint_count};
    py::array_t<float> positions(shape);
    py::array_t<float> velocities(shape);
    py::array_t<float> accelerations(shape);
    const std::size_t bytes = elements * sizeof(float);
    check_cuda(cudaMemcpyAsync(positions.mutable_data(), latest_.positions,
                               bytes, cudaMemcpyDeviceToHost, stream_),
               "download planned positions");
    check_cuda(cudaMemcpyAsync(velocities.mutable_data(), latest_.velocities,
                               bytes, cudaMemcpyDeviceToHost, stream_),
               "download planned velocities");
    check_cuda(cudaMemcpyAsync(accelerations.mutable_data(),
                               latest_.accelerations, bytes,
                               cudaMemcpyDeviceToHost, stream_),
               "download planned accelerations");
    check_cuda(cudaStreamSynchronize(stream_), "download planned trajectory");
    py::dict output;
    output["generation"] = latest_.generation;
    output["kind"] = latest_.kind;
    py::list retimed;
    for (const auto& phase : motion_->download_retimed_phases(latest_.phase_count)) {
      py::dict data;
      data["spatial_controls"] = phase.spatial_controls;
      data["timing_controls"] = phase.timing_controls;
      data["duration"] = phase.duration;
      data["execution_speed_scale"] = phase.execution_speed_scale;
      retimed.append(data);
    }
    output["retimed_phases"] = retimed;
    output["trajectory_dt"] = std::vector<float>(
        latest_.trajectory_dt.begin(),
        latest_.trajectory_dt.begin() + latest_.phase_count);
    output["positions"] = std::move(positions);
    output["velocities"] = std::move(velocities);
    output["accelerations"] = std::move(accelerations);
    return output;
  }

  py::array_t<float> robot_from_tool() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::array<float, 3> position{};
    std::array<float, 4> quaternion{};
    check_cuda(cudaMemcpyAsync(position.data(),
                               motion_->robot_from_tool_position(),
                               sizeof(position), cudaMemcpyDeviceToHost,
                               stream_),
               "download tool position");
    check_cuda(cudaMemcpyAsync(quaternion.data(),
                               motion_->robot_from_tool_quaternion(),
                               sizeof(quaternion), cudaMemcpyDeviceToHost,
                               stream_),
               "download tool quaternion");
    check_cuda(cudaStreamSynchronize(stream_), "download tool pose");
    const float w = quaternion[0];
    const float x = quaternion[1];
    const float y = quaternion[2];
    const float z = quaternion[3];
    py::array_t<float> transform({4, 4});
    float* matrix = transform.mutable_data();
    const std::array<float, 16> values{
        1.0F - 2.0F * (y * y + z * z), 2.0F * (x * y - z * w),
        2.0F * (x * z + y * w), position[0],
        2.0F * (x * y + z * w), 1.0F - 2.0F * (x * x + z * z),
        2.0F * (y * z - x * w), position[1],
        2.0F * (x * z - y * w), 2.0F * (y * z + x * w),
        1.0F - 2.0F * (x * x + y * y), position[2],
        0.0F, 0.0F, 0.0F, 1.0F};
    std::copy(values.begin(), values.end(), matrix);
    return transform;
  }

 private:
  struct LatestPlan {
    std::uint64_t generation{0};
    std::string kind;
    int phase_count{0};
    bool success{false};
    std::array<float, 3> trajectory_dt{};
    const float* positions{nullptr};
    const float* velocities{nullptr};
    const float* accelerations{nullptr};
  };

  py::dict plan_output(const LatestPlan& plan) const {
    const auto& info = motion_->info();
    const std::size_t elements = static_cast<std::size_t>(plan.phase_count) *
                                 info.trajectory_steps * info.joint_count;
    py::dict buffers;
    buffers["trajectory_positions"] = buffer_descriptor(
        reinterpret_cast<std::uint64_t>(plan.positions),
        {plan.phase_count, info.trajectory_steps, info.joint_count}, "float32",
        elements * sizeof(float));
    buffers["trajectory_velocities"] = buffer_descriptor(
        reinterpret_cast<std::uint64_t>(plan.velocities),
        {plan.phase_count, info.trajectory_steps, info.joint_count}, "float32",
        elements * sizeof(float));
    buffers["trajectory_accelerations"] = buffer_descriptor(
        reinterpret_cast<std::uint64_t>(plan.accelerations),
        {plan.phase_count, info.trajectory_steps, info.joint_count}, "float32",
        elements * sizeof(float));
    py::dict output;
    output["generation"] = plan.generation;
    output["kind"] = plan.kind;
    output["success"] = plan.success;
    output["phase_count"] = plan.phase_count;
    output["trajectory_dt"] = std::vector<float>(
        plan.trajectory_dt.begin(),
        plan.trajectory_dt.begin() + plan.phase_count);
    output["buffers"] = std::move(buffers);
    return output;
  }

 public:

 private:
  mutable std::mutex mutex_;
  int obstacle_count_{1};
  float table_width_{0.0F};
  float table_depth_{0.0F};
  float table_thickness_{0.0F};
  float table_top_z_{0.0F};
  cudaStream_t stream_{nullptr};
  std::unique_ptr<curobo::robot::Scene> scene_;
  std::unique_ptr<MotionRuntime> motion_;
  DeviceAllocation goal_joint_position_;
  DeviceAllocation preview_joint_position_;
  DeviceAllocation grasp_transform_;
  DeviceAllocation table_box_;
  DeviceAllocation table_rgba_;
  std::vector<float> default_joint_position_host_;
  std::uint64_t generation_{0};
  LatestPlan latest_{};
};

}  // namespace

void bind_planning_runtime(py::module_& module) {
  py::class_<NativePlanningRuntime>(module, "NativePlanningRuntime")
      .def(py::init<const std::string&, float, float, float, float, const std::vector<std::array<float,6>>&>(),
           py::arg("artifact_directory"), py::arg("table_width") = 2.0F,
           py::arg("table_depth") = 2.0F,
           py::arg("table_thickness") = 0.05F,
           py::arg("table_top_z") = 0.0F,
           py::arg("static_cuboids") = std::vector<std::array<float,6>>{})
      .def("set_current_joint_position",
           &NativePlanningRuntime::set_current_joint_position,
           py::arg("joint_position"))
      .def("plan_configuration", &NativePlanningRuntime::plan_configuration,
           py::arg("goal_joint_position"))
      .def("set_execution_speed_scale", &NativePlanningRuntime::set_execution_speed_scale,
           py::arg("scale"), py::arg("grasp_insertion_scale") = 0.8F)
      .def("plan_pose", &NativePlanningRuntime::plan_pose,
           py::arg("robot_from_goal"))
      .def("plan_grasp", &NativePlanningRuntime::plan_grasp,
           py::arg("robot_from_grasp"), py::arg("approach_offset") = -0.15F,
           py::arg("lift_offset") = -0.15F,
           py::arg("double_pass_constrained_phases") = false)
      .def("download_plan", &NativePlanningRuntime::download_plan,
           py::arg("generation"))
      .def("preview_joint_position", &NativePlanningRuntime::preview_joint_position,
           py::arg("generation"), py::arg("sample"), py::arg("gripper_position"))
      .def("robot_from_tool", &NativePlanningRuntime::robot_from_tool)
      .def_property_readonly("config", &NativePlanningRuntime::config)
      .def_property_readonly("cuda_buffers",
                             &NativePlanningRuntime::cuda_buffers)
      .def_property_readonly("cuda_stream",
                             &NativePlanningRuntime::cuda_stream);
}

}  // namespace robot_deploy
