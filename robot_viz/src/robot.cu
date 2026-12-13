// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_render.hpp"
#include "viz/robot.hpp"
#include "robot_asset.hpp"

#include <curobo_robot_runtime/kinematics.h>

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

namespace viz {

using detail::RobotGeometryView;
using detail::RobotStateView;
using detail::RobotTrajectoryView;
bool has_curobo() noexcept { return true; }

namespace {

void cuda_check(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { resize(count); }
  explicit DeviceBuffer(const std::vector<T>& values) : DeviceBuffer(values.size()) {
    if (!values.empty()) {
      cuda_check(cudaMemcpy(data_, values.data(), bytes(), cudaMemcpyHostToDevice),
                 "upload robot asset");
    }
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      cudaFree(data_);
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }
  void resize(std::size_t count) {
    if (count == count_) return;
    cudaFree(data_);
    data_ = nullptr;
    count_ = count;
    if (count != 0) {
      cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), bytes()),
                 "allocate robot device buffer");
    }
  }
  T* get() noexcept { return data_; }
  const T* get() const noexcept { return data_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }

 private:
  T* data_{nullptr};
  std::size_t count_{0};
};

__global__ void poses_to_transforms(const float* positions,
                                    const float* quaternions,
                                    const float* world_from_robot,
                                    float* destination,
                                    std::size_t transform_count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= transform_count) return;

  const float* p = positions + index * 3;
  const float* q = quaternions + index * 4;
  const float w = q[0];
  const float x = q[1];
  const float y = q[2];
  const float z = q[3];
  const float local[12] = {
      1.0F - 2.0F * (y * y + z * z), 2.0F * (x * y - z * w),
      2.0F * (x * z + y * w), p[0],
      2.0F * (x * y + z * w), 1.0F - 2.0F * (x * x + z * z),
      2.0F * (y * z - x * w), p[1],
      2.0F * (x * z - y * w), 2.0F * (y * z + x * w),
      1.0F - 2.0F * (x * x + y * y), p[2]};
  float* output = destination + index * 16;
#pragma unroll
  for (int row = 0; row < 3; ++row) {
#pragma unroll
    for (int column = 0; column < 4; ++column) {
      float value = world_from_robot[row * 4 + 3] *
                    (column == 3 ? 1.0F : 0.0F);
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        value = fmaf(world_from_robot[row * 4 + k],
                     local[k * 4 + column], value);
      }
      output[row * 4 + column] = value;
    }
  }
  output[12] = 0.0F;
  output[13] = 0.0F;
  output[14] = 0.0F;
  output[15] = 1.0F;
}

struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  ~Graph() {
    if (executable != nullptr) cudaGraphExecDestroy(executable);
    if (graph != nullptr) cudaGraphDestroy(graph);
  }
};

}  // namespace

class Robot::Impl {
 public:
  Impl(Viewer& viewer, RobotConfig config)
      : viewer_(viewer), config_(std::move(config)) {
    if (config_.asset_path.empty() || config_.trajectory_steps == 0 ||
        !(config_.trajectory_alpha > 0.0F && config_.trajectory_alpha <= 1.0F)) {
      throw std::invalid_argument("Invalid robot configuration");
    }
    load_asset();
    world_from_robot_ = DeviceBuffer<float>(16);
    state_q_ = DeviceBuffer<float>(joint_count());
    target_q_ = DeviceBuffer<float>(joint_count());
    trajectory_q_ = DeviceBuffer<float>(config_.trajectory_steps * joint_count());
    allocate_outputs(1, state_positions_, state_quaternions_, state_jacobians_,
                     state_transforms_);
    allocate_outputs(1, target_positions_, target_quaternions_, target_jacobians_,
                     target_transforms_);
    allocate_outputs(config_.trajectory_steps, trajectory_positions_,
                     trajectory_quaternions_, trajectory_jacobians_,
                     trajectory_transforms_);
    set_world_from_robot(config_.world_from_robot, nullptr);
    cuda_check(cudaMemset(state_q_.get(), 0, state_q_.bytes()),
               "initialize robot state");
    cuda_check(cudaMemset(target_q_.get(), 0, target_q_.bytes()),
               "initialize robot target");
    cuda_check(cudaMemset(trajectory_q_.get(), 0, trajectory_q_.bytes()),
               "initialize robot trajectory");
    build_graph(state_graph_, state_q_.get(), 1, state_positions_.get(),
                state_quaternions_.get(), state_jacobians_.get(),
                state_transforms_.get());
    build_graph(target_graph_, target_q_.get(), 1, target_positions_.get(),
                target_quaternions_.get(), target_jacobians_.get(),
                target_transforms_.get());
    build_graph(trajectory_graph_, trajectory_q_.get(), config_.trajectory_steps,
                trajectory_positions_.get(), trajectory_quaternions_.get(),
                trajectory_jacobians_.get(), trajectory_transforms_.get());
  }

  ~Impl() {
    cudaDeviceSynchronize();
    viewer_.clear_robot();
  }

  void load_asset() {
    const auto path = std::filesystem::absolute(config_.asset_path);
    const auto asset = detail::read_robot_asset(path.string());
    const auto& runtime_directory = asset.runtime_directory;
    const auto& asset_link_names = asset.link_names;
    const auto& vertices = asset.vertices;
    const auto& triangles = asset.triangles;
    const auto& vertex_links = asset.vertex_links;
    const auto& colors = asset.colors;
    const auto vertex_count = vertices.size() / 3;
    const auto triangle_count = triangles.size() / 3;
    const auto link_count = asset_link_names.size();

    int device = 0;
    cuda_check(cudaGetDevice(&device), "get CUDA device");
    kinematics_ = std::make_unique<curobo::robot::Kinematics>(
        (path.parent_path() / runtime_directory).string(), device);
    info_ = kinematics_->info();
    if (link_count != static_cast<std::uint32_t>(info_.num_tool_frames)) {
      throw std::runtime_error("Visual links do not match cuRobo tool frames");
    }
    for (int index = 0; index < info_.num_dof; ++index) {
      joint_names_.push_back(kinematics_->joint_name(index));
    }
    for (int index = 0; index < info_.num_tool_frames; ++index) {
      const std::string runtime_name = kinematics_->tool_frame_name(index);
      if (runtime_name != asset_link_names[static_cast<std::size_t>(index)]) {
        throw std::runtime_error(
            "Visual link order does not match cuRobo tool-frame order");
      }
      link_names_.push_back(runtime_name);
    }

    vertices_ = DeviceBuffer<float>(vertices);
    triangles_ = DeviceBuffer<std::uint32_t>(triangles);
    vertex_links_ = DeviceBuffer<std::uint32_t>(vertex_links);
    colors_ = DeviceBuffer<std::uint8_t>(colors);
    viewer_.set_robot_geometry(
        RobotGeometryView{vertices_.get(), triangles_.get(), vertex_links_.get(),
                          colors_.get(), vertex_count, triangle_count, link_count},
        nullptr);
    cuda_check(cudaStreamSynchronize(nullptr), "stage robot geometry");
  }

  void allocate_outputs(std::size_t steps, DeviceBuffer<float>& positions,
                        DeviceBuffer<float>& quaternions,
                        DeviceBuffer<float>& jacobians,
                        DeviceBuffer<float>& transforms) {
    positions.resize(steps * link_count() * 3);
    quaternions.resize(steps * link_count() * 4);
    jacobians.resize(steps * link_count() * 6 * joint_count());
    transforms.resize(steps * link_count() * 16);
  }

  void build_graph(Graph& target, float* q, std::size_t steps, float* positions,
                   float* quaternions, float* jacobians, float* transforms) {
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create robot graph stream");
    try {
      cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                 "begin robot CUDA graph capture");
      kinematics_->forward(q, positions, quaternions, jacobians, 1,
                           static_cast<int>(steps), stream);
      const std::size_t transform_count = steps * link_count();
      constexpr int threads = 256;
      poses_to_transforms<<<
          static_cast<unsigned int>((transform_count + threads - 1) / threads),
          threads, 0, stream>>>(positions, quaternions, world_from_robot_.get(),
                                transforms, transform_count);
      cuda_check(cudaGetLastError(), "launch robot pose conversion");
      cuda_check(cudaStreamEndCapture(stream, &target.graph),
                 "end robot CUDA graph capture");
      cuda_check(cudaGraphInstantiate(&target.executable, target.graph, 0),
                 "instantiate robot CUDA graph");
    } catch (...) {
      cudaStreamEndCapture(stream, &target.graph);
      cudaStreamDestroy(stream);
      throw;
    }
    cuda_check(cudaStreamDestroy(stream), "destroy robot graph stream");
  }

  void set_world_from_robot(const std::array<float, 16>& transform,
                            cudaStream_t stream) {
    cuda_check(cudaMemcpyAsync(world_from_robot_.get(), transform.data(),
                               16 * sizeof(float), cudaMemcpyHostToDevice, stream),
               "upload world-from-robot transform");
    cuda_check(cudaStreamSynchronize(stream), "complete world transform upload");
  }

  void set_state(RobotJointStateView state, cudaStream_t stream) {
    if (state.positions == nullptr || state.joint_count != joint_count()) {
      throw std::invalid_argument("Robot state must be CUDA float32 [joint_count]");
    }
    cuda_check(cudaMemcpyAsync(state_q_.get(), state.positions, state_q_.bytes(),
                               cudaMemcpyDeviceToDevice, stream),
               "copy robot joint state");
    cuda_check(cudaGraphLaunch(state_graph_.executable, stream),
               "launch robot-state CUDA graph");
    viewer_.set_robot_state(
        RobotStateView{state_transforms_.get(), link_count()}, stream);
  }

  void set_state_host(const float* positions, std::size_t count, cudaStream_t stream) {
    if (!positions || count != joint_count()) throw std::invalid_argument("Invalid host robot state");
    for (std::size_t i = 0; i < count; ++i)
      if (!std::isfinite(positions[i])) throw std::invalid_argument("Nonfinite host robot state");
    cuda_check(cudaMemcpyAsync(state_q_.get(), positions, state_q_.bytes(), cudaMemcpyHostToDevice, stream), "stage host robot state");
    cuda_check(cudaStreamSynchronize(stream), "complete host state upload");
    cuda_check(cudaGraphLaunch(state_graph_.executable, stream), "launch host-state GPU FK");
    viewer_.set_robot_state(RobotStateView{state_transforms_.get(), link_count()}, stream);
  }
  void set_target(RobotJointStateView state, cudaStream_t stream) {
    if (state.positions == nullptr || state.joint_count != joint_count()) {
      throw std::invalid_argument("Robot target must be CUDA float32 [joint_count]");
    }
    cuda_check(cudaMemcpyAsync(target_q_.get(), state.positions, target_q_.bytes(),
                               cudaMemcpyDeviceToDevice, stream),
               "copy robot joint target");
    cuda_check(cudaGraphLaunch(target_graph_.executable, stream),
               "launch robot-target CUDA graph");
    viewer_.set_robot_target(
        RobotStateView{target_transforms_.get(), link_count()}, stream);
  }
  void set_target_host(const float* positions, std::size_t count, cudaStream_t stream) {
    if (!positions || count != joint_count()) throw std::invalid_argument("Invalid host robot target");
    for (std::size_t i = 0; i < count; ++i)
      if (!std::isfinite(positions[i])) throw std::invalid_argument("Nonfinite host robot target");
    cuda_check(cudaMemcpyAsync(target_q_.get(), positions, target_q_.bytes(), cudaMemcpyHostToDevice, stream), "stage host robot target");
    cuda_check(cudaStreamSynchronize(stream), "complete host target upload");
    cuda_check(cudaGraphLaunch(target_graph_.executable, stream), "launch target GPU FK");
    viewer_.set_robot_target(RobotStateView{target_transforms_.get(), link_count()}, stream);
  }
  void set_trajectory_host(const float* positions, std::size_t steps, std::size_t count, cudaStream_t stream) {
    if (!positions || !steps || steps > config_.trajectory_steps || count != joint_count())
      throw std::invalid_argument("Invalid host robot trajectory");
    for (std::size_t i = 0; i < steps * count; ++i)
      if (!std::isfinite(positions[i])) throw std::invalid_argument("Nonfinite host robot trajectory");
    cuda_check(cudaMemcpyAsync(trajectory_q_.get(), positions, steps * count * sizeof(float), cudaMemcpyHostToDevice, stream), "stage host robot trajectory");
    cuda_check(cudaStreamSynchronize(stream), "complete host trajectory upload");
    cuda_check(cudaGraphLaunch(trajectory_graph_.executable, stream), "launch host-trajectory GPU FK");
    viewer_.set_robot_trajectory(RobotTrajectoryView{trajectory_transforms_.get(), steps, link_count(), config_.trajectory_alpha}, stream);
  }
  void set_trajectory(RobotJointTrajectoryView trajectory, cudaStream_t stream) {
    if (trajectory.positions == nullptr || trajectory.step_count == 0 ||
        trajectory.step_count > config_.trajectory_steps ||
        trajectory.joint_count != joint_count()) {
      throw std::invalid_argument(
          "Robot trajectory must fit configured [maximum_steps, joint_count]");
    }
    cuda_check(cudaMemcpyAsync(trajectory_q_.get(), trajectory.positions,
                               trajectory.step_count * trajectory.joint_count *
                                   sizeof(float),
                               cudaMemcpyDeviceToDevice, stream),
               "copy robot joint trajectory");
    cuda_check(cudaGraphLaunch(trajectory_graph_.executable, stream),
               "launch robot-trajectory CUDA graph");
    viewer_.set_robot_trajectory(
        RobotTrajectoryView{trajectory_transforms_.get(), trajectory.step_count,
                            link_count(), config_.trajectory_alpha},
        stream);
  }

  std::size_t joint_count() const noexcept {
    return static_cast<std::size_t>(info_.num_dof);
  }
  std::size_t link_count() const noexcept {
    return static_cast<std::size_t>(info_.num_tool_frames);
  }

  Viewer& viewer_;
  RobotConfig config_;
  std::unique_ptr<curobo::robot::Kinematics> kinematics_;
  CuroboRobotInfo info_{};
  std::vector<std::string> joint_names_;
  std::vector<std::string> link_names_;
  DeviceBuffer<float> vertices_;
  DeviceBuffer<std::uint32_t> triangles_;
  DeviceBuffer<std::uint32_t> vertex_links_;
  DeviceBuffer<std::uint8_t> colors_;
  DeviceBuffer<float> world_from_robot_;
  DeviceBuffer<float> state_q_;
  DeviceBuffer<float> target_q_;
  DeviceBuffer<float> trajectory_q_;
  DeviceBuffer<float> state_positions_;
  DeviceBuffer<float> state_quaternions_;
  DeviceBuffer<float> state_jacobians_;
  DeviceBuffer<float> state_transforms_;
  DeviceBuffer<float> target_positions_;
  DeviceBuffer<float> target_quaternions_;
  DeviceBuffer<float> target_jacobians_;
  DeviceBuffer<float> target_transforms_;
  DeviceBuffer<float> trajectory_positions_;
  DeviceBuffer<float> trajectory_quaternions_;
  DeviceBuffer<float> trajectory_jacobians_;
  DeviceBuffer<float> trajectory_transforms_;
  Graph state_graph_;
  Graph target_graph_;
  Graph trajectory_graph_;
};

Robot::Robot(Viewer& viewer, RobotConfig config)
    : impl_(std::make_unique<Impl>(viewer, std::move(config))) {}
Robot::~Robot() = default;
std::size_t Robot::joint_count() const noexcept { return impl_->joint_count(); }
std::size_t Robot::link_count() const noexcept { return impl_->link_count(); }
std::size_t Robot::trajectory_steps() const noexcept {
  return impl_->config_.trajectory_steps;
}
const std::vector<std::string>& Robot::joint_names() const noexcept {
  return impl_->joint_names_;
}
const std::vector<std::string>& Robot::link_names() const noexcept {
  return impl_->link_names_;
}
std::array<float, 16> Robot::link_transform(std::size_t index, cudaStream_t stream) const {
  if (index >= link_count()) throw std::invalid_argument("Invalid robot link index");
  std::array<float, 16> transform{};
  cuda_check(cudaMemcpyAsync(transform.data(), impl_->state_transforms_.get() + index * 16,
                             sizeof(transform), cudaMemcpyDeviceToHost, stream),
             "read GPU link transform for inspection");
  cuda_check(cudaStreamSynchronize(stream), "complete link inspection metadata");
  return transform;
}
void Robot::set_world_from_robot(const std::array<float, 16>& transform,
                                 cudaStream_t stream) {
  impl_->set_world_from_robot(transform, stream);
}
void Robot::set_state(RobotJointStateView state, cudaStream_t stream) {
  impl_->set_state(state, stream);
}
void Robot::set_target(RobotJointStateView state, cudaStream_t stream) {
  impl_->set_target(state, stream);
}
void Robot::set_trajectory(RobotJointTrajectoryView trajectory,
                           cudaStream_t stream) {
  impl_->set_trajectory(trajectory, stream);
}
void Robot::set_state_host(const float* positions, std::size_t count, cudaStream_t stream) {
  impl_->set_state_host(positions, count, stream);
}
void Robot::set_target_host(const float* positions, std::size_t count, cudaStream_t stream) {
  impl_->set_target_host(positions, count, stream);
}
void Robot::set_trajectory_host(const float* positions, std::size_t steps, std::size_t count, cudaStream_t stream) {
  impl_->set_trajectory_host(positions, steps, count, stream);
}
void Robot::set_spheres_visible(bool visible, cudaStream_t) {
  if (visible) throw std::logic_error("GPU visual robot spheres require Viewer::set_robot_spheres");
  impl_->viewer_.clear_robot_spheres();
}
void Robot::clear_state() { impl_->viewer_.clear_robot_state(); }
void Robot::clear_trajectory() { impl_->viewer_.clear_robot_trajectory(); }

}  // namespace viz
