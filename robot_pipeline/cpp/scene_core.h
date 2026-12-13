// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native scene implementation shared by the deployment owner.
#pragma once
#include "scene_types.h"

#include "attachment_kernels.h"
#include "motion_runtime.h"
#include "mapping_kernels.h"
#include "task_policy.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <scenefields_mapper_runtime/api.h>
#include <curobo_robot_runtime/scene.h>
#include <curobo_robot_runtime/cluster_sphere_fit.h>
#include <neural_perception/runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace robot_deploy::scene_native {

constexpr int kSemanticClasses = 4;
constexpr int kInstanceSlotCount = 256;
constexpr int kMaximumDetections = 2 * neural_perception::runtime::kDetectionCapacity;
constexpr int kMaximumAttachmentPoints = 32768;
constexpr int kAttachmentSphereCount = 32;
constexpr float kAttachmentSpherePadding = 0.0075F;
// Extra collision margin applied only after post-lift held-object fitting.
constexpr float kHeldAttachmentRadiusMargin = 0.01F;

std::string cluster_kernel_directory() {
  Dl_info location{};
  if (dladdr(reinterpret_cast<const void*>(&cluster_kernel_directory), &location) == 0)
    throw std::runtime_error("Cannot locate the native Cluster fitter library");
  auto parent = std::filesystem::path(location.dli_fname).parent_path();
  for (int level = 0; level < 4; ++level, parent = parent.parent_path()) {
    const auto directory = parent / "share/cluster-sphere-fit";
    if (std::filesystem::is_regular_file(directory / "cluster_sphere_fit.meta"))
      return directory.string();
  }
  throw std::runtime_error("Cluster attachment kernels are missing from runtime/share/cluster-sphere-fit");
}

enum class AttachmentState {
  NONE = 0,
  PREPARED = 1,
  ATTACHED = 3,
};

const char* attachment_state_name(AttachmentState state) {
  switch (state) {
    case AttachmentState::NONE:
      return "none";
    case AttachmentState::PREPARED:
      return "prepared";
    case AttachmentState::ATTACHED:
      return "attached";
  }
  return "none";
}

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

void check_mapper(int status, const char* operation) {
  if (status != 0) {
    throw std::runtime_error(std::string(operation) + ": " + scenefields_mapper_last_error());
  }
}

float mapper_config_float(SceneFieldsMapperRuntime* runtime, const char* name) {
  float value = 0.0F;
  check_mapper(scenefields_mapper_config_float(runtime, name, &value), "read mapper float config");
  return value;
}

std::int64_t monotonic_time_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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
    if (pointer_ != nullptr) check_cuda(cudaFree(pointer_), "cudaFree(mapping)");
    pointer_ = nullptr;
    bytes_ = bytes;
    check_cuda(cudaMalloc(&pointer_, std::max<std::size_t>(bytes, 1)), "cudaMalloc(mapping)");
  }
  void* data() const { return pointer_; }
  std::uint64_t address() const { return reinterpret_cast<std::uint64_t>(pointer_); }
  std::size_t bytes() const { return bytes_; }

 private:
  void* pointer_{nullptr};
  std::size_t bytes_{0};
};

struct MapperDeleter {
  void operator()(SceneFieldsMapperRuntime* runtime) const { scenefields_mapper_destroy(runtime); }
};

std::uint64_t descriptor_pointer(const TensorSet& descriptors, const char* name,
                                 const char* dtype) {
  const auto& t = descriptors.at(name);
  native::check_tensor(t, dtype);
  return reinterpret_cast<std::uint64_t>(t.pointer);
}

DeviceTensor buffer_descriptor(std::uint64_t p, std::vector<std::int64_t> shape, const char* dtype,
                               std::size_t bytes) {
  return native::cuda_buffer_descriptor(reinterpret_cast<const void*>(p), std::move(shape), dtype,
                                        bytes);
}

std::array<float, 4> quaternion_wxyz(const float* matrix) {
  const float trace = matrix[0] + matrix[5] + matrix[10];
  std::array<float, 4> quaternion{};
  if (trace > 0.0F) {
    const float scale = 2.0F * std::sqrt(trace + 1.0F);
    quaternion = {0.25F * scale, (matrix[9] - matrix[6]) / scale, (matrix[2] - matrix[8]) / scale,
                  (matrix[4] - matrix[1]) / scale};
  } else if (matrix[0] > matrix[5] && matrix[0] > matrix[10]) {
    const float scale = 2.0F * std::sqrt(1.0F + matrix[0] - matrix[5] - matrix[10]);
    quaternion = {(matrix[9] - matrix[6]) / scale, 0.25F * scale, (matrix[1] + matrix[4]) / scale,
                  (matrix[2] + matrix[8]) / scale};
  } else if (matrix[5] > matrix[10]) {
    const float scale = 2.0F * std::sqrt(1.0F + matrix[5] - matrix[0] - matrix[10]);
    quaternion = {(matrix[2] - matrix[8]) / scale, (matrix[1] + matrix[4]) / scale, 0.25F * scale,
                  (matrix[6] + matrix[9]) / scale};
  } else {
    const float scale = 2.0F * std::sqrt(1.0F + matrix[10] - matrix[0] - matrix[5]);
    quaternion = {(matrix[4] - matrix[1]) / scale, (matrix[2] + matrix[8]) / scale,
                  (matrix[6] + matrix[9]) / scale, 0.25F * scale};
  }
  float norm = 0.0F;
  for (float value : quaternion) norm += value * value;
  norm = std::sqrt(norm);
  if (!(norm > 1.0e-6F) || !std::isfinite(norm)) {
    throw std::invalid_argument("world_from_camera contains an invalid rotation");
  }
  for (float& value : quaternion) value /= norm;
  return quaternion;
}

void validate_rigid_transform(const std::array<float, 16>& transform, const char* label) {
  for (float value : transform) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string(label) + " must be finite");
    }
  }
  if (std::abs(transform[12]) > 1.0e-5F || std::abs(transform[13]) > 1.0e-5F ||
      std::abs(transform[14]) > 1.0e-5F || std::abs(transform[15] - 1.0F) > 1.0e-5F) {
    throw std::invalid_argument(std::string(label) + " must be a homogeneous transform");
  }
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      float dot = 0.0F;
      for (int inner = 0; inner < 3; ++inner) {
        dot += transform[inner * 4 + row] * transform[inner * 4 + column];
      }
      const float expected = row == column ? 1.0F : 0.0F;
      if (std::abs(dot - expected) > 5.0e-3F) {
        throw std::invalid_argument(std::string(label) + " rotation must be orthonormal");
      }
    }
  }
  const float determinant =
      transform[0] * (transform[5] * transform[10] - transform[6] * transform[9]) -
      transform[1] * (transform[4] * transform[10] - transform[6] * transform[8]) +
      transform[2] * (transform[4] * transform[9] - transform[5] * transform[8]);
  if (std::abs(determinant - 1.0F) > 5.0e-3F) {
    throw std::invalid_argument(std::string(label) + " rotation must be right-handed");
  }
}

std::array<float, 16> multiply_transform(const std::array<float, 16>& left,
                                         const std::array<float, 16>& right) {
  std::array<float, 16> output{};
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      for (int inner = 0; inner < 4; ++inner) {
        output[row * 4 + column] += left[row * 4 + inner] * right[inner * 4 + column];
      }
    }
  }
  return output;
}

std::array<float, 16> rigid_inverse(const std::array<float, 16>& transform) {
  std::array<float, 16> inverse{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
                                0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      inverse[row * 4 + column] = transform[column * 4 + row];
    }
    for (int inner = 0; inner < 3; ++inner) {
      inverse[row * 4 + 3] -= inverse[row * 4 + inner] * transform[inner * 4 + 3];
    }
  }
  return inverse;
}

class NativeMapperRuntime {
 public:
  NativeMapperRuntime(const std::string& artifact_directory, int maximum_display_voxels, bool prioritized = false)
      : maximum_display_voxels_(maximum_display_voxels) {
    native::FailureCleanup failure_cleanup([this] { cleanup_resources(); });
    if (maximum_display_voxels_ <= 0) {
      throw std::invalid_argument("maximum_display_voxels must be positive");
    }
    check_cuda(cudaSetDevice(0), "cudaSetDevice(mapping)");
    int priority = 0;
    if (prioritized) check_cuda(cudaDeviceGetStreamPriorityRange(nullptr, &priority), "mapping stream priority");
    check_cuda(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, priority),
               "cudaStreamCreate(mapping)");
    check_cuda(cudaEventCreate(&start_event_), "cudaEventCreate(mapping start)");
    check_cuda(cudaEventCreate(&tsdf_start_event_), "cudaEventCreate(mapping TSDF start)");
    check_cuda(cudaEventCreate(&tsdf_end_event_), "cudaEventCreate(mapping TSDF end)");
    check_cuda(cudaEventCreate(&esdf_start_event_), "cudaEventCreate(mapping ESDF start)");
    check_cuda(cudaEventCreate(&esdf_end_event_), "cudaEventCreate(mapping ESDF end)");
    check_cuda(cudaEventCreate(&end_event_), "cudaEventCreate(mapping end)");
    SceneFieldsMapperRuntime* runtime = nullptr;
    check_mapper(scenefields_mapper_create(artifact_directory.c_str(), 0, &runtime), "create mapper");
    mapper_.reset(runtime);
    check_mapper(scenefields_mapper_get_device_view(mapper_.get(), &view_), "get mapper CUDA view");
    validate_artifact();
    const std::size_t pixels =
        static_cast<std::size_t>(camera_count_) * image_height_ * image_width_;
    depth_batch_.allocate(pixels * sizeof(float));
    rgb_batch_.allocate(pixels * 3 * sizeof(std::uint8_t));
    semantic_batch_.allocate(pixels * kSemanticClasses * sizeof(__half));
    instance_batch_.allocate(pixels * sizeof(std::uint8_t));
    held_payload_mask_.allocate(pixels * sizeof(std::uint8_t));
    attachment_camera_transforms_.allocate(camera_count_ * 16 * sizeof(float));
    instance_slot_track_ids_.allocate(kInstanceSlotCount * sizeof(std::int32_t));
    instance_slot_last_seen_.allocate(kInstanceSlotCount * sizeof(std::int32_t));
    detection_instance_slots_.allocate(kMaximumDetections * sizeof(std::uint8_t));
    attached_detection_flags_.allocate(kMaximumDetections * sizeof(std::uint8_t));
    attached_detection_count_.allocate(sizeof(std::int32_t));
    recycled_instance_slots_.allocate(kInstanceSlotCount * sizeof(std::uint8_t));
    reset_instance_registry_unlocked();
    intrinsics_.allocate(static_cast<std::size_t>(camera_count_) * 9 * sizeof(float));
    camera_from_world_.allocate(static_cast<std::size_t>(camera_count_) * 16 * sizeof(float));
    camera_positions_.allocate(static_cast<std::size_t>(camera_count_) * 3 * sizeof(float));
    camera_quaternions_.allocate(static_cast<std::size_t>(camera_count_) * 4 * sizeof(float));
    centers_.allocate(static_cast<std::size_t>(maximum_display_voxels_) * 3 * sizeof(float));
    pool_indices_.allocate(static_cast<std::size_t>(maximum_display_voxels_) *
                           sizeof(std::int32_t));
    occupied_count_.allocate(sizeof(std::int32_t));
    const std::size_t display_capacity =
        static_cast<std::size_t>(maximum_display_voxels_ + kMaximumAttachmentPoints);
    display_voxels_.allocate(display_capacity * 4 * sizeof(float));
    display_rgba_.allocate(display_capacity * 4 * sizeof(std::uint8_t));
    display_semantics_.allocate(display_capacity * kSemanticClasses * sizeof(__half));
    display_instances_.allocate(display_capacity * sizeof(std::uint8_t));
    selected_instance_match_count_.allocate(sizeof(std::int32_t));
    selected_instance_total_count_.allocate(sizeof(std::int32_t));
    selected_instance_sample_count_.allocate(sizeof(std::int32_t));
    selected_instance_semantic_sums_.allocate(kSemanticClasses * sizeof(float));
    selected_instance_slot_.allocate(sizeof(std::uint8_t));
    selected_instance_track_id_.allocate(sizeof(std::int32_t));
    selected_instance_candidate_.allocate(sizeof(std::uint64_t));
    world_from_robot_device_.allocate(16 * sizeof(float));
    world_from_source_.allocate(16 * sizeof(float));
    world_from_tool_at_grasp_.allocate(16 * sizeof(float));
    attachment_aabb_.allocate(6 * sizeof(float));
    attachment_gather_count_.allocate(sizeof(int));
    attachment_seed_bounds_.allocate(6 * sizeof(float));
    attachment_selected_voxels_.allocate(display_capacity * sizeof(std::uint8_t));
    attachment_tool_points_.allocate(static_cast<std::size_t>(kMaximumAttachmentPoints) * 3 *
                                     sizeof(float));
    attachment_spheres_.allocate(static_cast<std::size_t>(kAttachmentSphereCount) * 4 *
                                 sizeof(float));
    attachment_spheres_host_.resize(kAttachmentSphereCount);
    attachment_voxel_rotation_.allocate(9 * sizeof(float));
    curobo::robot::ClusterSphereFitConfig fit_config;
    fit_config.max_points = kMaximumAttachmentPoints;
    fit_config.max_spheres = kAttachmentSphereCount;
    attachment_fitter_ = std::make_unique<curobo::robot::ClusterSphereFitter>(
        cluster_kernel_directory(), fit_config);
    task_bounds_.allocate(256 * 8 * sizeof(float));
    const int maximum_slice = std::max({view_.esdf_shape[0] * view_.esdf_shape[1],
                                        view_.esdf_shape[0] * view_.esdf_shape[2],
                                        view_.esdf_shape[1] * view_.esdf_shape[2]});
    slice_voxels_.allocate(static_cast<std::size_t>(maximum_slice) * 4 * sizeof(float));
    slice_rgba_.allocate(static_cast<std::size_t>(maximum_slice) * 4 * sizeof(std::uint8_t));
    initialize_planning_scene();
  }

  // A planning owner has fixed Scene grids and motion scratch, but no second
  // TSDF mapper, perception engine, or instance registry.
  struct PlanningOnly {};
  NativeMapperRuntime(const NativeMapperRuntime& source, PlanningOnly)
      : view_(source.view_), camera_count_(source.camera_count_),
        image_height_(source.image_height_), image_width_(source.image_width_) {
    native::FailureCleanup cleanup([this] { cleanup_resources(); });
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create planning stream");
    for (auto* event : {&start_event_, &tsdf_start_event_, &tsdf_end_event_,
                        &esdf_start_event_, &esdf_end_event_, &end_event_})
      check_cuda(cudaEventCreate(event), "create planning event");
    world_from_robot_device_.allocate(16 * sizeof(float));
    attachment_spheres_.allocate(kAttachmentSphereCount * 4 * sizeof(float));
    initialize_planning_scene();
  }

  void configure_geometry(const std::array<float, 16>& world_from_robot) {
    world_from_robot_ = world_from_robot;
    robot_from_world_ = rigid_inverse(world_from_robot);
    check_cuda(cudaMemcpyAsync(world_from_robot_device_.data(), world_from_robot_.data(),
                               sizeof(world_from_robot_), cudaMemcpyHostToDevice, stream_),
               "configure mapping geometry");
    check_cuda(cudaStreamSynchronize(stream_), "complete mapping geometry");
  }
  void set_tool_pose_buffers(const float* position, const float* quaternion) {
    observed_tool_position_ = position;
    observed_tool_quaternion_ = quaternion;
  }
  const float* tool_position() const {
    return motion_ ? motion_->robot_from_tool_position() : observed_tool_position_;
  }
  const float* tool_quaternion() const {
    return motion_ ? motion_->robot_from_tool_quaternion() : observed_tool_quaternion_;
  }
  std::vector<std::array<float, 4>> attachment_spheres() const {
    return attachment_state_ == AttachmentState::ATTACHED ? attachment_spheres_host_
                                                        : std::vector<std::array<float, 4>>{};
  }
  // Called only at a perception frame boundary while the planner is idle.
  // Both fields are derived from this TSDF generation before either is copied.
  void unpin_planning_instance() { std::lock_guard lock(mutex_); planning_pinned_slot_ = 0; }
  void export_planning_snapshot(NativeMapperRuntime& target, int selected_slot,
                                cudaEvent_t ready) {
    std::lock_guard lock(mutex_);
    if (!mapper_ || target.mapper_ || !esdf_ready_)
      throw std::logic_error("Invalid planning snapshot ownership");
    planning_pinned_slot_ = selected_slot;
    if (selected_slot > 0) {
      SceneFieldsMapperSemanticFilter contact{};
      contact.target_class = 2; contact.require_argmax = 1;
      contact.exclude_instance_slot = selected_slot;
      check_mapper(counted_esdf(mapper_.get(),
          planning_other_objects_esdf_address_, &contact,
          reinterpret_cast<std::uint64_t>(stream_)), "snapshot contact ESDF");
    }
    SceneFieldsMapperSemanticFilter full{};
    full.target_class = 1; full.require_argmax = 1; full.exclude = 1;
    check_mapper(counted_esdf(mapper_.get(), planning_esdf_address_,
        &full, reinterpret_cast<std::uint64_t>(stream_)), "snapshot full ESDF");
    for (auto addresses : {std::pair{target.planning_esdf_address_, planning_esdf_address_},
                           std::pair{target.planning_other_objects_esdf_address_,
                                     planning_other_objects_esdf_address_}})
      check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(addresses.first),
          reinterpret_cast<void*>(addresses.second), esdf_voxel_count_ * sizeof(__half),
          cudaMemcpyDeviceToDevice, stream_), "freeze planning ESDF");
    target.esdf_generation_ = esdf_generation_;
    target.tsdf_generation_ = tsdf_generation_;
    target.esdf_ready_ = true;
    check_cuda(cudaEventRecord(ready, stream_), "publish frozen planning snapshot");
  }

  ~NativeMapperRuntime() { cleanup_resources(); }

 private:
  void cleanup_resources() noexcept {
    native::finish_stream(stream_);
    motion_.reset();
    planning_scene_.reset();
    mapper_.reset();
    if (start_event_ != nullptr) cudaEventDestroy(start_event_);
    if (tsdf_start_event_ != nullptr) cudaEventDestroy(tsdf_start_event_);
    if (tsdf_end_event_ != nullptr) cudaEventDestroy(tsdf_end_event_);
    if (esdf_start_event_ != nullptr) cudaEventDestroy(esdf_start_event_);
    if (esdf_end_event_ != nullptr) cudaEventDestroy(esdf_end_event_);
    if (end_event_ != nullptr) cudaEventDestroy(end_event_);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

 public:
  NativeMapperRuntime(const NativeMapperRuntime&) = delete;
  NativeMapperRuntime& operator=(const NativeMapperRuntime&) = delete;

  MappingStats integrate(const TensorSet& outputs, HostView<float> intrinsics,
                         HostView<float> world_from_camera, float object_score_threshold,
                         float robot_score_threshold, bool compute_esdf,
                         int display_mode, int probability_class,
                         std::int64_t usb_read_timestamp_ns,
                         std::int64_t inference_completed_timestamp_ns) {
    const std::int64_t mapping_entry_ns = monotonic_time_ns();
    std::lock_guard<std::mutex> lock(mutex_);
    validate_matrices(intrinsics, world_from_camera);
    const auto intrinsics_info = intrinsics;
    const auto world_info = world_from_camera;
    const auto* matrices = static_cast<const float*>(world_info.data());
    const bool calibration_changed =
        cached_intrinsics_.size() != static_cast<std::size_t>(intrinsics_info.size()) ||
        cached_world_from_camera_.size() != static_cast<std::size_t>(world_info.size()) ||
        std::memcmp(cached_intrinsics_.data(), intrinsics_info.data(), intrinsics_info.nbytes()) != 0 ||
        std::memcmp(cached_world_from_camera_.data(), matrices, world_info.nbytes()) != 0;
    std::vector<float> positions, quaternions, camera_from_world;
    if (calibration_changed) {
      positions.resize(static_cast<std::size_t>(camera_count_) * 3);
      quaternions.resize(static_cast<std::size_t>(camera_count_) * 4);
      camera_from_world.resize(static_cast<std::size_t>(camera_count_) * 16);
      for (int camera = 0; camera < camera_count_; ++camera) {
        const float* matrix = matrices + camera * 16;
        positions[camera * 3 + 0] = matrix[3];
        positions[camera * 3 + 1] = matrix[7];
        positions[camera * 3 + 2] = matrix[11];
        const auto quaternion = quaternion_wxyz(matrix);
        std::copy(quaternion.begin(), quaternion.end(), quaternions.begin() + camera * 4);
        std::array<float, 16> world_from_camera_matrix{};
        std::copy(matrix, matrix + 16, world_from_camera_matrix.begin());
        const auto inverse = rigid_inverse(world_from_camera_matrix);
        std::copy(inverse.begin(), inverse.end(), camera_from_world.begin() + camera * 16);
      }
    }
    check_cuda(cudaEventRecord(start_event_, stream_), "record mapping start");
    if (calibration_changed) {
      // These buffers survive reset. Avoid pageable host uploads on every frame;
      // compare values so a changed calibration still updates the GPU inputs.
      check_cuda(cudaMemcpyAsync(intrinsics_.data(), intrinsics_info.data(), intrinsics_.bytes(),
                                 cudaMemcpyHostToDevice, stream_),
                 "upload mapping intrinsics");
      check_cuda(cudaMemcpyAsync(camera_positions_.data(), positions.data(),
                                 camera_positions_.bytes(), cudaMemcpyHostToDevice, stream_),
                 "upload mapping camera positions");
      check_cuda(cudaMemcpyAsync(camera_quaternions_.data(), quaternions.data(),
                                 camera_quaternions_.bytes(), cudaMemcpyHostToDevice, stream_),
                 "upload mapping camera quaternions");
      check_cuda(cudaMemcpyAsync(camera_from_world_.data(), camera_from_world.data(),
                                 camera_from_world_.bytes(), cudaMemcpyHostToDevice, stream_),
                 "upload camera-from-world transforms");
      cached_intrinsics_.assign(intrinsics_info.data(), intrinsics_info.data() + intrinsics_info.size());
      cached_world_from_camera_.assign(matrices, matrices + world_info.size());
    }

    MappingSegmentationInput segmentation{};
    segmentation.boxes_xyxy = reinterpret_cast<const float*>(descriptor_pointer(
        outputs, "object_mask_boxes_xyxy", "float32"));
    segmentation.scores =
        reinterpret_cast<const float*>(descriptor_pointer(outputs, "object_scores", "float32"));
    segmentation.valid = reinterpret_cast<const std::int32_t*>(
        descriptor_pointer(outputs, "object_valid_int32", "int32"));
    segmentation.class_ids = reinterpret_cast<const std::int32_t*>(
        descriptor_pointer(outputs, "object_class_ids", "int32"));
    segmentation.track_ids = reinterpret_cast<const std::int32_t*>(
        descriptor_pointer(outputs, "object_track_ids", "int32"));
    segmentation.roi_probabilities = reinterpret_cast<const float*>(
        descriptor_pointer(outputs, "object_mask_roi_probabilities", "float32"));
    segmentation.robot_score =
        reinterpret_cast<const float*>(descriptor_pointer(outputs, "robot_scores", "float32"));
    segmentation.robot_probability = reinterpret_cast<const float*>(
        descriptor_pointer(outputs, "robot_mask_fullres_probabilities", "float32"));
    segmentation.robot_geometry_mask =
        outputs.contains("robot_geometry_mask")
            ? reinterpret_cast<const std::uint8_t*>(
                  descriptor_pointer(outputs, "robot_geometry_mask", "uint8"))
            : nullptr;
    segmentation.held_payload_mask = static_cast<const std::uint8_t*>(held_payload_mask_.data());
    segmentation.attached_detection_flags =
        static_cast<const std::uint8_t*>(attached_detection_flags_.data());
    segmentation.detection_capacity =
        camera_count_ * neural_perception::runtime::kDetectionCapacity;
    segmentation.roi_size = neural_perception::runtime::kMaskRoiSize;
    segmentation.object_score_threshold = object_score_threshold;
    segmentation.robot_score_threshold = robot_score_threshold;
    check_cuda(cudaMemsetAsync(held_payload_mask_.data(), 0, held_payload_mask_.bytes(), stream_),
               "clear held payload mask");
    check_cuda(cudaMemsetAsync(attached_detection_flags_.data(), 0,
                               attached_detection_flags_.bytes(), stream_),
               "clear attached detection flags");
    check_cuda(cudaMemsetAsync(attached_detection_count_.data(), 0,
                               attached_detection_count_.bytes(), stream_),
               "clear attached detection count");
    const auto depth_pointer =
        reinterpret_cast<const float*>(descriptor_pointer(outputs, "depth_m", "float32"));
    if (payload_owned_unlocked()) {
      launch_attachment_camera_transforms(
          static_cast<const float*>(camera_from_world_.data()),
          static_cast<const float*>(world_from_robot_device_.data()),
          tool_position(), tool_quaternion(), camera_count_,
          static_cast<float*>(attachment_camera_transforms_.data()), stream_);
      launch_depth_sphere_mask(static_cast<const float*>(attachment_spheres_.data()),
                               static_cast<int>(attachment_spheres_host_.size()),
                               static_cast<const float*>(attachment_camera_transforms_.data()),
                               static_cast<const float*>(intrinsics_.data()), 9, depth_pointer,
                               camera_count_, image_height_, image_width_, kPerceptionSpherePadding,
                               nullptr, static_cast<std::uint8_t*>(held_payload_mask_.data()),
                               stream_);
      launch_flag_attached_detections(
          segmentation, static_cast<const std::uint8_t*>(held_payload_mask_.data()), camera_count_,
          image_height_, image_width_, static_cast<std::uint8_t*>(attached_detection_flags_.data()),
          static_cast<std::int32_t*>(attached_detection_count_.data()), stream_);
      check_cuda(cudaGetLastError(), "project held payload ownership");
    }
    launch_update_instance_registry(
        segmentation, frame_count_ + 1, static_cast<std::int32_t*>(instance_slot_track_ids_.data()),
        static_cast<std::int32_t*>(instance_slot_last_seen_.data()),
        static_cast<std::uint8_t*>(detection_instance_slots_.data()),
        static_cast<std::uint8_t*>(recycled_instance_slots_.data()), view_, stream_,
        planning_pinned_slot_ > 0 ? planning_pinned_slot_ : attachment_instance_slot_);
    launch_pack_mapping_frame(
        reinterpret_cast<const std::uint8_t*>(
            descriptor_pointer(outputs, "left_rgb", "uint8")),
        depth_pointer, segmentation, camera_count_, image_height_, image_width_,
        static_cast<std::uint8_t*>(rgb_batch_.data()), static_cast<float*>(depth_batch_.data()),
        semantic_batch_.data(), static_cast<std::uint8_t*>(instance_batch_.data()),
        static_cast<const std::uint8_t*>(detection_instance_slots_.data()), stream_);
    check_cuda(cudaGetLastError(), "pack mapping frame");
    if (task_observations_enabled_) {
      launch_task_bounds(static_cast<const float*>(depth_batch_.data()), semantic_batch_.data(),
                         static_cast<const std::uint8_t*>(instance_batch_.data()),
                         static_cast<const float*>(intrinsics_.data()),
                         static_cast<const float*>(camera_positions_.data()),
                         static_cast<const float*>(camera_quaternions_.data()), camera_count_,
                         image_height_, image_width_, static_cast<float*>(task_bounds_.data()),
                         stream_);
      task_observation_ns_ = usb_read_timestamp_ns;
    }

    SceneFieldsMapperFeatureFrame frame{};
    frame.frame.depth_images = depth_batch_.address();
    frame.frame.rgb_images = rgb_batch_.address();
    frame.frame.intrinsics = intrinsics_.address();
    frame.frame.cam_positions = camera_positions_.address();
    frame.frame.cam_quaternions = camera_quaternions_.address();
    frame.frame.instance_image = instance_batch_.address();
    frame.frame.stream = reinterpret_cast<std::uint64_t>(stream_);
    frame.feature_grid = semantic_batch_.address();
    check_cuda(cudaEventRecord(tsdf_start_event_, stream_), "record TSDF start");
    check_mapper(scenefields_mapper_integrate_features(mapper_.get(), &frame),
                 "integrate mapping frame");
    check_cuda(cudaEventRecord(tsdf_end_event_, stream_), "record TSDF end");

    float esdf_ms = 0.0F;
    double usb_read_to_planning_esdf_ms = -1.0;
    double inference_to_mapping_ms = -1.0;
    double mapping_to_planning_esdf_ms = -1.0;
    std::int64_t planning_esdf_ready_ns = 0;
    if (inference_completed_timestamp_ns > 0 &&
        mapping_entry_ns >= inference_completed_timestamp_ns) {
      inference_to_mapping_ms =
          static_cast<double>(mapping_entry_ns - inference_completed_timestamp_ns) / 1.0e6;
    }
    if (compute_esdf) {
      check_cuda(cudaEventRecord(esdf_start_event_, stream_), "record ESDF start");
      SceneFieldsMapperSemanticFilter filter{};
      filter.target = 0;
      filter.target_class = 1;
      filter.require_argmax = 1;
      filter.exclude = 1;
      check_mapper(
          counted_esdf(mapper_.get(), planning_esdf_address_, &filter,
                                              reinterpret_cast<std::uint64_t>(stream_)),
          "compute robot-excluded ESDF");
      check_cuda(cudaEventRecord(esdf_end_event_, stream_), "record ESDF end");
      check_cuda(cudaEventSynchronize(esdf_end_event_), "wait for planning ESDF");
      check_cuda(cudaEventElapsedTime(&esdf_ms, esdf_start_event_, esdf_end_event_),
                 "measure ESDF");
      const std::int64_t ready_ns = monotonic_time_ns();
      planning_esdf_ready_ns = ready_ns;
      if (usb_read_timestamp_ns > 0 && ready_ns >= usb_read_timestamp_ns) {
        usb_read_to_planning_esdf_ms =
            static_cast<double>(ready_ns - usb_read_timestamp_ns) / 1.0e6;
      }
      if (ready_ns >= mapping_entry_ns) {
        mapping_to_planning_esdf_ms = static_cast<double>(ready_ns - mapping_entry_ns) / 1.0e6;
      }
      esdf_ready_ = true;
      ++esdf_generation_;
    }

    int required = 0;
    int written = 0;
    check_mapper(
        scenefields_mapper_extract_occupied(
            mapper_.get(), centers_.address(), pool_indices_.address(), occupied_count_.address(),
            maximum_display_voxels_, 1, view_.voxel_size * 0.75F,
            reinterpret_cast<std::uint64_t>(stream_), &required, &written),
        "extract occupied mapping voxels");
    const int mapped_display_count = std::min({required, written, maximum_display_voxels_});
    display_count_ = mapped_display_count;
    mapped_display_count_ = mapped_display_count;
    if (mapped_display_count > 0) {
      launch_pack_mapping_voxels(
          static_cast<const float*>(centers_.data()),
          static_cast<const std::int32_t*>(pool_indices_.data()), mapped_display_count, view_,
          static_cast<const std::int32_t*>(instance_slot_track_ids_.data()),
          display_mode, probability_class, static_cast<float*>(display_voxels_.data()),
          static_cast<std::uint8_t*>(display_rgba_.data()), display_semantics_.data(),
          static_cast<std::uint8_t*>(display_instances_.data()), stream_);
      check_cuda(cudaGetLastError(), "pack mapping display voxels");
    }
    if (payload_owned_unlocked() && attachment_point_count_ > 0) {
      launch_pack_attachment_voxels(
          static_cast<const float*>(attachment_tool_points_.data()) + attachment_point_offset_ * 3,
          attachment_point_count_, tool_position(),
          tool_quaternion(),
          static_cast<const float*>(world_from_robot_device_.data()), view_.voxel_size,
          mapped_display_count, static_cast<float*>(display_voxels_.data()),
          static_cast<std::uint8_t*>(display_rgba_.data()), display_semantics_.data(),
          static_cast<std::uint8_t*>(display_instances_.data()), stream_);
      display_count_ += attachment_point_count_;
      check_cuda(cudaGetLastError(), "pack held payload display voxels");
    }
    if (esdf_ready_) pack_slice_unlocked(slice_axis_, slice_index_, slice_range_);
    if (payload_owned_unlocked()) {
      check_cuda(
          cudaMemcpyAsync(&attached_detection_count_host_, attached_detection_count_.data(),
                          sizeof(attached_detection_count_host_), cudaMemcpyDeviceToHost, stream_),
          "download attached detection count");
    } else {
      attached_detection_count_host_ = 0;
    }
    check_cuda(cudaEventRecord(end_event_, stream_), "record mapping end");
    check_cuda(cudaEventSynchronize(end_event_), "wait for mapping update");
    ++tsdf_generation_;
    float total_ms = 0.0F;
    float tsdf_ms = 0.0F;
    float input_pack_ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&total_ms, start_event_, end_event_), "measure mapping update");
    check_cuda(cudaEventElapsedTime(&tsdf_ms, tsdf_start_event_, tsdf_end_event_), "measure TSDF");
    check_cuda(cudaEventElapsedTime(&input_pack_ms, start_event_, tsdf_start_event_),
               "measure mapping input pack");
    ++frame_count_;

    MappingStats result;
    result.frame = frame_count_;
    result.occupied_voxels = mapped_display_count;
    result.required_voxels = required;
    result.truncated = required > maximum_display_voxels_;
    result.total_ms = total_ms;
    result.tsdf_ms = tsdf_ms;
    result.esdf_ms = esdf_ms;
    result.input_pack_ms = input_pack_ms;
    result.planning_buffer_in_esdf_graph = true;
    result.esdf_updated = compute_esdf;
    result.usb_read_to_planning_esdf_ms = usb_read_to_planning_esdf_ms;
    result.inference_to_mapping_ms = inference_to_mapping_ms;
    result.mapping_to_planning_esdf_ms = mapping_to_planning_esdf_ms;
    result.planning_esdf_ready_ns = planning_esdf_ready_ns;
    result.buffers = buffers_unlocked();
    return result;
  }

  void set_display(int mode, int probability_class) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (mode < 0 || mode > 5 || probability_class < 0 || probability_class > 3)
      throw std::invalid_argument("Invalid TSDF display mode or probability class");
    if (mapped_display_count_ > 0) {
      launch_pack_mapping_voxels(
          static_cast<const float*>(centers_.data()),
          static_cast<const std::int32_t*>(pool_indices_.data()), mapped_display_count_, view_,
          static_cast<const std::int32_t*>(instance_slot_track_ids_.data()),
          mode, probability_class, static_cast<float*>(display_voxels_.data()),
          static_cast<std::uint8_t*>(display_rgba_.data()), display_semantics_.data(),
          static_cast<std::uint8_t*>(display_instances_.data()), stream_);
      check_cuda(cudaGetLastError(), "recolor TSDF display");
      check_cuda(cudaStreamSynchronize(stream_), "finish TSDF display update");
    }
  }

  TensorSet set_slice(int axis, int slice_index, float distance_range) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (axis < 0 || axis > 2) throw std::invalid_argument("slice axis must be 0, 1, or 2");
    if (!(distance_range > 0.0F) || !std::isfinite(distance_range)) {
      throw std::invalid_argument("slice distance range must be finite and positive");
    }
    slice_axis_ = axis;
    slice_index_ = std::max(0, std::min(view_.esdf_shape[axis] - 1, slice_index));
    slice_range_ = distance_range;
    if (esdf_ready_) {
      pack_slice_unlocked(slice_axis_, slice_index_, slice_range_);
      check_cuda(cudaStreamSynchronize(stream_), "wait for ESDF slice");
    }
    return buffers_unlocked();
  }

  void load_static_seed(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_mapper(scenefields_mapper_load_static_seed(mapper_.get(), path.c_str(),
                                                reinterpret_cast<std::uint64_t>(stream_)),
                 "load static TSDF seed");
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (attachment_state_ == AttachmentState::ATTACHED && motion_ != nullptr) {
      motion_->detach_payload();
    }
    clear_attachment_state_unlocked();
    check_mapper(scenefields_mapper_reset(mapper_.get(), reinterpret_cast<std::uint64_t>(stream_)),
                 "reset mapper");
    reset_instance_registry_unlocked();
    check_cuda(cudaStreamSynchronize(stream_), "wait for mapper reset");
    display_count_ = 0;
    slice_count_ = 0;
    frame_count_ = 0;
    esdf_ready_ = false;
  }

  void set_tsdf_runtime_parameters(float decay_factor, float minimum_tsdf_weight) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_mapper(
        scenefields_mapper_set_tsdf_runtime_parameters(mapper_.get(), decay_factor, minimum_tsdf_weight),
        "set TSDF runtime parameters");
  }

  TensorSet cuda_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return buffers_unlocked();
  }

  std::uintptr_t cuda_stream() const { return reinterpret_cast<std::uintptr_t>(stream_); }

  std::array<float, 4> voxel_semantics(int index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index < 0 || index >= display_count_) {
      throw std::out_of_range("mapping voxel index is out of range");
    }
    std::array<__half, 4> values{};
    check_cuda(
        cudaMemcpy(values.data(), static_cast<const __half*>(display_semantics_.data()) + index * 4,
                   sizeof(values), cudaMemcpyDeviceToHost),
        "download selected voxel semantics");
    return {__half2float(values[0]), __half2float(values[1]), __half2float(values[2]),
            __half2float(values[3])};
  }

  SelectedInstance selected_instance_points(std::array<float, 3> world_position, int maximum_points,
                                            float maximum_distance) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (float coordinate : world_position) {
      if (!std::isfinite(coordinate))
        throw std::invalid_argument("selection world position must be finite");
    }
    if (display_count_ <= 0)
      throw std::invalid_argument("no mapped voxels available for selection");
    if (maximum_points <= 0) {
      throw std::invalid_argument("maximum instance points must be positive");
    }
    if (maximum_distance < 0.0F || !std::isfinite(maximum_distance)) {
      throw std::invalid_argument(
          "maximum instance selection distance must be finite and non-negative");
    }
    if (selected_instance_point_capacity_ < maximum_points) {
      selected_instance_points_.allocate(static_cast<std::size_t>(maximum_points) * 3 *
                                         sizeof(float));
      selected_instance_sources_.allocate(static_cast<std::size_t>(maximum_points) * 2 *
                                          sizeof(std::int32_t));
      selected_instance_point_capacity_ = maximum_points;
    }

    check_cuda(
        cudaMemsetAsync(selected_instance_match_count_.data(), 0, sizeof(std::int32_t), stream_),
        "clear selected instance count");
    check_cuda(
        cudaMemsetAsync(selected_instance_total_count_.data(), 0, sizeof(std::int32_t), stream_),
        "clear selected instance total count");
    check_cuda(cudaMemsetAsync(selected_instance_semantic_sums_.data(), 0,
                               kSemanticClasses * sizeof(float), stream_),
               "clear selected instance semantic sums");
    check_cuda(
        cudaMemsetAsync(selected_instance_candidate_.data(), 0xff, sizeof(std::uint64_t), stream_),
        "clear nearest instance candidate");
    launch_find_nearest_object_voxel(
        static_cast<const float*>(display_voxels_.data()),
        static_cast<const std::uint8_t*>(display_instances_.data()), display_semantics_.data(),
        make_float3(world_position[0], world_position[1], world_position[2]), display_count_,
        maximum_distance, static_cast<std::uint64_t*>(selected_instance_candidate_.data()),
        stream_);
    check_cuda(cudaGetLastError(), "find nearest object voxel");
    launch_count_selected_instance_voxels(
        static_cast<const std::uint8_t*>(display_instances_.data()), display_semantics_.data(),
        static_cast<const std::int32_t*>(instance_slot_track_ids_.data()),
        static_cast<const std::uint64_t*>(selected_instance_candidate_.data()), display_count_,
        static_cast<std::int32_t*>(selected_instance_total_count_.data()),
        static_cast<std::int32_t*>(selected_instance_match_count_.data()),
        static_cast<float*>(selected_instance_semantic_sums_.data()),
        static_cast<std::uint8_t*>(selected_instance_slot_.data()),
        static_cast<std::int32_t*>(selected_instance_track_id_.data()), stream_);
    check_cuda(cudaGetLastError(), "count selected instance voxels");

    std::int32_t total_count = 0;
    std::int32_t foreground_count = 0;
    std::int32_t track_id = -1;
    std::uint8_t instance_slot = 0;
    std::uint64_t selected_candidate = ~std::uint64_t{0};
    std::array<float, kSemanticClasses> semantic_sums{};
    check_cuda(cudaMemcpyAsync(&foreground_count, selected_instance_match_count_.data(),
                               sizeof(foreground_count), cudaMemcpyDeviceToHost, stream_),
               "download selected instance count");
    check_cuda(cudaMemcpyAsync(&total_count, selected_instance_total_count_.data(),
                               sizeof(total_count), cudaMemcpyDeviceToHost, stream_),
               "download selected instance total count");
    check_cuda(cudaMemcpyAsync(&track_id, selected_instance_track_id_.data(), sizeof(track_id),
                               cudaMemcpyDeviceToHost, stream_),
               "download selected instance track ID");
    check_cuda(cudaMemcpyAsync(&instance_slot, selected_instance_slot_.data(),
                               sizeof(instance_slot), cudaMemcpyDeviceToHost, stream_),
               "download selected instance slot");
    check_cuda(cudaMemcpyAsync(&selected_candidate, selected_instance_candidate_.data(),
                               sizeof(selected_candidate), cudaMemcpyDeviceToHost, stream_),
               "download nearest instance candidate");
    check_cuda(cudaMemcpyAsync(semantic_sums.data(), selected_instance_semantic_sums_.data(),
                               sizeof(semantic_sums), cudaMemcpyDeviceToHost, stream_),
               "download selected instance semantic sums");
    check_cuda(cudaStreamSynchronize(stream_), "wait for selected instance metadata");
    if (instance_slot == 0 || track_id < 0 || total_count <= 0) {
      throw std::invalid_argument("no mapped object is within the selection radius");
    }
    if (foreground_count <= 0) {
      throw std::invalid_argument("selected instance has no foreground-semantic voxels");
    }

    // The click chooses an instance, not a renderer-capped geometry buffer.
    // Sample its observed TSDF zero crossings in the complete sparse map.
    SceneFieldsMapperSemanticFilter object_filter{};
    object_filter.target_class = semantic_sums[3] > semantic_sums[2] ? 3 : 2;
    object_filter.require_argmax = 1;
    check_mapper(scenefields_mapper_extract_occupied_points(
                     mapper_.get(), selected_instance_points_.address(),
                     selected_instance_sources_.address(),
                     selected_instance_sample_count_.address(), maximum_points, instance_slot, 0,
                     &object_filter, 0, reinterpret_cast<std::uint64_t>(stream_)),
                 "sample selected instance surface");
    std::int32_t sampled_count = 0;
    check_cuda(cudaMemcpyAsync(&sampled_count, selected_instance_sample_count_.data(),
                               sizeof(sampled_count), cudaMemcpyDeviceToHost, stream_),
               "download surface sample count");
    check_cuda(cudaStreamSynchronize(stream_), "wait for surface sample count");
    if (sampled_count <= 0)
      throw std::invalid_argument("selected instance has no observed TSDF surface crossings");

    SelectedInstance result;
    const std::uint32_t distance_bits = static_cast<std::uint32_t>(selected_candidate >> 32U);
    float selection_distance_squared = 0.0F;
    std::memcpy(&selection_distance_squared, &distance_bits, sizeof(float));
    const float selection_distance = std::sqrt(selection_distance_squared);
    result.selection_distance_m = selection_distance;
    result.instance_slot = instance_slot;
    result.track_id = track_id;
    result.total_voxels = total_count;
    result.foreground_voxels = foreground_count;
    result.sampled_points = sampled_count;
    result.semantic_probabilities = {
        semantic_sums[0] / foreground_count, semantic_sums[1] / foreground_count,
        semantic_sums[2] / foreground_count, semantic_sums[3] / foreground_count};
    result.points =
        buffer_descriptor(selected_instance_points_.address(), {sampled_count, 3}, "float32",
                          static_cast<std::size_t>(sampled_count) * 3 * sizeof(float));
    return result;
  }

  MotionConfig configure_motion(const std::string& artifact_directory,
                                const std::array<float, 16>& world_from_robot, int maximum_grasps) {
    std::lock_guard<std::mutex> lock(mutex_);
    validate_rigid_transform(world_from_robot, "world_from_robot");
    if (maximum_grasps <= 0) {
      throw std::invalid_argument("maximum_grasps must be positive");
    }
    if (attachment_state_ == AttachmentState::ATTACHED && motion_ != nullptr) {
      motion_->detach_payload();
    }
    clear_attachment_state_unlocked();
    world_from_robot_ = world_from_robot;
    robot_from_world_ = rigid_inverse(world_from_robot);
    check_cuda(cudaMemcpyAsync(world_from_robot_device_.data(), world_from_robot_.data(),
                               world_from_robot_device_.bytes(), cudaMemcpyHostToDevice, stream_),
               "upload world-from-robot transform");
    std::array<float, 16> world_from_grid{
        1.0F, 0.0F, 0.0F, view_.origin[0], 0.0F, 1.0F, 0.0F, view_.origin[1],
        0.0F, 0.0F, 1.0F, view_.origin[2], 0.0F, 0.0F, 0.0F, 1.0F};
    const auto robot_from_grid = multiply_transform(robot_from_world_, world_from_grid);
    curobo::robot::Pose grid_pose;
    grid_pose.position = {robot_from_grid[3], robot_from_grid[7], robot_from_grid[11]};
    grid_pose.quaternion = quaternion_wxyz(robot_from_grid.data());
    motion_.reset();
    planning_scene_->update_obstacle_pose(planning_grid_, grid_pose);
    planning_scene_->update_obstacle_pose(planning_other_objects_grid_, grid_pose);
    motion_ = std::make_unique<MotionRuntime>(artifact_directory, planning_scene_.get(),
                                              maximum_grasps, stream_);
    const int attachment_sphere_capacity = motion_->attachment_sphere_capacity();
    if (attachment_sphere_capacity != kAttachmentSphereCount) {
      throw std::runtime_error("motion artifact must reserve exactly 32 attached_object spheres");
    }
    const auto& info = motion_->info();
    MotionConfig result;
    result.joint_count = info.joint_count;
    result.trajectory_steps = info.trajectory_steps;
    result.phase_count = info.phase_count;
    result.maximum_grasps = info.maximum_grasps;
    result.attachment_sphere_capacity = attachment_sphere_capacity;
    result.world_from_robot = world_from_robot;
    result.default_joint_position = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(motion_->default_joint_position()), {info.joint_count},
        "float32", static_cast<std::size_t>(info.joint_count) * sizeof(float));
    return result;
  }

  GraspPlan plan_grasp(std::uintptr_t grasp_transforms, int grasp_count,
                       const std::array<float, 16>& world_from_source,
                       std::uintptr_t current_joint_position, float approach_offset,
                       float lift_offset, bool lift_in_robot_z, bool double_pass_constrained_phases,
                       int selected_instance_slot, int selected_track_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr) {
      throw std::logic_error("configure_motion must be called first");
    }
    if (!esdf_ready_) {
      throw std::logic_error("grasp planning requires a current ESDF");
    }
    if (grasp_transforms == 0) {
      throw std::invalid_argument("grasp transform CUDA pointer is null");
    }
    validate_rigid_transform(world_from_source, "world_from_source");
    attachment_point_offset_ = attachment_voxel_count_ = 0;
    attachment_evidence_source_ = "none";
    attachment_gathered_point_count_ = 0;
    if (selected_instance_slot <= 0 || selected_instance_slot >= kInstanceSlotCount ||
        selected_track_id < 0) {
      throw std::invalid_argument("grasp collision checking requires a valid selected instance");
    }
    if (mapper_) {
      int current_track_id = -1;
      check_cuda(cudaMemcpyAsync(&current_track_id,
                                 static_cast<const int*>(instance_slot_track_ids_.data()) +
                                     selected_instance_slot,
                                 sizeof(current_track_id), cudaMemcpyDeviceToHost, stream_),
                 "check selected instance ownership");
      check_cuda(cudaStreamSynchronize(stream_), "wait for selected instance ownership");
      if (current_track_id != selected_track_id)
        throw std::invalid_argument("selected instance changed; select the object again");
    }
    const auto robot_from_source = multiply_transform(robot_from_world_, world_from_source);
    GraspMotionOptions options;
    options.approach_offset = approach_offset;
    options.lift_offset = lift_offset;
    options.lift_in_robot_z = lift_in_robot_z;
    options.double_pass_constrained_phases = double_pass_constrained_phases;
    options.objects_only_finger_collision = true;
    float contact_esdf_stream_ms = 0.F, full_esdf_stream_ms = 0.F, esdf_build_wall_ms = 0.F;
    if (mapper_) {
    const auto esdf_started_ns = monotonic_time_ns();
    check_cuda(cudaEventRecord(start_event_, stream_), "record grasp ESDF start");
    // Contact links see only other objects. Keep all fields on the same frozen
    // TSDF snapshot; a zero-site field is valid and means no other objects.
    SceneFieldsMapperSemanticFilter object_filter{};
    object_filter.target_class = 2;
    object_filter.require_argmax = 1;
    object_filter.exclude_instance_slot = selected_instance_slot;
    check_mapper(counted_esdf(
                     mapper_.get(), planning_other_objects_esdf_address_, &object_filter,
                     reinterpret_cast<std::uint64_t>(stream_)),
                 "build other-objects fingertip ESDF");
    check_cuda(cudaEventRecord(tsdf_start_event_, stream_), "record contact ESDF end");
    // Full last: the mapper's own ESDF view/slice also remains full.
    SceneFieldsMapperSemanticFilter full_filter{};
    full_filter.target_class = 1;
    full_filter.require_argmax = 1;
    full_filter.exclude = 1;
    esdf_ready_ = false;
    check_mapper(
        counted_esdf(mapper_.get(), planning_esdf_address_, &full_filter,
                                            reinterpret_cast<std::uint64_t>(stream_)),
        "build full planning ESDF");
    check_cuda(cudaEventRecord(esdf_end_event_, stream_), "record full grasp ESDF end");
    check_cuda(cudaStreamSynchronize(stream_), "wait for grasp planning ESDFs");
    esdf_build_wall_ms = (monotonic_time_ns() - esdf_started_ns) / 1.e6F;
    check_cuda(cudaEventElapsedTime(&contact_esdf_stream_ms, start_event_, tsdf_start_event_),
               "time contact ESDF stream interval");
    check_cuda(cudaEventElapsedTime(&full_esdf_stream_ms, tsdf_start_event_, esdf_end_event_),
               "time full ESDF stream interval");
    esdf_ready_ = true;
    }
    const auto result = motion_->plan_grasp(
        reinterpret_cast<const float*>(grasp_transforms), grasp_count,
        reinterpret_cast<const float*>(current_joint_position), robot_from_source, options);
    cache_task_plan(result.trajectory_positions, result.trajectory_velocities,
                    result.trajectory_accelerations, 3, result.trajectory_dt, result.status == 0);
    const auto& info = motion_->info();
    TensorSet buffers;
    buffers["trajectory_positions"] =
        buffer_descriptor(reinterpret_cast<std::uintptr_t>(result.trajectory_positions),
                          {info.phase_count, info.trajectory_steps, info.joint_count}, "float32",
                          static_cast<std::size_t>(info.phase_count) * info.trajectory_steps *
                              info.joint_count * sizeof(float));
    buffers["default_joint_position"] = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(result.default_joint_position), {info.joint_count},
        "float32", static_cast<std::size_t>(info.joint_count) * sizeof(float));
    GraspPlan output;
    output.status = result.status;
    output.goalset_index = result.goalset_index;
    output.other_objects_esdf_stream_ms = contact_esdf_stream_ms;
    output.full_esdf_stream_ms = full_esdf_stream_ms;
    output.esdf_build_wall_ms = esdf_build_wall_ms;
    output.phase_success = result.phase_success;
    output.trajectory_dt = result.trajectory_dt;
    output.used_rrt = result.used_rrt;
    output.rrt_iterations = result.rrt_iterations;
    output.elapsed_ms = result.elapsed_ms;
    output.buffers = std::move(buffers);
    return output;
  }

  SimplePlan plan_home(std::uintptr_t current_joint_position) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr) {
      throw std::logic_error("configure_motion must be called first");
    }
    if (!esdf_ready_) {
      throw std::logic_error("home planning requires a current ESDF");
    }
    const auto result = motion_->plan_home(reinterpret_cast<const float*>(current_joint_position));
    cache_task_plan(result.trajectory_positions, result.trajectory_velocities,
                    result.trajectory_accelerations, 1, {result.trajectory_dt, 0, 0},
                    result.success);
    const auto& info = motion_->info();
    TensorSet buffers;
    buffers["trajectory_positions"] = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(result.trajectory_positions),
        {info.trajectory_steps, info.joint_count}, "float32",
        static_cast<std::size_t>(info.trajectory_steps) * info.joint_count * sizeof(float));
    buffers["default_joint_position"] = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(result.default_joint_position), {info.joint_count},
        "float32", static_cast<std::size_t>(info.joint_count) * sizeof(float));
    SimplePlan output;
    output.success = result.success;
    output.cost = result.cost;
    output.collision_cost = result.collision_cost;
    output.trajectory_dt = result.trajectory_dt;
    output.used_rrt = result.used_rrt;
    output.rrt_iterations = result.rrt_iterations;
    output.elapsed_ms = result.elapsed_ms;
    output.buffers = std::move(buffers);
    return output;
  }

  void set_current_joint_position(std::uintptr_t joint_position) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr) {
      throw std::logic_error("configure_motion must be called first");
    }
    if (joint_position == 0) {
      throw std::invalid_argument("current joint position CUDA pointer is null");
    }
    motion_->set_current_joint_position(reinterpret_cast<const float*>(joint_position));
  }

  AttachmentStatus prepare_attachment(std::uintptr_t world_points, int point_count,
                                      int instance_slot, int track_id,
                                      std::uintptr_t source_from_grasp,
                                      const std::array<float, 16>& world_from_source) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (attachment_state_ == AttachmentState::ATTACHED && motion_) motion_->detach_payload();
    if (world_points == 0 || source_from_grasp == 0 || point_count <= 0 ||
        point_count > kMaximumAttachmentPoints || instance_slot <= 0 ||
        instance_slot >= kInstanceSlotCount || track_id < 0) {
      throw std::invalid_argument("invalid selected instance attachment input");
    }
    validate_rigid_transform(world_from_source, "world_from_source");
    attachment_sphere_count_ = kAttachmentSphereCount;
    check_cuda(cudaMemcpyAsync(world_from_source_.data(), world_from_source.data(),
                               world_from_source_.bytes(), cudaMemcpyHostToDevice, stream_),
               "upload attachment source transform");
    launch_compose_attachment_transform(static_cast<const float*>(world_from_source_.data()),
                                        reinterpret_cast<const float*>(source_from_grasp),
                                        static_cast<float*>(world_from_tool_at_grasp_.data()),
                                        stream_);
    launch_prepare_attachment_points(reinterpret_cast<const float*>(world_points), point_count,
                                     static_cast<const float*>(world_from_tool_at_grasp_.data()),
                                     static_cast<float*>(attachment_tool_points_.data()),
                                     static_cast<float*>(attachment_aabb_.data()), stream_);
    launch_attachment_voxel_rotation(static_cast<const float*>(world_from_tool_at_grasp_.data()),
        nullptr, static_cast<float*>(attachment_voxel_rotation_.data()), stream_);
    fit_attachment_clusters_unlocked(static_cast<const float*>(attachment_tool_points_.data()),
                                      point_count, kAttachmentSpherePadding);
    attachment_point_count_ = point_count;
    attachment_instance_slot_ = instance_slot;
    attachment_track_id_ = track_id;
    attachment_state_ = AttachmentState::PREPARED;
    return attachment_status_unlocked();
  }

  AttachmentStatus attach_geometry(const std::vector<TensorSet>& views, int minimum_points) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (minimum_points < 1) throw std::invalid_argument("minimum points must be positive");
    if (views.size() != static_cast<std::size_t>(camera_count_))
      throw std::invalid_argument("One measured FK geometry snapshot is required per camera");
    if (attachment_state_ != AttachmentState::PREPARED) return attachment_status_unlocked();
    attachment_evidence_source_ = "none";
    attachment_voxel_count_ = 0;
    const auto& geometry = views.front();
    auto pointer = [&](const char* key, std::size_t elements) {
      const auto result = descriptor_pointer(geometry, key, "float32");
      if (geometry.at(key).bytes != elements * sizeof(float))
        throw std::invalid_argument(std::string("Invalid attachment geometry extent: ") + key);
      return reinterpret_cast<const float*>(result);
    };
    // Seed from measured FK, never from the pregrasp object or a stale target.
    const auto* tips = pointer("fingertip_points", 6);
    const auto* ids =
        reinterpret_cast<const int*>(descriptor_pointer(geometry, "fingertip_links", "int32"));
    const auto* positions =
        reinterpret_cast<const float*>(descriptor_pointer(geometry, "link_positions", "float32"));
    const auto* rotations =
        reinterpret_cast<const float*>(descriptor_pointer(geometry, "link_quaternions", "float32"));
    launch_attachment_tip_seeds(tips, ids, positions, rotations, pointer("tool_position", 3),
                                pointer("tool_quaternion", 4),
                                static_cast<float*>(attachment_tool_points_.data()),
                                static_cast<float*>(attachment_seed_bounds_.data()),
                                static_cast<float*>(attachment_aabb_.data()),
                                static_cast<int*>(attachment_gather_count_.data()), stream_);
    check_cuda(cudaMemsetAsync(attachment_selected_voxels_.data(), 0,
                               attachment_selected_voxels_.bytes(), stream_),
               "clear voxel attachment selection");
    int count = 2;
    for (int iteration = 0; iteration < 32 && mapped_display_count_ > 0; ++iteration) {
      const int previous = count;
      launch_gather_attachment_neighbors(
          static_cast<const float*>(display_voxels_.data()), display_semantics_.data(),
          mapped_display_count_, pointer("tool_position", 3), pointer("tool_quaternion", 4),
          static_cast<const float*>(world_from_robot_device_.data()),
          static_cast<const float*>(attachment_seed_bounds_.data()), count,
          iteration == 0 ? .03F : .01F, kMaximumAttachmentPoints,
          static_cast<float*>(attachment_tool_points_.data()),
          static_cast<float*>(attachment_aabb_.data()),
          static_cast<int*>(attachment_gather_count_.data()),
          static_cast<std::uint8_t*>(attachment_selected_voxels_.data()), .10F, stream_);
      check_cuda(cudaMemcpyAsync(&count, attachment_gather_count_.data(), sizeof(int),
                                 cudaMemcpyDeviceToHost, stream_),
                 "voxel attachment count");
      check_cuda(cudaStreamSynchronize(stream_), "voxel attachment frontier");
      if (count == previous || count >= kMaximumAttachmentPoints) break;
    }
    // Empty maps skip the frontier synchronization. Finish the seed read before
    // returning so callers may safely release their geometry snapshot lease.
    if (mapped_display_count_ == 0)
      check_cuda(cudaStreamSynchronize(stream_), "empty voxel attachment seed");
    attachment_voxel_count_ = std::max(0, count - 2);
    attachment_gathered_point_count_ = attachment_voxel_count_;
    attachment_point_count_ = std::max(0, std::min(count, kMaximumAttachmentPoints) - 2);
    attachment_point_offset_ = 2;  // Synthetic seeds are not object geometry.
    if (attachment_voxel_count_ >= minimum_points) attachment_evidence_source_ = "voxels";
    if (attachment_gathered_point_count_ < minimum_points) return attachment_status_unlocked();
    if (count > kMaximumAttachmentPoints)
      throw std::runtime_error("Held object exceeds the Cluster attachment point capacity");
    launch_attachment_voxel_rotation(static_cast<const float*>(world_from_robot_device_.data()),
        pointer("tool_quaternion", 4), static_cast<float*>(attachment_voxel_rotation_.data()), stream_);
    fit_attachment_clusters_unlocked(static_cast<const float*>(attachment_tool_points_.data()) + 6,
        attachment_point_count_, kAttachmentSpherePadding + kHeldAttachmentRadiusMargin);
    if (motion_) motion_->attach_payload(attachment_spheres_host_);
    attachment_state_ = AttachmentState::ATTACHED;
    return attachment_status_unlocked();
  }

  AttachmentStatus set_attachment_spheres(const std::vector<std::array<float, 4>>& spheres) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr) throw std::logic_error("configure_motion must be called first");
    if (spheres.empty() || spheres.size() > kAttachmentSphereCount)
      throw std::invalid_argument("expected 1..32 tool-frame spheres");
    for (const auto& sphere : spheres) {
      for (float v : sphere)
        if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sphere");
      if (sphere[3] <= 0) throw std::invalid_argument("sphere radius must be positive");
    }
    motion_->attach_payload(spheres);
    attachment_spheres_host_ = spheres;
    check_cuda(cudaMemcpyAsync(attachment_spheres_.data(), spheres.data(),
                               spheres.size() * 4 * sizeof(float), cudaMemcpyHostToDevice, stream_),
               "upload attached spheres");
    check_cuda(cudaStreamSynchronize(stream_), "attached sphere upload");
    attachment_sphere_count_ = static_cast<int>(spheres.size());
    attachment_point_count_ = 0;
    attachment_state_ = AttachmentState::ATTACHED;
    return attachment_status_unlocked();
  }

  AttachmentStatus release_attachment() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (attachment_state_ == AttachmentState::ATTACHED && motion_ != nullptr) {
      motion_->detach_payload();
    }
    clear_attachment_state_unlocked();
    return attachment_status_unlocked();
  }

  AttachmentStatus attachment_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return attachment_status_unlocked();
  }

  // Offline export: raycast the actual sparse TSDF and return owned CPU arrays.

  void enable_task_observations(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    task_observations_enabled_ = enabled;
    task_observation_ns_ = 0;
  }

  TaskObservation task_observations() {
    std::lock_guard<std::mutex> lock(mutex_);
    TaskObservation result;
    std::vector<Instance> instances;
    if (task_observation_ns_ > 0) {
      std::array<float, 256 * 8> bounds;
      std::array<int, 256> ids;
      check_cuda(cudaMemcpyAsync(bounds.data(), task_bounds_.data(), sizeof(bounds),
                                 cudaMemcpyDeviceToHost, stream_),
                 "task bounds");
      check_cuda(cudaMemcpyAsync(ids.data(), instance_slot_track_ids_.data(), sizeof(ids),
                                 cudaMemcpyDeviceToHost, stream_),
                 "task IDs");
      check_cuda(cudaStreamSynchronize(stream_), "task observations");
      for (int i = 1; i < 256; ++i) {
        const float* b = bounds.data() + i * 8;
        if (ids[i] < 0 || b[6] + b[7] < 100) continue;
        Instance item;
        item.track_id = ids[i];
        item.slot = i;
        item.class_id = b[7] > b[6] ? 1 : 0;
        std::copy(b, b + 6, item.bounds.begin());
        instances.push_back(item);
      }
    }
    result.timestamp_ns = task_observation_ns_;
    result.instances = instances;
    return result;
  }

  DeviceTensor set_measured_joints(const std::vector<float>& joints) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (joints.size() != static_cast<std::size_t>(motion_ ? motion_->info().joint_count : 7))
      throw std::invalid_argument("measured joint count mismatch");
    for (float q : joints)
      if (!std::isfinite(q)) throw std::invalid_argument("nonfinite joint");
    if (measured_joints_.bytes() != joints.size() * sizeof(float))
      measured_joints_.allocate(joints.size() * sizeof(float));
    check_cuda(cudaMemcpyAsync(measured_joints_.data(), joints.data(), measured_joints_.bytes(),
                               cudaMemcpyHostToDevice, stream_),
               "upload feedback");
    if (motion_) motion_->set_current_joint_position(static_cast<const float*>(measured_joints_.data()));
    check_cuda(cudaStreamSynchronize(stream_), "update feedback FK");
    return buffer_descriptor(reinterpret_cast<std::uintptr_t>(motion_ ? motion_->current_joint_position() : measured_joints_.data()),
                             {static_cast<std::int64_t>(joints.size())}, "float32",
                             joints.size() * sizeof(float));
  }

  void set_execution_speed_scale(float scale, float grasp_insertion_scale) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_) throw std::logic_error("configure motion first");
    motion_->set_execution_speed_scale(scale, grasp_insertion_scale);
  }

  std::array<float, 16> tool_pose() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!tool_position() || !tool_quaternion()) throw std::logic_error("No observed tool pose");
    std::array<float, 3> p;
    std::array<float, 4> q;
    check_cuda(cudaMemcpyAsync(p.data(), tool_position(), sizeof(p),
                               cudaMemcpyDeviceToHost, stream_),
               "tool position");
    check_cuda(cudaMemcpyAsync(q.data(), tool_quaternion(), sizeof(q),
                               cudaMemcpyDeviceToHost, stream_),
               "tool orientation");
    check_cuda(cudaStreamSynchronize(stream_), "tool pose");
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const std::array<float, 16> robot_from_tool{1 - 2 * (y * y + z * z),
                                                2 * (x * y - z * w),
                                                2 * (x * z + y * w),
                                                p[0],
                                                2 * (x * y + z * w),
                                                1 - 2 * (x * x + z * z),
                                                2 * (y * z - x * w),
                                                p[1],
                                                2 * (x * z - y * w),
                                                2 * (y * z + x * w),
                                                1 - 2 * (x * x + y * y),
                                                p[2],
                                                0,
                                                0,
                                                0,
                                                1};
    return multiply_transform(world_from_robot_, robot_from_tool);
  }

  DeviceTensor task_preview() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !task_plan_success_ || motion_->info().joint_count != 7)
      throw std::invalid_argument("task preview requires a successful YAM plan");
    const int rows = task_plan_phases_ * motion_->info().trajectory_steps;
    const auto bytes = static_cast<std::size_t>(rows) * 7 * sizeof(float);
    if (grasp_preview_joints_.bytes() != bytes) grasp_preview_joints_.allocate(bytes);
    launch_task_preview(task_plan_buffers_[0], motion_->current_joint_position(),
                        static_cast<float*>(grasp_preview_joints_.data()), rows, stream_);
    return buffer_descriptor(grasp_preview_joints_.address(), {rows, 7}, "float32", bytes);
  }

  DeviceTensor preview_task_joint_position(int sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !task_plan_success_ || sample < 0 ||
        sample >= task_plan_phases_ * motion_->info().trajectory_steps) {
      throw std::invalid_argument("invalid YAM task preview request");
    }
    const int joints = motion_->info().joint_count;
    const auto bytes = static_cast<std::size_t>(joints) * sizeof(float);
    if (task_preview_joints_.bytes() != bytes) task_preview_joints_.allocate(bytes);
    check_cuda(cudaMemcpyAsync(task_preview_joints_.data(), task_plan_buffers_[0] + sample * joints,
                               bytes, cudaMemcpyDeviceToDevice, stream_),
               "copy task preview");
    if (joints == 7)
      check_cuda(cudaMemcpyAsync(static_cast<float*>(task_preview_joints_.data()) + 6,
                                 motion_->current_joint_position() + 6, sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream_),
                 "preview gripper hold");
    check_cuda(cudaStreamSynchronize(stream_), "finish task preview");
    return buffer_descriptor(task_preview_joints_.address(), {1, joints}, "float32", bytes);
  }

  SceneConfig config() const {
    SceneConfig result;
    result.camera_count = camera_count_;
    result.image_shape = {image_height_, image_width_};
    result.volume_dimensions = {view_.grid_shape[2] * view_.voxel_size,
                                view_.grid_shape[1] * view_.voxel_size,
                                view_.grid_shape[0] * view_.voxel_size};
    result.origin = {view_.origin[0], view_.origin[1], view_.origin[2]};
    result.voxel_size = view_.voxel_size;
    result.esdf_shape = {view_.esdf_shape[0], view_.esdf_shape[1], view_.esdf_shape[2]};
    result.esdf_voxel_size = view_.esdf_voxel_size;
    result.semantic_classes = {"environment", "robot", "object", "reserved"};
    result.instance_grid_size = view_.instance_grid_size;
    result.planning_excludes_class = "robot";
    result.minimum_tsdf_weight = mapper_config_float(mapper_.get(), "minimum_tsdf_weight");
    result.decay_factor = mapper_config_float(mapper_.get(), "decay_factor");
    result.frustum_decay_factor = mapper_config_float(mapper_.get(), "frustum_decay_factor");
    result.accumulator_w_max = mapper_config_float(mapper_.get(), "accumulator_w_max");
    return result;
  }
  GraspPreview grasp_preview(float open_position, float closed_position, float close_duration) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !task_plan_success_ || task_plan_phases_ != 3 ||
        motion_->info().joint_count != 7 || motion_->info().trajectory_steps < 2 ||
        !std::isfinite(open_position) || !std::isfinite(closed_position) ||
        !std::isfinite(close_duration) || close_duration <= 0)
      throw std::invalid_argument("grasp preview requires a successful three-phase YAM plan");
    const int steps = motion_->info().trajectory_steps;
    const auto bytes = static_cast<std::size_t>(4 * steps * 7) * sizeof(float);
    if (grasp_preview_joints_.bytes() != bytes) grasp_preview_joints_.allocate(bytes);
    launch_grasp_preview(task_plan_buffers_[0], static_cast<float*>(grasp_preview_joints_.data()),
                         steps, open_position, closed_position, stream_);
    check_cuda(cudaGetLastError(), "prepare open-close-retract preview");
    GraspPreview output;
    output.positions =
        buffer_descriptor(grasp_preview_joints_.address(), {4 * steps, 7}, "float32", bytes);
    output.phase_dt = std::vector<float>{task_plan_dt_[0], task_plan_dt_[1],
                                         close_duration / (steps - 1), task_plan_dt_[2]};
    return output;
  }
  HostTensors render_color(HostView<float> intrinsics, HostView<float> world, int height,
                           int width) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (height <= 0 || width <= 0 || height > 4096 || width > 4096)
      throw std::invalid_argument("render dimensions must be in [1,4096]");
    if (intrinsics.ndim() != 2 || intrinsics.shape(0) != 3 || intrinsics.shape(1) != 3 ||
        world.ndim() != 2 || world.shape(0) != 4 || world.shape(1) != 4)
      throw std::invalid_argument("render needs 3x3 intrinsics and 4x4 world_from_camera");
    const float* k = intrinsics.data();
    const float* t = world.data();
    for (int i = 0; i < 9; ++i)
      if (!std::isfinite(k[i])) throw std::invalid_argument("nonfinite intrinsics");
    for (int i = 0; i < 16; ++i)
      if (!std::isfinite(t[i])) throw std::invalid_argument("nonfinite camera pose");
    if (k[0] <= 0 || k[4] <= 0) throw std::invalid_argument("focal lengths must be positive");
    const auto q = quaternion_wxyz(t);
    const std::array<float, 3> position{t[3], t[7], t[11]};
    const std::size_t count = static_cast<std::size_t>(height) * width;
    DeviceAllocation dk(9 * sizeof(float)), dp(3 * sizeof(float)), dq(4 * sizeof(float));
    DeviceAllocation points(count * 3 * sizeof(float)), normals(count * 3 * sizeof(float));
    DeviceAllocation color(count * 3), depth(count * sizeof(float)), mask(count);
    check_cuda(cudaMemcpyAsync(dk.data(), k, dk.bytes(), cudaMemcpyHostToDevice, stream_),
               "render intrinsics");
    check_cuda(
        cudaMemcpyAsync(dp.data(), position.data(), dp.bytes(), cudaMemcpyHostToDevice, stream_),
        "render position");
    check_cuda(cudaMemcpyAsync(dq.data(), q.data(), dq.bytes(), cudaMemcpyHostToDevice, stream_),
               "render orientation");
    check_mapper(scenefields_mapper_render_color(mapper_.get(), dk.address(), dp.address(), dq.address(),
                                            points.address(), normals.address(), color.address(),
                                            depth.address(), mask.address(), 1, height, width,
                                            reinterpret_cast<std::uint64_t>(stream_)),
                 "raycast TSDF color");
    HostTensors result;
    auto download = [&](const char* key, DeviceAllocation& buffer, const char* dtype,
                        std::vector<std::int64_t> shape) {
      HostTensor a{std::move(shape), dtype, std::vector<std::uint8_t>(buffer.bytes())};
      check_cuda(cudaMemcpyAsync(a.bytes.data(), buffer.data(), buffer.bytes(),
                                 cudaMemcpyDeviceToHost, stream_),
                 "download TSDF render");
      result[key] = std::move(a);
    };
    download("rgb", color, "uint8", {height, width, 3});
    download("depth_m", depth, "float32", {height, width});
    download("hit_mask", mask, "uint8", {height, width});
    download("points", points, "float32", {height, width, 3});
    download("normals", normals, "float32", {height, width, 3});
    check_cuda(cudaStreamSynchronize(stream_), "finish TSDF render");
    return result;
  }
  int mapper_block_size() const { return view_.block_size; }
  int mapped_voxel_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return mapped_display_count_;
  }
  GatherDebug download_gather_debug(bool include_raw_tsdf = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto descriptors = buffers_unlocked();
    if (include_raw_tsdf) {
      // Keep the exact extraction used by gather, without unrelated ESDF/slices.
      for (const char* key : {"esdf", "slice_voxels", "slice_rgba"}) descriptors.erase(key);
    }
    descriptors["attachment_points_tool"] = buffer_descriptor(
        attachment_tool_points_.address() + attachment_point_offset_ * 3 * sizeof(float),
        {attachment_point_count_, 3}, "float32", attachment_point_count_ * 3 * sizeof(float));
    if (attachment_point_offset_ == 2) {
      descriptors["attachment_tip_seeds_tool"] =
          buffer_descriptor(attachment_tool_points_.address(), {2, 3}, "float32", 6 * sizeof(float));
      descriptors["attachment_selected_voxels"] =
          buffer_descriptor(attachment_selected_voxels_.address(), {mapped_display_count_}, "uint8",
                            mapped_display_count_);
      descriptors["attachment_seed_bounds_tool"] =
          buffer_descriptor(attachment_seed_bounds_.address(), {6}, "float32", 6 * sizeof(float));
    }
    descriptors["attachment_bounds_tool"] =
        buffer_descriptor(attachment_aabb_.address(), {6}, "float32", 6 * sizeof(float));
    descriptors["attachment_spheres_tool"] =
        buffer_descriptor(attachment_spheres_.address(), {attachment_sphere_count_, 4}, "float32",
                          attachment_sphere_count_ * 4 * sizeof(float));
    GatherDebug out;
    for (const auto& [key, t] : descriptors) {
      auto& a = out.arrays[key];
      a.shape = t.shape;
      a.dtype = t.dtype;
      a.bytes.resize(t.bytes);
      if (t.bytes)
        check_cuda(
            cudaMemcpyAsync(a.bytes.data(), t.pointer, t.bytes, cudaMemcpyDeviceToHost, stream_),
            "snapshot gather buffer");
    }
    check_cuda(cudaStreamSynchronize(stream_), "snapshot gather complete");
    if (include_raw_tsdf) {
      // Read even underweight/robot-labelled cells, which occupied extraction omits.
      // Pool reads are serialized by mutex_; disk I/O uses the owned CPU arrays.
      int allocated = 0;
      check_mapper(scenefields_mapper_num_allocated(mapper_.get(),
          reinterpret_cast<std::uint64_t>(stream_), &allocated), "snapshot TSDF allocation");
      if (allocated < 0 || allocated > view_.max_blocks)
        throw std::runtime_error("Invalid TSDF debug allocation count");
      std::vector<int> coords(allocated * 3), slots(allocated);
      std::array<float, 3> tool{};
      check_cuda(cudaMemcpyAsync(tool.data(), tool_position(), sizeof(tool),
          cudaMemcpyDeviceToHost, stream_), "snapshot tool position");
      if (allocated) {
        check_cuda(cudaMemcpyAsync(coords.data(), reinterpret_cast<const void*>(view_.block_coords),
            coords.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_), "snapshot block coordinates");
        check_cuda(cudaMemcpyAsync(slots.data(), reinterpret_cast<const void*>(view_.block_to_hash_slot),
            slots.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_), "snapshot active blocks");
      }
      check_cuda(cudaStreamSynchronize(stream_), "snapshot TSDF region metadata");
      std::array<float, 3> world_tool{};
      for (int axis = 0; axis < 3; ++axis)
        world_tool[axis] = world_from_robot_[axis * 4] * tool[0] +
            world_from_robot_[axis * 4 + 1] * tool[1] +
            world_from_robot_[axis * 4 + 2] * tool[2] + world_from_robot_[axis * 4 + 3];
      constexpr float roi_half_extent = .30F;
      std::vector<int> selected;
      for (int block = 0; block < allocated; ++block) {
        if (slots[block] < 0) continue;
        bool intersects = true;
        for (int axis = 0; axis < 3; ++axis) {
          const int grid = view_.grid_shape[2 - axis];
          const int blocks = (grid + view_.block_size - 1) / view_.block_size;
          const float lower = view_.origin[axis] +
              ((coords[block * 3 + axis] + blocks / 2) * view_.block_size - .5F * grid) * view_.voxel_size;
          const float upper = lower + view_.block_size * view_.voxel_size;
          intersects &= upper >= world_tool[axis] - roi_half_extent &&
                        lower <= world_tool[axis] + roi_half_extent;
        }
        if (intersects) selected.push_back(block);
      }
      const auto blocks = static_cast<std::int64_t>(selected.size());
      auto& coordinates = out.arrays["tsdf_roi_block_coords"];
      coordinates = {{blocks, 3}, "int32", std::vector<std::uint8_t>(blocks * 3 * sizeof(int))};
      auto& indices = out.arrays["tsdf_roi_pool_indices"];
      indices = {{blocks}, "int32", std::vector<std::uint8_t>(blocks * sizeof(int))};
      if (blocks) std::memcpy(indices.bytes.data(), selected.data(), indices.bytes.size());
      std::uint64_t tsdf = 0;
      check_mapper(scenefields_mapper_get_tsdf_debug_buffer(mapper_.get(), &tsdf), "snapshot raw TSDF buffer");
      auto download_blocks = [&](const char* name, std::uint64_t source,
                                 std::vector<std::int64_t> shape, std::size_t bytes_per_block) {
        auto& tensor = out.arrays[name];
        tensor = {std::move(shape), "float16", std::vector<std::uint8_t>(blocks * bytes_per_block)};
        for (std::size_t row = 0; row < selected.size(); ++row)
          check_cuda(cudaMemcpyAsync(tensor.bytes.data() + row * bytes_per_block,
              reinterpret_cast<const char*>(source) + selected[row] * bytes_per_block,
              bytes_per_block, cudaMemcpyDeviceToHost, stream_), "snapshot raw TSDF block");
      };
      for (std::size_t row = 0; row < selected.size(); ++row)
        std::memcpy(coordinates.bytes.data() + row * 3 * sizeof(int),
                    coords.data() + selected[row] * 3, 3 * sizeof(int));
      download_blocks("tsdf_roi_sdf_weight", tsdf, {blocks, view_.block_voxels, 2},
                      view_.block_voxels * 2 * sizeof(__half));
      download_blocks("tsdf_roi_semantic_sums", view_.block_features,
                      {blocks, view_.feature_grid_voxels, view_.feature_dim},
                      view_.feature_grid_voxels * view_.feature_dim * sizeof(__half));
      download_blocks("tsdf_roi_semantic_weight", view_.block_feature_weight,
                      {blocks, view_.feature_grid_voxels}, view_.feature_grid_voxels * sizeof(__half));
      check_cuda(cudaStreamSynchronize(stream_), "snapshot raw TSDF complete");
    }
    out.status = attachment_status_unlocked();
    out.tsdf_generation = tsdf_generation_;
    out.esdf_generation = esdf_generation_;
    return out;
  }
  DownloadedPlan download_task_plan() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !task_plan_success_) throw std::logic_error("No successful task plan");
    DownloadedPlan out;
    const char* names[]{"positions", "velocities", "accelerations"};
    for (int i = 0; i < 3; ++i) {
      auto& a = out.arrays[names[i]];
      a.shape = {task_plan_phases_, motion_->info().trajectory_steps, motion_->info().joint_count};
      a.dtype = "float32";
      a.bytes.resize(task_plan_phases_ * motion_->info().trajectory_steps *
                     motion_->info().joint_count * sizeof(float));
      check_cuda(cudaMemcpyAsync(a.bytes.data(), task_plan_buffers_[i], a.bytes.size(),
                                 cudaMemcpyDeviceToHost, stream_),
                 "download task path");
    }
    check_cuda(cudaStreamSynchronize(stream_), "task path ready");
    out.trajectory_dt =
        std::vector<float>(task_plan_dt_.begin(), task_plan_dt_.begin() + task_plan_phases_);
    out.retimed_phases = motion_->download_retimed_phases(task_plan_phases_);
    return out;
  }

  RetimedPlan executable_plan(ExecutionSpeeds speeds, PhaseKind kind = PhaseKind::Transfer) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !task_plan_success_) throw std::logic_error("No successful native plan");
    RetimedPlan result;
    result.generation = esdf_generation_;
    result.speeds = speeds;
    result.phases = motion_->download_retimed_phases(task_plan_phases_);
    const PhaseKind kinds[]{PhaseKind::Approach, PhaseKind::Insert, PhaseKind::Lift};
    for (int i = 0; i < task_plan_phases_; ++i) {
      auto& phase = result.phases[i];
      phase.kind = task_plan_phases_ == 3 ? kinds[i] : kind;
      if (!phase.spatial_controls.empty() &&
          std::all_of(
              phase.spatial_controls.begin(), phase.spatial_controls.end(),
              [&](const auto& control) { return control == phase.spatial_controls.front(); }))
        phase.duration = 0;
    }
    preflight_plan(result);
    return result;
  }
  int camera_count() const { return camera_count_; }
  std::uint64_t esdf_generation() {
    std::lock_guard<std::mutex> lock(mutex_);
    return esdf_generation_;
  }
  std::uint64_t tsdf_generation() {
    std::lock_guard<std::mutex> lock(mutex_);
    return tsdf_generation_;
  }

  DropGoalset prepare_drop_goalset(const std::array<float, 16>& world_from_goal, bool force) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr || !esdf_ready_)
      throw std::logic_error("Drop setup requires motion configuration and a current ESDF");
    validate_rigid_transform(world_from_goal, "world_from_goal");
    const auto center = multiply_transform(robot_from_world_, world_from_goal);
    const auto started = std::chrono::steady_clock::now();
    const auto goals = motion_->prepare_drop_goalset(center, force);
    DropGoalset result;
    result.goal_count = goals.size();
    result.robot_from_goals = goals;
    result.esdf_generation = esdf_generation_;
    result.elapsed_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return result;
  }

  std::uint64_t esdf_calls() const { return esdf_calls_; }
  template<class... Args> int counted_esdf(Args... args) {
    ++esdf_calls_;
    return scenefields_mapper_compute_esdf_semantic(args...);
  }
  std::uint64_t esdf_calls_{0};

  PoseIkPreview preview_pose_ik(const std::array<float, 16>& world_from_goal) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!motion_ || !esdf_ready_) throw std::logic_error("IK preview requires a current planning scene");
    validate_rigid_transform(world_from_goal, "IK preview pose");
    return motion_->preview_pose_ik(multiply_transform(robot_from_world_, world_from_goal));
  }

  SimplePlan plan_pose(const std::array<float, 16>& world_from_goal,
                       std::uintptr_t current_joint_position, bool drop_goalset) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (motion_ == nullptr) {
      throw std::logic_error("configure_motion must be called first");
    }
    if (!esdf_ready_) {
      throw std::logic_error("pose planning requires a current ESDF");
    }
    validate_rigid_transform(world_from_goal, "world_from_goal");
    const auto robot_from_goal = multiply_transform(robot_from_world_, world_from_goal);
    // Native drop previews and transfers share the same lazily prepared cache.
    if (drop_goalset) motion_->prepare_drop_goalset(robot_from_goal, false);
    const auto result =
        drop_goalset ? motion_->plan_drop_pose(
                           robot_from_goal, reinterpret_cast<const float*>(current_joint_position))
                     : motion_->plan_pose(robot_from_goal,
                                          reinterpret_cast<const float*>(current_joint_position));
    cache_task_plan(result.trajectory_positions, result.trajectory_velocities,
                    result.trajectory_accelerations, 1, {result.trajectory_dt, 0, 0},
                    result.success);
    const auto& info = motion_->info();
    TensorSet buffers;
    buffers["trajectory_positions"] = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(result.trajectory_positions),
        {info.trajectory_steps, info.joint_count}, "float32",
        static_cast<std::size_t>(info.trajectory_steps) * info.joint_count * sizeof(float));
    buffers["default_joint_position"] = buffer_descriptor(
        reinterpret_cast<std::uintptr_t>(result.default_joint_position), {info.joint_count},
        "float32", static_cast<std::size_t>(info.joint_count) * sizeof(float));
    SimplePlan output;
    output.success = result.success;
    output.cost = result.cost;
    output.collision_cost = result.collision_cost;
    output.trajectory_dt = result.trajectory_dt;
    output.position_error = result.position_error;
    output.orientation_error = result.orientation_error;
    output.used_rrt = result.used_rrt;
    output.rrt_iterations = result.rrt_iterations;
    output.planning_attempts = result.planning_attempts;
    output.drop_goal_count = result.drop_goal_count;
    output.drop_goal_index = result.drop_goal_index;
    output.failure_stage = result.failure_stage;
    output.elapsed_ms = result.elapsed_ms;
    output.buffers = std::move(buffers);
    return output;
  }

  float esdf_slice_distance(int index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!esdf_ready_) {
      throw std::runtime_error("ESDF has not been computed yet");
    }
    if (index < 0 || index >= slice_count_) {
      throw std::out_of_range("ESDF slice voxel index is out of range");
    }
    int coordinate[3]{};
    if (slice_axis_ == 0) {
      coordinate[0] = slice_index_;
      coordinate[1] = index / view_.esdf_shape[2];
      coordinate[2] = index % view_.esdf_shape[2];
    } else if (slice_axis_ == 1) {
      coordinate[0] = index / view_.esdf_shape[2];
      coordinate[1] = slice_index_;
      coordinate[2] = index % view_.esdf_shape[2];
    } else {
      coordinate[0] = index / view_.esdf_shape[1];
      coordinate[1] = index % view_.esdf_shape[1];
      coordinate[2] = slice_index_;
    }
    const std::size_t flat =
        (static_cast<std::size_t>(coordinate[0]) * view_.esdf_shape[1] + coordinate[1]) *
            view_.esdf_shape[2] +
        coordinate[2];
    __half value{};
    check_cuda(cudaMemcpy(&value, reinterpret_cast<const __half*>(view_.esdf_dist_field) + flat,
                          sizeof(value), cudaMemcpyDeviceToHost),
               "download selected ESDF distance");
    return __half2float(value);
  }

 private:
  void fit_attachment_clusters_unlocked(const float* points, int point_count, float padding) {
    if (!attachment_fitter_) throw std::logic_error("Cluster attachment fitter is unavailable");
    const auto fit = attachment_fitter_->fit(points, point_count, kAttachmentSphereCount,
        view_.voxel_size, static_cast<const float*>(attachment_voxel_rotation_.data()), padding, stream_);
    std::array<std::array<float, 4>, kAttachmentSphereCount> packed{};
    int status = -1;
    int active = 0;
    check_cuda(cudaMemcpyAsync(packed.data(), fit.spheres, sizeof(packed),
        cudaMemcpyDeviceToHost, stream_), "download Cluster attachment spheres");
    check_cuda(cudaMemcpyAsync(&status, fit.status, sizeof(status), cudaMemcpyDeviceToHost, stream_),
        "download Cluster attachment status");
    check_cuda(cudaMemcpyAsync(&active, fit.active_count, sizeof(active), cudaMemcpyDeviceToHost, stream_),
        "download Cluster attachment count");
    check_cuda(cudaStreamSynchronize(stream_), "complete Cluster attachment fit");
    if (status != 0 || active <= 0 || active > kAttachmentSphereCount)
      throw std::runtime_error("Cluster attachment fit rejected invalid or empty geometry");
    attachment_spheres_host_.clear();
    for (const auto& sphere : packed) {
      if (sphere[3] < 0) continue;
      for (const auto value : sphere)
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite Cluster attachment sphere");
      if (sphere[3] <= 0) throw std::runtime_error("Invalid Cluster attachment radius");
      attachment_spheres_host_.push_back(sphere);
    }
    if (static_cast<int>(attachment_spheres_host_.size()) != active)
      throw std::runtime_error("Cluster attachment sphere count mismatch");
    attachment_sphere_count_ = active;
    check_cuda(cudaMemcpyAsync(attachment_spheres_.data(), attachment_spheres_host_.data(),
        active * 4 * sizeof(float), cudaMemcpyHostToDevice, stream_), "pack Cluster attachment spheres");
    check_cuda(cudaStreamSynchronize(stream_), "complete Cluster attachment packing");
  }

  void validate_artifact() {
    int value = 0;
    check_mapper(scenefields_mapper_config_int(mapper_.get(), "num_cameras", &value),
                 "query mapper camera count");
    camera_count_ = value;
    check_mapper(scenefields_mapper_config_int(mapper_.get(), "image_height", &value),
                 "query mapper image height");
    image_height_ = value;
    check_mapper(scenefields_mapper_config_int(mapper_.get(), "image_width", &value),
                 "query mapper image width");
    image_width_ = value;
    if (camera_count_ != 1 || image_height_ != 720 || image_width_ != 1280) {
      throw std::runtime_error("mapper artifact must be one camera at 720x1280");
    }
    if (!std::isfinite(view_.voxel_size) || view_.voxel_size <= 0.0F ||
        std::abs(view_.esdf_voxel_size - 0.02F) > 1.0e-7F || view_.block_size != 8 ||
        view_.color_grid_size != 8 || view_.feature_dim != 4 ||
        view_.feature_block_grid_size != 8 || view_.instance_grid_size != view_.block_size) {
      throw std::runtime_error(
          "mapper artifact violates the per-voxel RGB/semantic/instance and 2 cm ESDF contract");
    }
  }

  void reset_instance_registry_unlocked() {
    check_cuda(cudaMemsetAsync(instance_slot_track_ids_.data(), 0xff,
                               instance_slot_track_ids_.bytes(), stream_),
               "clear instance slot track IDs");
    check_cuda(cudaMemsetAsync(instance_slot_last_seen_.data(), 0xff,
                               instance_slot_last_seen_.bytes(), stream_),
               "clear instance slot ages");
    check_cuda(cudaMemsetAsync(detection_instance_slots_.data(), 0,
                               detection_instance_slots_.bytes(), stream_),
               "clear detection instance slots");
    check_cuda(cudaMemsetAsync(recycled_instance_slots_.data(), 0, recycled_instance_slots_.bytes(),
                               stream_),
               "clear recycled instance slots");
    check_cuda(cudaMemsetAsync(held_payload_mask_.data(), 0, held_payload_mask_.bytes(), stream_),
               "clear held payload ownership");
    check_cuda(cudaMemsetAsync(attached_detection_flags_.data(), 0,
                               attached_detection_flags_.bytes(), stream_),
               "clear attached detection flags");
  }

  bool payload_owned_unlocked() const {
    return tool_position() != nullptr && tool_quaternion() != nullptr && attachment_sphere_count_ > 0 &&
           attachment_state_ == AttachmentState::ATTACHED;
  }

  void clear_attachment_state_unlocked() {
    attachment_state_ = AttachmentState::NONE;
    attachment_instance_slot_ = 0;
    attachment_track_id_ = -1;
    attachment_point_count_ = 0;
    attachment_sphere_count_ = 0;
    attachment_gathered_point_count_ = 0;
    attachment_point_offset_ = attachment_voxel_count_ = 0;
    attachment_evidence_source_ = "none";
    attached_detection_count_host_ = 0;
    attachment_spheres_host_.clear();
  }

  AttachmentStatus attachment_status_unlocked() const {
    AttachmentStatus result;
    result.state = attachment_state_name(attachment_state_);
    result.instance_slot = attachment_instance_slot_;
    result.track_id = attachment_track_id_;
    result.point_count = attachment_point_count_;
    result.gathered_point_count = attachment_gathered_point_count_;
    result.voxel_point_count = attachment_voxel_count_;
    result.voxel_evaluated = attachment_point_offset_ == 2;
    result.evidence_source = attachment_evidence_source_;
    result.sphere_count = attachment_sphere_count_;
    result.attached_detection_count = attached_detection_count_host_;
    return result;
  }

  void initialize_planning_scene() {
    esdf_voxel_count_ =
        static_cast<std::size_t>(view_.esdf_shape[0]) * view_.esdf_shape[1] * view_.esdf_shape[2];
    curobo::robot::SceneConfig config;
    config.device_ordinal = 0;
    config.max_cuboids = 0;
    config.max_capsules = 0;
    config.max_cylinders = 0;
    config.max_meshes = 0;
    config.max_voxel_grids = 2;
    config.max_voxels_per_grid = static_cast<int>(esdf_voxel_count_);
    planning_scene_ = std::make_unique<curobo::robot::Scene>(config);
    curobo::robot::VoxelGrid grid;
    grid.name = "live_table_esdf";
    grid.pose.position = {view_.origin[0], view_.origin[1], view_.origin[2]};
    grid.dimensions = {view_.esdf_shape[0] * view_.esdf_voxel_size,
                       view_.esdf_shape[1] * view_.esdf_voxel_size,
                       view_.esdf_shape[2] * view_.esdf_voxel_size};
    grid.voxel_size = view_.esdf_voxel_size;
    grid.esdf.assign(esdf_voxel_count_, 0.0F);
    planning_grid_ = planning_scene_->add_voxel_grid(grid);
    planning_scene_->set_obstacle_layers(planning_grid_, 2U);
    grid.name = "other_objects_esdf";
    planning_other_objects_grid_ = planning_scene_->add_voxel_grid(grid);
    planning_scene_->set_obstacle_layers(planning_other_objects_grid_, 4U);
    planning_other_objects_esdf_address_ =
        planning_scene_->voxel_grid_cuda_address(planning_other_objects_grid_);
    planning_esdf_address_ = planning_scene_->voxel_grid_cuda_address(planning_grid_);
    if (planning_esdf_address_ == 0) {
      throw std::runtime_error("planning ESDF CUDA address is null");
    }
  }

  void validate_matrices(const HostView<float>& intrinsics,
                         const HostView<float>& world_from_camera) const {
    if (intrinsics.ndim() != 3 || intrinsics.shape(0) != camera_count_ ||
        intrinsics.shape(1) != 3 || intrinsics.shape(2) != 3) {
      throw std::invalid_argument("intrinsics must have shape [camera_count,3,3]");
    }
    if (world_from_camera.ndim() != 3 || world_from_camera.shape(0) != camera_count_ ||
        world_from_camera.shape(1) != 4 || world_from_camera.shape(2) != 4) {
      throw std::invalid_argument("world_from_camera must have shape [camera_count,4,4]");
    }
  }

  void pack_slice_unlocked(int axis, int index, float range) {
    slice_count_ = esdf_slice_voxel_count(view_, axis);
    launch_pack_esdf_slice(view_, axis, index, range, static_cast<float*>(slice_voxels_.data()),
                           static_cast<std::uint8_t*>(slice_rgba_.data()), stream_);
    check_cuda(cudaGetLastError(), "pack ESDF slice");
  }

  TensorSet buffers_unlocked() const {
    TensorSet outputs;
    outputs["voxels"] =
        buffer_descriptor(display_voxels_.address(), {display_count_, 4}, "float32",
                          static_cast<std::size_t>(display_count_) * 4 * sizeof(float));
    outputs["voxel_rgba"] =
        buffer_descriptor(display_rgba_.address(), {display_count_, 4}, "uint8",
                          static_cast<std::size_t>(display_count_) * 4 * sizeof(std::uint8_t));
    outputs["voxel_semantic_probabilities"] = buffer_descriptor(
        display_semantics_.address(), {display_count_, kSemanticClasses}, "float16",
        static_cast<std::size_t>(display_count_) * kSemanticClasses * sizeof(__half));
    outputs["voxel_instance_slots"] =
        buffer_descriptor(display_instances_.address(), {display_count_}, "uint8",
                          static_cast<std::size_t>(display_count_) * sizeof(std::uint8_t));
    outputs["esdf"] = buffer_descriptor(
        view_.esdf_dist_field, {view_.esdf_shape[0], view_.esdf_shape[1], view_.esdf_shape[2]},
        "float16", esdf_voxel_count_ * sizeof(__half));
    outputs["slice_voxels"] =
        buffer_descriptor(slice_voxels_.address(), {slice_count_, 4}, "float32",
                          static_cast<std::size_t>(slice_count_) * 4 * sizeof(float));
    outputs["slice_rgba"] =
        buffer_descriptor(slice_rgba_.address(), {slice_count_, 4}, "uint8",
                          static_cast<std::size_t>(slice_count_) * 4 * sizeof(std::uint8_t));
    return outputs;
  }

  const float *observed_tool_position_{nullptr}, *observed_tool_quaternion_{nullptr};
  mutable std::mutex mutex_;
  cudaStream_t stream_{nullptr};
  cudaEvent_t start_event_{nullptr};
  cudaEvent_t tsdf_start_event_{nullptr};
  cudaEvent_t tsdf_end_event_{nullptr};
  cudaEvent_t esdf_start_event_{nullptr};
  cudaEvent_t esdf_end_event_{nullptr};
  cudaEvent_t end_event_{nullptr};
  std::unique_ptr<SceneFieldsMapperRuntime, MapperDeleter> mapper_;
  SceneFieldsMapperDeviceView view_{};
  int camera_count_{0};
  int image_height_{0};
  int image_width_{0};
  int maximum_display_voxels_{0};
  int selected_instance_point_capacity_{0};
  int display_count_{0};
  int mapped_display_count_{0};
  int slice_count_{0};
  int frame_count_{0};
  int slice_axis_{2};
  int slice_index_{0};
  float slice_range_{0.15F};
  bool esdf_ready_{false};
  std::uint64_t esdf_generation_{0};  // Monotonic across map resets.
  std::uint64_t tsdf_generation_{0};  // Completed integrations, never UI ticks.
  AttachmentState attachment_state_{AttachmentState::NONE};
  int attachment_instance_slot_{0};
  int planning_pinned_slot_{0};
  int attachment_track_id_{-1};
  int attachment_point_count_{0};
  int attachment_gathered_point_count_{0};
  int attachment_voxel_count_{0}, attachment_point_offset_{0};
  std::string attachment_evidence_source_{"none"};
  int attachment_sphere_count_{0};
  int attached_detection_count_host_{0};
  std::size_t esdf_voxel_count_{0};
  DeviceAllocation depth_batch_;
  DeviceAllocation rgb_batch_;
  void cache_task_plan(const float* q, const float* qd, const float* qdd, int phases,
                       std::array<float, 3> dt, bool success) {
    task_plan_buffers_ = {q, qd, qdd};
    task_plan_phases_ = phases;
    task_plan_dt_ = dt;
    task_plan_success_ = success;
  }
  bool task_observations_enabled_{false}, task_plan_success_{false};
  std::int64_t task_observation_ns_{0};
  int task_plan_phases_{0};
  std::array<const float*, 3> task_plan_buffers_{};
  std::array<float, 3> task_plan_dt_{};
  DeviceAllocation task_bounds_, measured_joints_;
  DeviceAllocation task_preview_joints_;
  DeviceAllocation grasp_preview_joints_;
  DeviceAllocation semantic_batch_;
  DeviceAllocation instance_batch_;
  DeviceAllocation held_payload_mask_;
  DeviceAllocation instance_slot_track_ids_;
  DeviceAllocation instance_slot_last_seen_;
  DeviceAllocation detection_instance_slots_;
  DeviceAllocation attached_detection_flags_;
  DeviceAllocation attached_detection_count_;
  DeviceAllocation recycled_instance_slots_;
  DeviceAllocation intrinsics_;
  DeviceAllocation camera_from_world_;
  DeviceAllocation camera_positions_;
  DeviceAllocation camera_quaternions_;
  std::vector<float> cached_intrinsics_, cached_world_from_camera_;
  DeviceAllocation centers_;
  DeviceAllocation pool_indices_;
  DeviceAllocation occupied_count_;
  DeviceAllocation display_voxels_;
  DeviceAllocation display_rgba_;
  DeviceAllocation display_semantics_;
  DeviceAllocation display_instances_;
  DeviceAllocation selected_instance_points_;
  DeviceAllocation selected_instance_match_count_;
  DeviceAllocation selected_instance_total_count_;
  DeviceAllocation selected_instance_sample_count_;
  DeviceAllocation selected_instance_sources_;
  DeviceAllocation selected_instance_semantic_sums_;
  DeviceAllocation selected_instance_slot_;
  DeviceAllocation selected_instance_track_id_;
  DeviceAllocation selected_instance_candidate_;
  DeviceAllocation world_from_robot_device_;
  DeviceAllocation world_from_source_;
  DeviceAllocation world_from_tool_at_grasp_;
  DeviceAllocation attachment_tool_points_;
  DeviceAllocation attachment_aabb_;
  DeviceAllocation attachment_gather_count_;
  DeviceAllocation attachment_seed_bounds_, attachment_selected_voxels_;
  DeviceAllocation attachment_camera_transforms_;
  DeviceAllocation attachment_spheres_;
  DeviceAllocation attachment_voxel_rotation_;
  std::unique_ptr<curobo::robot::ClusterSphereFitter> attachment_fitter_;
  DeviceAllocation slice_voxels_;
  DeviceAllocation slice_rgba_;
  std::unique_ptr<curobo::robot::Scene> planning_scene_;
  curobo::robot::ObstacleHandle planning_grid_;
  curobo::robot::ObstacleHandle planning_other_objects_grid_;
  std::uint64_t planning_esdf_address_{0};
  std::uint64_t planning_other_objects_esdf_address_{0};
  std::array<float, 16> world_from_robot_{};
  std::array<float, 16> robot_from_world_{};
  std::vector<std::array<float, 4>> attachment_spheres_host_;
  std::unique_ptr<MotionRuntime> motion_;
};

}  // namespace robot_deploy::scene_native
