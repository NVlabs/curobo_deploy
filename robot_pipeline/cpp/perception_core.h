// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native perception implementation shared by the deployment owner.
#pragma once
#include "task_policy.h"
#include "deployment_assets.h"
#include "binary_io.h"
#include "native_tensor.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <curobo_robot_runtime/kinematics.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <type_traits>
#include <tuple>
#include <utility>
#include <vector>

#include <neural_perception/postprocess.h>
#include "attachment_kernels.h"

#include "v4l2_camera.h"
#include <neural_perception/runtime.h>
#include <neural_perception/shared_bundle.h>
#include <neural_perception/depth_engine.h>

namespace fs = std::filesystem;
namespace npr = neural_perception::runtime;

namespace robot_deploy::native {

constexpr int kModelWidth = npr::kImageWidth;
constexpr int kModelHeight = npr::kImageHeight;
constexpr int kPixels = kModelWidth * kModelHeight;
constexpr int kRgbElements = 3 * kPixels;
constexpr int kSphereElements = (kModelHeight / 2) * (kModelWidth / 2);
constexpr int kNetworkObjects = npr::kObjectCapacity;
constexpr int kNetworkRoiSize = npr::kObjectMaskRoiSize;
constexpr int kMaxObjects = npr::kDetectionCapacity;
constexpr int kTrackDescriptorElements = 4 * 64;
constexpr int kRoiSize = npr::kMaskRoiSize;
constexpr int kRobotRoiSize = npr::kRobotMaskRoiSize;
constexpr int kNetworkMaskElements = kNetworkObjects * kNetworkRoiSize * kNetworkRoiSize;
constexpr int kMaskP4Elements = 64 * (kModelHeight / 4) * (kModelWidth / 4);
constexpr int kObjectMaskElements = kMaxObjects * kRoiSize * kRoiSize;
constexpr int kRobotRoiElements = kRobotRoiSize * kRobotRoiSize;
constexpr int kCradioElements = 64 * (kModelHeight / 2) * (kModelWidth / 2);
// The shared center detector emits only stride-four candidates.
constexpr int kDetectionCandidateCount = detection_candidate_count(kModelHeight, kModelWidth);
constexpr int kEncodedDetectionCandidates = kDetectionCandidateCount;
constexpr int kBlockTopDetectionCandidates =
    detection_selection_scratch_count(kModelHeight, kModelWidth);
constexpr float kDepthMinimumMeters = 0.20F;
constexpr float kDepthMaximumMeters = 8.0F;
constexpr float kMinimumDisparityPixels = 0.50F;
constexpr float kDisparityEdgeThresholdPixels = 1.50F;
constexpr float kFlyingPixelTolerance = 0.02F;
constexpr float kBilateralSigmaSpatialPixels = 10.0F;
constexpr float kBilateralSigmaDepthMeters = 0.10F;

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
  }
}

std::uint64_t monotonic_time_ns() {
  timespec timestamp{};
  if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
    throw std::runtime_error("clock_gettime(CLOCK_MONOTONIC) failed");
  }
  return static_cast<std::uint64_t>(timestamp.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(timestamp.tv_nsec);
}

std::vector<char> read_binary(const fs::path& path);


struct DeviceBuffer {
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes) { allocate(bytes); }
  ~DeviceBuffer() {
    if (pointer != nullptr) {
      cudaFree(pointer);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void allocate(std::size_t requested) {
    if (pointer != nullptr) {
      check_cuda(cudaFree(pointer), "cudaFree");
    }
    pointer = nullptr;
    bytes = requested;
    check_cuda(cudaMalloc(&pointer, requested), "cudaMalloc");
  }

  template <typename T>
  T* as() {
    return static_cast<T*>(pointer);
  }

  template <typename T>
  const T* as() const {
    return static_cast<const T*>(pointer);
  }

  void* pointer{nullptr};
  std::size_t bytes{0};
};

// Small, stable device allocation read by the captured inference graph.
class DetectionRegions {
 public:
  explicit DetectionRegions(int views)
      : rows_(views), device_(rows_.size() * sizeof(rows_[0])) {
    check_cuda(cudaMemset(device_.pointer, 0, device_.bytes), "initialize detection regions");
  }
  void set(const std::vector<std::vector<float>>& rows, cudaStream_t stream) {
    if (rows.size() != rows_.size())
      throw std::invalid_argument("detection regions require object rows for each camera");
    std::vector<std::array<float, kRegionRowSize>> packed(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (row.size() < 7 || row.size() > 1 + 2 * kRegionMaxVertices || row.size() % 2 != 1)
        throw std::invalid_argument("detection regions require enable plus 3..32 xy vertices");
      for (float value : row)
        if (!std::isfinite(value) || value < 0 || value > 1)
          throw std::invalid_argument("detection regions must be finite and normalized to [0, 1]");
      if (row[0] != 0 && row[0] != 1)
        throw std::invalid_argument("detection region enable must be boolean");
      packed[i][0] = row[0];
      packed[i][1] = static_cast<float>((row.size() - 1) / 2);
      std::copy(row.begin() + 1, row.end(), packed[i].begin() + 2);
    }
    if (packed == rows_) return;
    check_cuda(cudaStreamSynchronize(stream), "wait before detection region update");
    rows_ = std::move(packed);
    check_cuda(cudaMemcpyAsync(device_.pointer, rows_.data(), device_.bytes, cudaMemcpyHostToDevice,
                               stream),
               "update detection regions");
    check_cuda(cudaStreamSynchronize(stream), "finish detection region update");
  }
  const float* data() const { return device_.as<float>(); }

 private:
  std::vector<std::array<float, kRegionRowSize>> rows_;
  DeviceBuffer device_;
};

class RobotMaskDilation {
 public:
  RobotMaskDilation() : radius_device_(sizeof(int)), scratch_(kPixels * sizeof(float)) {
    check_cuda(cudaMemset(radius_device_.pointer, 0, sizeof(int)), "initialize mask dilation");
  }
  void set(int radius, cudaStream_t stream) {
    if (radius < 0 || radius > 16)
      throw std::invalid_argument("robot mask dilation must be 0..16 pixels");
    if (radius == radius_) return;
    check_cuda(cudaStreamSynchronize(stream), "wait before mask dilation update");
    radius_ = radius;
    check_cuda(cudaMemcpyAsync(radius_device_.pointer, &radius_, sizeof(int),
                               cudaMemcpyHostToDevice, stream),
               "set mask dilation");
    check_cuda(cudaStreamSynchronize(stream), "finish mask dilation update");
  }
  void apply(float* probability, float* logits, cudaStream_t stream) {
    launch_dilate_robot_mask(probability, logits, scratch_.as<float>(), radius_device_.as<int>(),
                             kModelHeight, kModelWidth, stream);
  }

 private:
  int radius_{0};
  DeviceBuffer radius_device_, scratch_;
};



struct PinnedBuffer {
  PinnedBuffer() = default;
  explicit PinnedBuffer(std::size_t bytes) { allocate(bytes); }
  ~PinnedBuffer() {
    if (pointer != nullptr) {
      cudaFreeHost(pointer);
    }
  }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  void allocate(std::size_t requested) {
    if (pointer != nullptr) {
      check_cuda(cudaFreeHost(pointer), "cudaFreeHost");
    }
    pointer = nullptr;
    bytes = requested;
    check_cuda(cudaHostAlloc(&pointer, requested, cudaHostAllocPortable), "cudaHostAlloc");
    std::memset(pointer, 0, requested);
  }

  template <typename T>
  T* as() {
    return static_cast<T*>(pointer);
  }

  template <typename T>
  const T* as() const {
    return static_cast<const T*>(pointer);
  }

  void* pointer{nullptr};
  std::size_t bytes{0};
};

std::vector<char> read_binary(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    throw std::runtime_error("Could not open " + path.string());
  }
  const auto size = stream.tellg();
  if (size <= 0) {
    throw std::runtime_error("Empty file: " + path.string());
  }
  std::vector<char> data(static_cast<std::size_t>(size));
  stream.seekg(0);
  stream.read(data.data(), static_cast<std::streamsize>(size));
  if (!stream) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return data;
}

class NativeDepthFilter {
 public:
  explicit NativeDepthFilter(const std::vector<float>& focal_baselines, int height = kModelHeight,
                             int width = kModelWidth)
      : focal_baselines_(focal_baselines), height_(height), width_(width) {
    if (height <= 0 || width <= 0 || height > 4096 || width > 4096) {
      throw std::invalid_argument("Invalid depth-filter image dimensions");
    }
    candidates_.allocate(focal_baselines.size() * height * width * sizeof(float));
    valid_.allocate(focal_baselines.size() * height * width);
    if (focal_baselines_.empty()) {
      throw std::invalid_argument("At least one focal baseline is required");
    }
    for (const float value : focal_baselines_) {
      if (!std::isfinite(value) || value <= 0.0F) {
        throw std::invalid_argument("Focal baselines must be finite and positive");
      }
    }
  }

  void filter_cuda(std::uintptr_t disparity_pointer, std::uintptr_t depth_pointer,
                   std::uintptr_t stream_pointer) {
    if (disparity_pointer == 0 || depth_pointer == 0) {
      throw std::invalid_argument("Depth-filter CUDA pointers must be nonzero");
    }
    auto* disparity = reinterpret_cast<const float*>(disparity_pointer);
    auto* depth = reinterpret_cast<float*>(depth_pointer);
    auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
    for (std::size_t view = 0; view < focal_baselines_.size(); ++view) {
      const std::size_t offset = view * height_ * width_;
      launch_disparity_to_depth_candidates(
          disparity + offset, candidates_.as<float>() + offset, valid_.as<std::uint8_t>() + offset,
          height_, width_, focal_baselines_[view], kDepthMinimumMeters, kDepthMaximumMeters,
          kMinimumDisparityPixels, kDisparityEdgeThresholdPixels, kFlyingPixelTolerance, stream);
      launch_bilateral_depth_filter(
          candidates_.as<float>() + offset, valid_.as<std::uint8_t>() + offset, depth + offset,
          height_, width_, kBilateralSigmaSpatialPixels, kBilateralSigmaDepthMeters, stream);
    }
    check_cuda(cudaGetLastError(), "launch native depth filter");
  }

 private:
  std::vector<float> focal_baselines_;
  int height_, width_;
  DeviceBuffer candidates_;
  DeviceBuffer valid_;
};

// Post-lift only: borrow one frozen inference frame, never connect to hardware.
// Occasional batch-1 inference on the normal rectified RGB buffers. The normal
// pipeline graph is untouched; refresh frames enqueue that pipeline directly.
class FoundationRefresh {
 public:
  void clear() { engine_.reset(); }
  ~FoundationRefresh() {
    if (start_) cudaEventDestroy(start_);
    if (end_) cudaEventDestroy(end_);
  }
  void configure(const fs::path& path) {
    engine_ = std::make_unique<scenefields::neural::DepthEngine>(path, 1, "left", "right");
    if (!start_) check_cuda(cudaEventCreate(&start_), "refresh start event");
    if (!end_) check_cuda(cudaEventCreate(&end_), "refresh end event");
  }
  void request(bool enabled) {
    if (enabled && !engine_)
      throw std::runtime_error("FoundationStereo refresh engine is not configured");
    pending_ = enabled;
  }
  bool begin() {
    active_ = pending_;
    pending_ = false;
    return active_;
  }
  void set_only(bool enabled, int views) {
    if (enabled && !engine_) throw std::runtime_error("HQ depth engine is not configured");
    if (enabled && !only_) {
      cache_.allocate(views * kPixels * sizeof(float));
      pending_ = true;
    }
    only_ = enabled;
  }
  bool only() const { return only_; }
  void preserve_depth(float* depth, int views, cudaStream_t stream) {
    if (!only_) return;
    check_cuda(cudaMemcpyAsync(active_ ? cache_.pointer : depth, active_ ? depth : cache_.pointer,
                               views * kPixels * sizeof(float), cudaMemcpyDeviceToDevice, stream),
               "preserve HQ-only depth");
  }
  void enqueue(float* left, float* right, float* disparity, int views, cudaStream_t stream) {
    if (!active_) return;
    check_cuda(cudaEventRecord(start_, stream), "refresh start");
    for (int view = 0; view < views; ++view) {
      engine_->bind({left + view * kRgbElements, right + view * kRgbElements,
                     disparity + view * kPixels});
      engine_->enqueue(stream);
    }
    check_cuda(cudaEventRecord(end_, stream), "refresh end");
  }
  void finish() {
    if (!active_) return;
    check_cuda(cudaEventElapsedTime(&last_ms_, start_, end_), "refresh timing");
    ++count_;
    active_ = false;
  }
  std::tuple<std::uint64_t, float, bool> stats() const { return {count_, last_ms_, pending_}; }

 private:
  std::unique_ptr<scenefields::neural::DepthEngine> engine_;
  cudaEvent_t start_{nullptr}, end_{nullptr};
  bool pending_{false}, active_{false};
  bool only_{false};
  DeviceBuffer cache_;
  std::uint64_t count_{0};
  float last_ms_{0};
};

class NativeRuntime {
 public:
  void set_hq_depth_only(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    refresh_.set_only(enabled, 1);
  }
  void set_robot_mask_dilation(int radius) {
    std::lock_guard<std::mutex> lock(mutex_);
    robot_mask_dilation_.set(radius, stream_);
  }

  void set_detection_regions(const std::vector<std::vector<float>>& rows) {
    std::lock_guard<std::mutex> lock(mutex_);
    detection_regions_.set(rows, stream_);
  }
  NativeRuntime(const std::string& perception_artifacts, const std::string& robot_model_file,
                const std::string& calibration_map, bool enable_cuda_graph, bool prioritized = false, bool prior_only = false)
      : perception_directory_(fs::absolute(perception_artifacts)),
        enable_cuda_graph_(enable_cuda_graph),
        prior_only_(prior_only),
        host_left_rgb_(kRgbElements),
        host_right_rgb_(kRgbElements),
        host_depth_(kPixels * sizeof(float)),
        host_object_boxes_(kMaxObjects * 4 * sizeof(float)),
        host_object_scores_(kMaxObjects * sizeof(float)),
        host_object_valid_(kMaxObjects * sizeof(std::int32_t)),
        host_object_classes_(kMaxObjects * sizeof(std::int32_t)),
        host_robot_box_(4 * sizeof(float)),
        host_robot_score_(sizeof(float)),
        host_object_probabilities_(kObjectMaskElements * sizeof(float)),
        host_robot_probability_(kPixels * sizeof(float)),
        host_sphere_mask_fullres_(kPixels),
        device_left_rgb_(kRgbElements),
        device_right_rgb_(kRgbElements),
        device_left_half_(kRgbElements * sizeof(__half)),
        device_right_half_(kRgbElements * sizeof(__half)),
        device_left_model_(kRgbElements * sizeof(float)),
        device_right_model_(kRgbElements * sizeof(float)),
        device_sphere_(kSphereElements * sizeof(__half)),
        device_sphere_model_(kSphereElements * sizeof(float)),
        device_sphere_mask_fullres_(kPixels),
        device_disparity_(kPixels * sizeof(float)),
        device_depth_candidates_(kPixels * sizeof(float)),
        device_depth_valid_(kPixels),
        device_depth_(kPixels * sizeof(float)),
        device_cradio_(kCradioElements * sizeof(float)),
        device_object_p4_(kMaskP4Elements * sizeof(float)),
        device_robot_p4_(kMaskP4Elements * sizeof(float)),
        device_mask_p8_(128 * 90 * 160 * sizeof(float)),
        device_network_object_boxes_(kNetworkObjects * 4 * sizeof(float)),
        device_network_mask_boxes_(kNetworkObjects * 4 * sizeof(float)),
        device_network_mask_logits_(kNetworkMaskElements * sizeof(float)),
        device_quality_logits_(kEncodedDetectionCandidates * sizeof(float)),
        device_candidate_boxes_(kDetectionCandidateCount * 4 * sizeof(float)),
        device_candidate_scores_(kEncodedDetectionCandidates * sizeof(float)),
        device_block_top_scores_(kBlockTopDetectionCandidates * sizeof(float)),
        device_block_top_indices_(kBlockTopDetectionCandidates * sizeof(std::int32_t)),
        device_object_boxes_(kMaxObjects * 4 * sizeof(float)),
        device_object_mask_boxes_(kMaxObjects * 4 * sizeof(float)),
        device_object_scores_(kMaxObjects * sizeof(float)),
        device_object_valid_(kMaxObjects * sizeof(std::int32_t)),
        device_object_classes_(kMaxObjects * sizeof(std::int32_t)),
        device_robot_box_(4 * sizeof(float)),
        device_robot_score_(sizeof(float)),
        device_robot_mask_box_(4 * sizeof(float)),
        device_object_mask_logits_(kObjectMaskElements * sizeof(float)),
        device_robot_roi_logits_(kRobotRoiElements * sizeof(float)),
        device_robot_fullres_logits_(kPixels * sizeof(float)),
        device_object_probabilities_(kObjectMaskElements * sizeof(float)),
        device_robot_probability_(kPixels * sizeof(float)) {
    native::FailureCleanup failure_cleanup([this] { cleanup_resources(); });
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    int priority = 0;
    if (prioritized) check_cuda(cudaDeviceGetStreamPriorityRange(nullptr, &priority), "inference stream priority");
    check_cuda(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, priority), "cudaStreamCreate");
    check_cuda(cudaEventCreate(&start_event_), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&end_event_), "cudaEventCreate(end)");
    tracking_state_ = std::make_unique<npr::TrackingState>(1, tracker_config_);
    depth_state_ = std::make_unique<npr::DepthTemporalState>(1);
    tracking_state_->reset(stream_);
    depth_state_->reset(stream_);

    calibration_ = load_calibration_maps(fs::absolute(calibration_map));
    if (!(calibration_.fx > 0.0) || !(calibration_.baseline_m > 0.0)) {
      throw std::runtime_error(
          "Depth filtering requires positive focal length and stereo baseline");
    }

    robot_model_ = load_robot_kinematics_model(fs::absolute(robot_model_file));
    robot_kinematics_ = std::make_unique<curobo::robot::Kinematics>(
        (fs::absolute(robot_model_file).parent_path() / robot_model_.runtime_directory).string(),
        0);
    const CuroboRobotInfo robot_info = robot_kinematics_->info();
    if (robot_info.num_dof != static_cast<int>(robot_model_.joint_count) ||
        robot_info.num_tool_frames != static_cast<int>(robot_model_.link_count)) {
      throw std::runtime_error("cuRobo runtime dimensions do not match robot sphere asset");
    }
    for (std::uint32_t index = 0; index < robot_model_.joint_count; ++index) {
      if (robot_kinematics_->joint_name(static_cast<int>(index)) !=
          robot_model_.joint_names[index]) {
        throw std::runtime_error("cuRobo runtime joint order mismatch");
      }
    }
    for (std::uint32_t index = 0; index < robot_model_.link_count; ++index) {
      if (robot_kinematics_->tool_frame_name(static_cast<int>(index)) !=
          robot_model_.link_names[index]) {
        throw std::runtime_error("cuRobo runtime link order mismatch");
      }
    }
    host_robot_state_.allocate((robot_model_.joint_count + 16 + 4 + 1) * sizeof(float));
    float* initial_state = host_robot_state_.as<float>();
    std::fill(initial_state, initial_state + robot_model_.joint_count + 16 + 4 + 1, 0.0F);
    for (int axis = 0; axis < 4; ++axis) {
      initial_state[robot_model_.joint_count + axis * 4 + axis] = 1.0F;
    }
    device_robot_state_.allocate(host_robot_state_.bytes);
    device_reference_spheres_.allocate(robot_model_.reference_spheres.size() * sizeof(float));
    device_link_sphere_map_.allocate(robot_model_.link_sphere_map.size() * sizeof(std::int16_t));
    device_robot_link_positions_.allocate(robot_model_.link_count * 3 * sizeof(float));
    device_robot_link_quaternions_.allocate(robot_model_.link_count * 4 * sizeof(float));
    device_robot_link_jacobians_.allocate(robot_model_.link_count * 6 * robot_model_.joint_count *
                                          sizeof(float));
    device_transformed_spheres_.allocate(robot_model_.sphere_count * 4 * sizeof(float));
    device_robot_geometry_mask_.allocate(kModelHeight * kModelWidth);
    auto copy_static = [](DeviceBuffer& destination, const auto& source, const char* label) {
      check_cuda(
          cudaMemcpy(destination.pointer, source.data(),
                     source.size() * sizeof(typename std::decay_t<decltype(source)>::value_type),
                     cudaMemcpyHostToDevice),
          label);
    };
    copy_static(device_reference_spheres_, robot_model_.reference_spheres,
                "copy cuRobo reference spheres");
    copy_static(device_link_sphere_map_, robot_model_.link_sphere_map, "copy cuRobo sphere map");

    perception_ = std::make_unique<scenefields::neural::SharedBundle>(perception_directory_, 1);
    if (!prior_only_) perception_without_prior_ = std::make_unique<scenefields::neural::SharedBundle>(
        perception_directory_, 1, scenefields::neural::RobotPriorMode::WithoutPrior);
    bind_tensors();
    enqueue_robot_sphere_mask();
    check_cuda(cudaStreamSynchronize(stream_), "initialize robot sphere mask");
    if (enable_cuda_graph_) {
      active_with_prior_ = true;
      capture_graph(false);
      capture_device_graph();
      if (perception_without_prior_) {
        active_with_prior_ = false;
        capture_graph(false);
        capture_device_graph();
      }
    }
    reset_tracker_unlocked();
    reset_depth_history_unlocked();
    check_cuda(cudaStreamSynchronize(stream_), "reset temporal state");
  }

  ~NativeRuntime() { cleanup_resources(); }

 private:
  void cleanup_resources() noexcept {
    native::finish_stream(stream_);
    if (perception_) perception_->finish();
    refresh_.clear();
    if (perception_without_prior_) perception_without_prior_->finish();
    for (auto& graphs : mode_graphs_) {
      if (graphs.offline_exec) cudaGraphExecDestroy(graphs.offline_exec);
      if (graphs.offline) cudaGraphDestroy(graphs.offline);
      if (graphs.camera_exec) cudaGraphExecDestroy(graphs.camera_exec);
      if (graphs.camera) cudaGraphDestroy(graphs.camera);
      if (graphs.device_exec) cudaGraphExecDestroy(graphs.device_exec);
      if (graphs.device) cudaGraphDestroy(graphs.device);
    }
    if (start_event_ != nullptr) {
      cudaEventDestroy(start_event_);
    }
    if (end_event_ != nullptr) {
      cudaEventDestroy(end_event_);
    }
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

 public:
  NativeRuntime(const NativeRuntime&) = delete;
  NativeRuntime& operator=(const NativeRuntime&) = delete;

  CaptureResult infer_offline(HostView<std::uint8_t> left, HostView<std::uint8_t> right,
                              HostView<float> joints, HostView<float> transform,
                              HostView<float> intrinsics) {
    std::lock_guard<std::mutex> lock(mutex_);
    copy_rgb_input(left, host_left_rgb_, "left_rgb");
    copy_rgb_input(right, host_right_rgb_, "right_rgb");
    prepare_robot_state(joints, transform, intrinsics, false);
    CaptureResult result;
    result.runtime_ms = execute(false);
    result.buffers = cuda_buffers_unlocked();
    result.inference_completed_timestamp_ns = monotonic_time_ns();
    return result;
  }
  CaptureResult infer_cuda(HostView<float> robot_joints, HostView<float> camera_from_base,
                           HostView<float> intrinsics) {
    std::lock_guard<std::mutex> lock(mutex_);
    prepare_robot_state(robot_joints, camera_from_base, intrinsics, false);
    float milliseconds = 0.0F;
    {
      milliseconds = execute_device();
    }
    CaptureResult output;
    output.runtime_ms = milliseconds;
    output.buffers = cuda_buffers_unlocked();
    return output;
  }

  void open_camera(const std::string& device, const std::string& calibration_map, int fps,
                   std::shared_ptr<RawStereoQueue> raw_stereo = {}) {
    std::lock_guard<std::mutex> lock(mutex_);
    calibration_ = load_calibration_maps(calibration_map);
    const std::size_t map_bytes = calibration_.left_xy.size() * sizeof(float);
    device_left_map_.allocate(map_bytes);
    device_right_map_.allocate(map_bytes);
    check_cuda(cudaMemcpy(device_left_map_.pointer, calibration_.left_xy.data(), map_bytes,
                          cudaMemcpyHostToDevice),
               "copy left rectification map");
    check_cuda(cudaMemcpy(device_right_map_.pointer, calibration_.right_xy.data(), map_bytes,
                          cudaMemcpyHostToDevice),
               "copy right rectification map");
    device_camera_source_pointer_.allocate(sizeof(const std::uint8_t*));
    device_camera_left_rgb_.allocate(kRgbElements);
    camera_ = std::make_unique<V4L2Camera>(device, calibration_.source_eye_width * 2,
                                           calibration_.source_height, fps, std::move(raw_stereo));
    device_camera_yuyv_.allocate(camera_->frame_bytes());
    check_cuda(cudaMemsetAsync(device_camera_yuyv_.pointer, 0, device_camera_yuyv_.bytes, stream_),
               "initialize camera GPU frame");
    const auto* gpu_source = device_camera_yuyv_.as<std::uint8_t>();
    check_cuda(cudaMemcpy(device_camera_source_pointer_.pointer, &gpu_source, sizeof(gpu_source),
                          cudaMemcpyHostToDevice), "bind camera GPU frame");
    reset_depth_history_unlocked();
    if (enable_cuda_graph_) {
      const bool saved_mode = active_with_prior_;
      active_with_prior_ = true;
      capture_graph(true);
      if (perception_without_prior_) {
        active_with_prior_ = false;
        capture_graph(true);
      }
      active_with_prior_ = saved_mode;
    }
    reset_depth_history_unlocked();
    camera_->start();
    reset_tracker_unlocked();
    check_cuda(cudaStreamSynchronize(stream_), "reset camera object tracker");
  }

  CaptureResult capture(HostView<float> robot_joints, HostView<float> camera_from_base,
                        HostView<float> intrinsics) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!camera_) {
      throw std::runtime_error("open_camera() must be called before capture()");
    }
    prepare_robot_state(robot_joints, camera_from_base, intrinsics, true);
    float milliseconds = 0.0F;
    CapturedFrame frame;
    bool frame_outstanding = false;
    std::uint64_t consumer_wait_started_ns = 0;
    std::uint64_t usb_read_ns = 0;
    std::uint64_t consumer_acquired_ns = 0;
    std::uint64_t completed_ns = 0;
    try {
      consumer_wait_started_ns = monotonic_time_ns();
      frame = camera_->acquire_latest_frame();
      consumer_acquired_ns = monotonic_time_ns();
      usb_read_ns = frame.usb_read_timestamp_ns;
      frame_outstanding = true;
      camera_host_frame_ = frame.host_address;
      milliseconds = execute(true);
      completed_ns = monotonic_time_ns();
      camera_->requeue_frame(frame.buffer_index);
      frame_outstanding = false;
      camera_host_frame_ = nullptr;
    } catch (...) {
      const std::exception_ptr failure = std::current_exception();
      camera_host_frame_ = nullptr;
      if (frame_outstanding) {
        native::finish_stream(stream_);
        try {
          camera_->requeue_frame(frame.buffer_index);
        } catch (...) {
        }
      }
      std::rethrow_exception(failure);
    }
    CaptureResult output;
    output.runtime_ms = milliseconds;
    output.capture_timestamp_ns = {frame.timestamp_ns};
    output.capture_sequence = {frame.sequence};
    output.capture_timestamp_monotonic = frame.timestamp_monotonic;
    output.capture_timestamp_source_soe = frame.timestamp_source_start_of_exposure;
    output.usb_read_timestamp_ns = usb_read_ns;
    output.usb_frame_wait_ms =
        consumer_acquired_ns >= consumer_wait_started_ns
            ? static_cast<double>(consumer_acquired_ns - consumer_wait_started_ns) / 1000000.0
            : -1.0;
    output.usb_queue_age_ms =
        consumer_acquired_ns >= usb_read_ns
            ? static_cast<double>(consumer_acquired_ns - usb_read_ns) / 1000000.0
            : -1.0;
    output.usb_queue_dropped_total = {frame.capture_queue_dropped_total};
    output.usb_read_to_inference_ms =
        completed_ns >= usb_read_ns ? static_cast<double>(completed_ns - usb_read_ns) / 1000000.0
                                    : -1.0;
    output.inference_completed_timestamp_ns = completed_ns;
    output.buffers = cuda_buffers_unlocked();
    return output;
  }

  void close_camera() {
    std::lock_guard<std::mutex> lock(mutex_);
    camera_.reset();
    reset_depth_history_unlocked();
  }

  void reset_tracker() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_tracker_unlocked();
    check_cuda(cudaStreamSynchronize(stream_), "reset object tracker");
  }

  void reset_depth_history() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_depth_history_unlocked();
    check_cuda(cudaStreamSynchronize(stream_), "reset depth history");
  }

  void configure_foundation_refresh(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    refresh_.configure(fs::absolute(path));
  }
  void request_foundation_refresh(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    refresh_.request(enabled);
  }
  std::tuple<std::uint64_t, float, bool> foundation_refresh_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    return refresh_.stats();
  }

  void set_tracker_config(int maximum_missed_frames, int focused_maximum_missed_frames,
                          float base_center_distance, float maximum_center_distance,
                          float minimum_feature_similarity, int focused_track_id) {
    if (maximum_missed_frames < 0 || focused_maximum_missed_frames < 0) {
      throw std::invalid_argument("Tracker retention frames must be non-negative");
    }
    if (focused_maximum_missed_frames < maximum_missed_frames) {
      throw std::invalid_argument("Focused tracker retention must be at least ordinary retention");
    }
    if (!std::isfinite(base_center_distance) || base_center_distance <= 0.0F ||
        !std::isfinite(maximum_center_distance) || maximum_center_distance < base_center_distance) {
      throw std::invalid_argument("Tracker center distances must satisfy 0 < base <= maximum");
    }
    if (!std::isfinite(minimum_feature_similarity) || minimum_feature_similarity < -1.0F ||
        minimum_feature_similarity > 1.0F) {
      throw std::invalid_argument("Tracker feature similarity must be in [-1, 1]");
    }
    std::lock_guard<std::mutex> lock(mutex_);
    tracker_config_.maximum_missed_frames = maximum_missed_frames;
    tracker_config_.focused_maximum_missed_frames = focused_maximum_missed_frames;
    tracker_config_.focused_track_id = focused_track_id;
    tracker_config_.base_center_distance = base_center_distance;
    tracker_config_.maximum_center_distance = maximum_center_distance;
    tracker_config_.minimum_feature_similarity = minimum_feature_similarity;
    tracking_state_->set_tracker_configuration(tracker_config_, stream_);
    check_cuda(cudaStreamSynchronize(stream_), "update neural perception tracker configuration");
  }



  std::vector<std::string> robot_joint_names() const { return robot_model_.joint_names; }
  CalibrationMaps calibration() const { return calibration_; }
  DeviceTensor robot_sphere_mask_fullres() const {
    return cuda_buffer_descriptor(device_sphere_mask_fullres_.pointer, {kModelHeight, kModelWidth},
                                  "uint8", kPixels);
  }

  BufferSet cuda_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cuda_buffers_unlocked();
  }

  std::uintptr_t cuda_stream() const { return reinterpret_cast<std::uintptr_t>(stream_); }

  bool cuda_graph_enabled() const { return enable_cuda_graph_; }

 private:
  scenefields::neural::SharedBundle& active_perception() {
    return active_with_prior_ ? *perception_ : *perception_without_prior_;
  }
  void select_prior_mode(bool present) {
    if (!present && prior_only_) throw std::invalid_argument("Pick/place requires a robot sphere prior");
    if (active_with_prior_ != present) {
      reset_tracker_unlocked();
      reset_depth_history_unlocked();
    }
    active_with_prior_ = present;
  }
  void bind_tensors() {
    const scenefields::neural::SharedBundle::Buffers buffers = {device_left_model_.pointer, device_right_model_.pointer, device_disparity_.pointer, device_sphere_model_.pointer, device_cradio_.pointer,
        device_object_p4_.pointer, device_robot_p4_.pointer, device_quality_logits_.pointer, device_candidate_boxes_.pointer,
        device_robot_box_.pointer, device_robot_score_.pointer, device_network_object_boxes_.pointer,
        device_network_mask_boxes_.pointer, device_network_mask_logits_.pointer,
        device_robot_mask_box_.pointer, device_robot_roi_logits_.pointer, device_mask_p8_.pointer};
    perception_->bind(buffers);
    if (perception_without_prior_) perception_without_prior_->bind(buffers);
  }

  void copy_rgb_input(HostView<std::uint8_t> input, PinnedBuffer& destination, const char* name) {
    auto array = input;
    if (!array || array.ndim() != 3 || array.shape(0) != kModelHeight ||
        array.shape(1) != kModelWidth || array.shape(2) != 3) {
      throw std::invalid_argument(std::string(name) + " must be contiguous uint8 HxWx3 at 720x1280");
    }
    std::memcpy(destination.pointer, array.data(), kRgbElements);
  }

  void prepare_robot_state(const HostView<float>& robot_joints,
                           const HostView<float>& camera_from_base,
                           const HostView<float>& intrinsics, bool allow_calibration_intrinsics) {
    float* state = host_robot_state_.as<float>();
    const int enabled_index = static_cast<int>(robot_model_.joint_count) + 16 + 4;
    if (robot_joints.empty()) {
      select_prior_mode(false);
      state[enabled_index] = 0.0F;
      return;
    }
    auto joints = robot_joints;
    if (!joints || joints.ndim() != 1 ||
        joints.size() != static_cast<std::int64_t>(robot_model_.joint_count)) {
      throw std::invalid_argument("robot_joints must match the exported robot-model joint order");
    }
    const float* q_source = joints.data();
    for (std::uint32_t index = 0; index < robot_model_.joint_count; ++index) {
      if (!std::isfinite(q_source[index])) {
        throw std::invalid_argument("robot_joints contains a non-finite value");
      }
      state[index] = q_source[index];
    }
    // Global camera calibration needs measured FK before a camera pose exists.
    // Keep the joints for FK while selecting inference without a sphere prior.
    if (camera_from_base.empty()) {
      select_prior_mode(false);
      state[enabled_index] = 0.0F;
      return;
    }
    auto transform = camera_from_base;
    if (!transform || transform.ndim() != 2 || transform.shape(0) != 4 || transform.shape(1) != 4) {
      throw std::invalid_argument("camera_from_base must be a row-major 4x4 matrix");
    }
    const float* transform_source = transform.data();
    if (std::abs(transform_source[12]) > 1e-5F || std::abs(transform_source[13]) > 1e-5F ||
        std::abs(transform_source[14]) > 1e-5F || std::abs(transform_source[15] - 1.0F) > 1e-5F) {
      throw std::invalid_argument("camera_from_base must have homogeneous last row [0,0,0,1]");
    }
    for (int index = 0; index < 16; ++index) {
      if (!std::isfinite(transform_source[index])) {
        throw std::invalid_argument("camera_from_base contains a non-finite value");
      }
      state[robot_model_.joint_count + index] = transform_source[index];
    }

    std::array<float, 4> camera_intrinsics{};
    if (intrinsics.empty()) {
      if (!allow_calibration_intrinsics || calibration_.fx <= 0.0 || calibration_.fy <= 0.0) {
        throw std::invalid_argument("intrinsics are required for offline robot-sphere projection");
      }
      camera_intrinsics = {static_cast<float>(calibration_.fx), static_cast<float>(calibration_.fy),
                           static_cast<float>(calibration_.cx),
                           static_cast<float>(calibration_.cy)};
    } else {
      auto values = intrinsics;
      if (!values) {
        throw std::invalid_argument("intrinsics must be float-convertible");
      }
      if (values.ndim() == 1 && values.size() == 4) {
        std::copy(values.data(), values.data() + 4, camera_intrinsics.begin());
      } else if (values.ndim() == 2 && values.shape(0) == 3 && values.shape(1) == 3) {
        const float* matrix = values.data();
        camera_intrinsics = {matrix[0], matrix[4], matrix[2], matrix[5]};
      } else {
        throw std::invalid_argument("intrinsics must be [fx,fy,cx,cy] or a 3x3 camera matrix");
      }
    }
    if (!(camera_intrinsics[0] > 0.0F) || !(camera_intrinsics[1] > 0.0F)) {
      throw std::invalid_argument("intrinsics fx and fy must be positive");
    }
    for (const float value : camera_intrinsics) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("intrinsics contains a non-finite value");
      }
    }
    std::copy(camera_intrinsics.begin(), camera_intrinsics.end(),
              state + robot_model_.joint_count + 16);
    select_prior_mode(true);
    state[enabled_index] = 1.0F;
  }

  void enqueue_robot_sphere_mask() {
    check_cuda(cudaMemcpyAsync(device_robot_state_.pointer, host_robot_state_.pointer,
                               host_robot_state_.bytes, cudaMemcpyHostToDevice, stream_),
               "copy robot state");
    robot_kinematics_->forward(device_robot_state_.as<float>(),
                               device_robot_link_positions_.as<float>(),
                               device_robot_link_quaternions_.as<float>(),
                               device_robot_link_jacobians_.as<float>(), 1, 1, stream_);
    launch_robot_sphere_mask_from_link_poses(
        device_robot_state_.as<float>(), device_robot_link_positions_.as<float>(),
        device_robot_link_quaternions_.as<float>(), device_reference_spheres_.as<float>(),
        device_link_sphere_map_.as<std::int16_t>(), device_transformed_spheres_.as<float>(),
        device_sphere_mask_fullres_.as<std::uint8_t>(), device_sphere_.as<__half>(),
        static_cast<int>(robot_model_.joint_count), static_cast<int>(robot_model_.link_count),
        static_cast<int>(robot_model_.sphere_count), kModelHeight, kModelWidth, stream_);
  }

  BufferSet cuda_buffers_unlocked() const {
    TensorSet inputs;
    inputs["robot_sphere"] =
        cuda_buffer_descriptor(device_sphere_model_.pointer, {1, kModelHeight / 2, kModelWidth / 2},
                               "float32", device_sphere_model_.bytes, true);
    inputs["left_rgb_fp16_nchw"] =
        cuda_buffer_descriptor(device_left_half_.pointer, {1, 3, kModelHeight, kModelWidth},
                               "float16", device_left_half_.bytes, true);
    inputs["right_rgb_fp16_nchw"] =
        cuda_buffer_descriptor(device_right_half_.pointer, {1, 3, kModelHeight, kModelWidth},
                               "float16", device_right_half_.bytes, true);

    TensorSet outputs;
    if (device_transformed_spheres_.pointer) {
      outputs["robot_spheres_base"] = cuda_buffer_descriptor(
          device_transformed_spheres_.pointer, {static_cast<int>(robot_model_.sphere_count), 4},
          "float32", device_transformed_spheres_.bytes, false);
    }
    outputs["disparity_fullres"] =
        cuda_buffer_descriptor(device_disparity_.pointer, {1, 1, kModelHeight, kModelWidth},
                               "float32", device_disparity_.bytes, false);
    outputs["depth_m"] =
        cuda_buffer_descriptor(device_depth_.pointer, {1, 1, kModelHeight, kModelWidth}, "float32",
                               device_depth_.bytes, false);
    outputs["object_boxes_xyxy"] =
        cuda_buffer_descriptor(device_object_boxes_.pointer, {1, kMaxObjects, 4}, "float32",
                               device_object_boxes_.bytes, false);
    outputs["object_mask_boxes_xyxy"] =
        cuda_buffer_descriptor(device_object_mask_boxes_.pointer, {1, kMaxObjects, 4}, "float32",
                               device_object_mask_boxes_.bytes, false);
    outputs["object_scores"] =
        cuda_buffer_descriptor(device_object_scores_.pointer, {1, kMaxObjects}, "float32",
                               device_object_scores_.bytes, false);
    outputs["object_valid_int32"] = cuda_buffer_descriptor(
        device_object_valid_.pointer, {1, kMaxObjects}, "int32", device_object_valid_.bytes, false);
    outputs["object_class_ids"] =
        cuda_buffer_descriptor(device_object_classes_.pointer, {1, kMaxObjects}, "int32",
                               device_object_classes_.bytes, false);
    outputs["object_track_ids"] =
        cuda_buffer_descriptor(tracking_state_->detection_track_ids(0), {1, kMaxObjects}, "int32",
                               kMaxObjects * sizeof(std::int32_t), false);
    outputs["object_tracking_descriptors"] = cuda_buffer_descriptor(
        tracking_state_->detection_descriptors(0), {1, kMaxObjects, kTrackDescriptorElements},
        "float32", kMaxObjects * kTrackDescriptorElements * sizeof(float), false);
    outputs["robot_boxes_xyxy"] = cuda_buffer_descriptor(device_robot_box_.pointer, {1, 1, 4},
                                                         "float32", device_robot_box_.bytes, false);
    outputs["robot_scores"] = cuda_buffer_descriptor(device_robot_score_.pointer, {1, 1}, "float32",
                                                     device_robot_score_.bytes, false);
    outputs["robot_mask_boxes_xyxy"] = cuda_buffer_descriptor(
        device_robot_mask_box_.pointer, {1, 1, 4}, "float32", device_robot_mask_box_.bytes, false);
    outputs["object_mask_roi_probabilities"] = cuda_buffer_descriptor(
        device_object_probabilities_.pointer, {1, kMaxObjects, kRoiSize, kRoiSize}, "float32",
        device_object_probabilities_.bytes, false);
    outputs["object_mask_roi_logits"] = cuda_buffer_descriptor(
        device_object_mask_logits_.pointer, {1, kMaxObjects, kRoiSize, kRoiSize}, "float32",
        device_object_mask_logits_.bytes, false);
    outputs["robot_geometry_mask"] =
        cuda_buffer_descriptor(device_robot_geometry_mask_.pointer, {1, kModelHeight, kModelWidth},
                               "uint8", device_robot_geometry_mask_.bytes, false);
    outputs["robot_mask_fullres_probabilities"] =
        cuda_buffer_descriptor(device_robot_probability_.pointer, {1, kModelHeight, kModelWidth},
                               "float32", device_robot_probability_.bytes, false);
    outputs["robot_mask_fullres_logits"] =
        cuda_buffer_descriptor(device_robot_fullres_logits_.pointer, {1, kModelHeight, kModelWidth},
                               "float32", device_robot_fullres_logits_.bytes, false);
    outputs["robot_sphere_mask_fp16"] =
        cuda_buffer_descriptor(device_sphere_.pointer, {1, kModelHeight / 2, kModelWidth / 2},
                               "float16", device_sphere_.bytes, false);
    outputs["inference_robot_state"] = cuda_buffer_descriptor(
        device_robot_state_.pointer, {static_cast<int>(device_robot_state_.bytes / sizeof(float))},
        "float32", device_robot_state_.bytes, false);
    outputs["robot_link_positions"] = cuda_buffer_descriptor(
        device_robot_link_positions_.pointer, {static_cast<int>(robot_model_.link_count), 3},
        "float32", device_robot_link_positions_.bytes, false);
    outputs["robot_link_quaternions"] = cuda_buffer_descriptor(
        device_robot_link_quaternions_.pointer, {static_cast<int>(robot_model_.link_count), 4},
        "float32", device_robot_link_quaternions_.bytes, false);
    const DeviceBuffer& presentation_rgb =
        device_camera_left_rgb_.pointer != nullptr ? device_camera_left_rgb_ : device_left_rgb_;
    outputs["left_rgb"] =
        cuda_buffer_descriptor(presentation_rgb.pointer, {kModelHeight, kModelWidth, 3}, "uint8",
                               presentation_rgb.bytes, false);

    BufferSet result;
    result.inputs = std::move(inputs);
    result.outputs = std::move(outputs);
    result.stream = reinterpret_cast<std::uintptr_t>(stream_);

    return result;
  }

  void enqueue_engines() {
    active_perception().enqueue_core(stream_);
    launch_select_object_detections(
        device_quality_logits_.as<float>(), device_candidate_boxes_.as<float>(),
        device_candidate_scores_.as<float>(), device_block_top_scores_.as<float>(),
        device_block_top_indices_.as<std::int32_t>(), device_network_object_boxes_.as<float>(),
        device_object_scores_.as<float>(), device_object_valid_.as<std::int32_t>(),
        device_object_classes_.as<std::int32_t>(), kModelHeight, kModelWidth, kNetworkObjects,
        0.05F, stream_, detection_regions_.data());
    active_perception().enqueue_masks(stream_);
    launch_pack_object_detections(
        device_network_object_boxes_.as<float>(), device_network_mask_boxes_.as<float>(),
        device_network_mask_logits_.as<float>(), device_object_boxes_.as<float>(),
        device_object_mask_boxes_.as<float>(), device_object_scores_.as<float>(),
        device_object_valid_.as<std::int32_t>(), device_object_classes_.as<std::int32_t>(),
        device_object_mask_logits_.as<float>(), device_object_probabilities_.as<float>(), 1,
        stream_, detection_regions_.data());
    launch_paste_roi_mask(device_robot_roi_logits_.as<float>(), device_robot_mask_box_.as<float>(),
                          device_robot_score_.as<float>(), device_robot_fullres_logits_.as<float>(),
                          device_robot_probability_.as<float>(), kRobotRoiSize, kRobotRoiSize, kModelHeight,
                          kModelWidth, stream_);
    robot_mask_dilation_.apply(device_robot_probability_.as<float>(),
                               device_robot_fullres_logits_.as<float>(), stream_);
    refresh_.enqueue(device_left_model_.as<float>(), device_right_model_.as<float>(),
                     device_disparity_.as<float>(), 1, stream_);
    if (device_left_map_.pointer)
      launch_mask_invalid_rectification(device_disparity_.as<float>(),
          device_left_map_.as<float>(), device_right_map_.as<float>(), kPixels,
          calibration_.source_eye_width, calibration_.source_height, stream_);
    launch_disparity_to_depth_candidates(
        device_disparity_.as<float>(), device_depth_candidates_.as<float>(),
        device_depth_valid_.as<std::uint8_t>(), kModelHeight, kModelWidth,
        static_cast<float>(calibration_.fx * calibration_.baseline_m), kDepthMinimumMeters,
        kDepthMaximumMeters, kMinimumDisparityPixels, kDisparityEdgeThresholdPixels,
        kFlyingPixelTolerance, stream_);
    // Preserve deployed Ada depth: rejected candidates feed temporal filtering
    // directly, without bilateral spatial smoothing.
    check_cuda(cudaMemcpyAsync(device_depth_.pointer, device_depth_candidates_.pointer,
                               kPixels * sizeof(float), cudaMemcpyDeviceToDevice, stream_),
               "copy unsmoothed depth");
    depth_state_->filter_depth(0, device_depth_.as<float>(), stream_);
    launch_depth_sphere_mask(
        device_transformed_spheres_.as<float>(), static_cast<int>(robot_model_.sphere_count),
        device_robot_state_.as<float>() + robot_model_.joint_count,
        device_robot_state_.as<float>() + robot_model_.joint_count + 16, 4,
        device_depth_.as<float>(), 1, kModelHeight, kModelWidth, kPerceptionSpherePadding,
        device_robot_state_.as<float>() + robot_model_.joint_count + 20,
        device_robot_geometry_mask_.as<std::uint8_t>(), stream_);
    launch_robot_base_cuboid_mask(device_robot_state_.as<float>() + robot_model_.joint_count,
                                  device_robot_state_.as<float>() + robot_model_.joint_count + 16,
                                  device_robot_state_.as<float>() + robot_model_.joint_count + 20,
                                  kModelHeight, kModelWidth, device_robot_probability_.as<float>(),
                                  device_robot_fullres_logits_.as<float>(),
                                  device_robot_geometry_mask_.as<std::uint8_t>(), stream_);
    tracking_state_->track(
        0, device_object_boxes_.as<float>(), device_object_mask_boxes_.as<float>(),
        device_object_valid_.as<std::int32_t>(), device_object_classes_.as<std::int32_t>(),
        device_cradio_.as<float>(), device_object_probabilities_.as<float>(), stream_);
  }

  void reset_tracker_unlocked() { tracking_state_->reset(stream_); }

  void reset_depth_history_unlocked() { depth_state_->reset(stream_); }

  void enqueue_device_pipeline() {
    enqueue_robot_sphere_mask();
    launch_half_to_float(device_left_half_.as<__half>(), device_left_model_.as<float>(),
                         kRgbElements, stream_);
    launch_half_to_float(device_right_half_.as<__half>(), device_right_model_.as<float>(),
                         kRgbElements, stream_);
    launch_half_to_float(device_sphere_.as<__half>(), device_sphere_model_.as<float>(),
                         kSphereElements, stream_);
    enqueue_engines();
    check_cuda(cudaGetLastError(), "CUDA-buffer pipeline launch");
  }

  void enqueue_output_copies() {
    auto copy = [this](void* host, const void* device, std::size_t bytes) {
      check_cuda(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream_),
                 "cudaMemcpyAsync output");
    };
    copy(host_depth_.pointer, device_depth_.pointer, host_depth_.bytes);
    copy(host_object_boxes_.pointer, device_object_boxes_.pointer, host_object_boxes_.bytes);
    copy(host_object_scores_.pointer, device_object_scores_.pointer, host_object_scores_.bytes);
    copy(host_object_valid_.pointer, device_object_valid_.pointer, host_object_valid_.bytes);
    copy(host_object_classes_.pointer, device_object_classes_.pointer, host_object_classes_.bytes);
    copy(host_robot_box_.pointer, device_robot_box_.pointer, host_robot_box_.bytes);
    copy(host_robot_score_.pointer, device_robot_score_.pointer, host_robot_score_.bytes);
    copy(host_object_probabilities_.pointer, device_object_probabilities_.pointer,
         host_object_probabilities_.bytes);
    copy(host_robot_probability_.pointer, device_robot_probability_.pointer,
         host_robot_probability_.bytes);
  }

  void enqueue_pipeline(bool camera) {
    if (camera) {
      launch_rectify_yuyv_stereo(
          device_camera_source_pointer_.as<const std::uint8_t*>(), calibration_.source_eye_width,
          calibration_.source_height, device_left_map_.as<float>(), device_right_map_.as<float>(),
          device_camera_left_rgb_.as<std::uint8_t>(), device_left_half_.as<__half>(),
          device_right_half_.as<__half>(), kModelHeight, kModelWidth, stream_);
    } else {
      check_cuda(cudaMemcpyAsync(device_left_rgb_.pointer, host_left_rgb_.pointer,
                                 host_left_rgb_.bytes, cudaMemcpyHostToDevice, stream_),
                 "copy left RGB");
      check_cuda(cudaMemcpyAsync(device_right_rgb_.pointer, host_right_rgb_.pointer,
                                 host_right_rgb_.bytes, cudaMemcpyHostToDevice, stream_),
                 "copy right RGB");
      launch_rgb_u8_to_half_nchw(device_left_rgb_.as<std::uint8_t>(),
                                 device_left_half_.as<__half>(), kModelHeight, kModelWidth,
                                 stream_);
      launch_rgb_u8_to_half_nchw(device_right_rgb_.as<std::uint8_t>(),
                                 device_right_half_.as<__half>(), kModelHeight, kModelWidth,
                                 stream_);
    }
    enqueue_robot_sphere_mask();
    launch_half_to_float(device_left_half_.as<__half>(), device_left_model_.as<float>(),
                         kRgbElements, stream_);
    launch_half_to_float(device_right_half_.as<__half>(), device_right_model_.as<float>(),
                         kRgbElements, stream_);
    launch_half_to_float(device_sphere_.as<__half>(), device_sphere_model_.as<float>(),
                         kSphereElements, stream_);
    enqueue_engines();
    if (!camera) {
      enqueue_output_copies();
    }
    check_cuda(cudaGetLastError(), "native pipeline launch");
  }

  void capture_graph(bool camera) {
    cudaGraph_t* graph = camera ? &graphs().camera : &graphs().offline;
    cudaGraphExec_t* graph_exec = camera ? &graphs().camera_exec : &graphs().offline_exec;
    enqueue_pipeline(camera);
    check_cuda(cudaStreamSynchronize(stream_), "native pipeline warmup");
    check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal),
               "cudaStreamBeginCapture");
    enqueue_pipeline(camera);
    check_cuda(cudaStreamEndCapture(stream_, graph), "cudaStreamEndCapture");
    check_cuda(cudaGraphInstantiate(graph_exec, *graph, 0), "cudaGraphInstantiate");
  }

  void capture_device_graph() {
    enqueue_device_pipeline();
    check_cuda(cudaStreamSynchronize(stream_), "CUDA-buffer pipeline warmup");
    check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal),
               "cudaStreamBeginCapture(device)");
    enqueue_device_pipeline();
    check_cuda(cudaStreamEndCapture(stream_, &graphs().device), "cudaStreamEndCapture(device)");
    check_cuda(cudaGraphInstantiate(&graphs().device_exec, graphs().device, 0),
               "cudaGraphInstantiate(device)");
  }

  float execute(bool camera) {
    const bool refreshing = refresh_.begin();
    if (refreshing) depth_state_->reset(stream_);
    check_cuda(cudaEventRecord(start_event_, stream_), "cudaEventRecord(start)");
    if (camera) {
      if (camera_host_frame_ == nullptr) throw std::runtime_error("Missing captured camera frame");
      // V4L2 rotates pinned host buffers. Upload the held frame on the inference
      // stream before replaying the graph, whose rectifier reads a fixed GPU buffer.
      // The end event completes the copy and inference before the frame is requeued.
      check_cuda(cudaMemcpyAsync(device_camera_yuyv_.pointer, camera_host_frame_,
                                 device_camera_yuyv_.bytes, cudaMemcpyHostToDevice, stream_),
                 "copy camera frame to GPU");
    }
    cudaGraphExec_t graph_exec = camera ? graphs().camera_exec : graphs().offline_exec;
    if (enable_cuda_graph_ && !refreshing) {
      if (graph_exec == nullptr) {
        throw std::runtime_error("Requested CUDA Graph has not been captured");
      }
      check_cuda(cudaGraphLaunch(graph_exec, stream_), "cudaGraphLaunch");
    } else {
      enqueue_pipeline(camera);
    }
    refresh_.preserve_depth(device_depth_.as<float>(), 1, stream_);
    check_cuda(cudaEventRecord(end_event_, stream_), "cudaEventRecord(end)");
    check_cuda(cudaEventSynchronize(end_event_), "cudaEventSynchronize");
    refresh_.finish();
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, start_event_, end_event_),
               "cudaEventElapsedTime");
    return milliseconds;
  }

  float execute_device() {
    const bool refreshing = refresh_.begin();
    if (refreshing) depth_state_->reset(stream_);
    check_cuda(cudaEventRecord(start_event_, stream_), "cudaEventRecord(device start)");
    if (enable_cuda_graph_ && !refreshing) {
      if (graphs().device_exec == nullptr) {
        throw std::runtime_error("CUDA-buffer graph has not been captured");
      }
      check_cuda(cudaGraphLaunch(graphs().device_exec, stream_), "cudaGraphLaunch(device)");
    } else {
      enqueue_device_pipeline();
    }
    refresh_.preserve_depth(device_depth_.as<float>(), 1, stream_);
    check_cuda(cudaEventRecord(end_event_, stream_), "cudaEventRecord(device end)");
    check_cuda(cudaEventSynchronize(end_event_), "cudaEventSynchronize(device)");
    refresh_.finish();
    float milliseconds = 0.0F;
    check_cuda(cudaEventElapsedTime(&milliseconds, start_event_, end_event_),
               "cudaEventElapsedTime(device)");
    return milliseconds;
  }

  fs::path perception_directory_;
  FoundationRefresh refresh_;
  bool enable_cuda_graph_{true};
  bool prior_only_{false};
  bool active_with_prior_{true};
  RobotKinematicsModel robot_model_;
  std::unique_ptr<curobo::robot::Kinematics> robot_kinematics_;
  mutable std::mutex mutex_;
  std::unique_ptr<scenefields::neural::SharedBundle> perception_;
  std::unique_ptr<scenefields::neural::SharedBundle> perception_without_prior_;

  cudaStream_t stream_{nullptr};
  cudaEvent_t start_event_{nullptr};
  cudaEvent_t end_event_{nullptr};
  struct ModeGraphs {
    cudaGraph_t offline{}, camera{}, device{};
    cudaGraphExec_t offline_exec{}, camera_exec{}, device_exec{};
  };
  std::array<ModeGraphs, 2> mode_graphs_{};
  ModeGraphs& graphs() { return mode_graphs_[active_with_prior_ ? 0 : 1]; }

  PinnedBuffer host_left_rgb_;
  PinnedBuffer host_right_rgb_;
  PinnedBuffer host_depth_;
  PinnedBuffer host_object_boxes_;
  PinnedBuffer host_object_scores_;
  PinnedBuffer host_object_valid_;
  PinnedBuffer host_object_classes_;
  PinnedBuffer host_robot_box_;
  PinnedBuffer host_robot_score_;
  PinnedBuffer host_object_probabilities_;
  PinnedBuffer host_robot_probability_;
  PinnedBuffer host_sphere_mask_fullres_;
  PinnedBuffer host_robot_state_;

  DetectionRegions detection_regions_{1};
  RobotMaskDilation robot_mask_dilation_;
  DeviceBuffer device_left_rgb_;
  DeviceBuffer device_right_rgb_;
  DeviceBuffer device_left_half_;
  DeviceBuffer device_right_half_;
  DeviceBuffer device_left_model_;
  DeviceBuffer device_right_model_;
  DeviceBuffer device_sphere_;
  DeviceBuffer device_sphere_model_;
  DeviceBuffer device_sphere_mask_fullres_;
  DeviceBuffer device_robot_state_;
  DeviceBuffer device_reference_spheres_;
  DeviceBuffer device_link_sphere_map_;
  DeviceBuffer device_robot_link_positions_;
  DeviceBuffer device_robot_link_quaternions_;
  DeviceBuffer device_robot_link_jacobians_;
  DeviceBuffer device_transformed_spheres_;
  DeviceBuffer device_robot_geometry_mask_;
  DeviceBuffer device_disparity_;
  DeviceBuffer device_depth_candidates_;
  DeviceBuffer device_depth_valid_;
  DeviceBuffer device_depth_;
  DeviceBuffer device_cradio_;
  DeviceBuffer device_object_p4_;
  DeviceBuffer device_robot_p4_;
  DeviceBuffer device_mask_p8_;
  DeviceBuffer device_network_object_boxes_;
  DeviceBuffer device_network_mask_boxes_;
  DeviceBuffer device_network_mask_logits_;
  DeviceBuffer device_quality_logits_;
  DeviceBuffer device_candidate_boxes_;
  DeviceBuffer device_candidate_scores_;
  DeviceBuffer device_block_top_scores_;
  DeviceBuffer device_block_top_indices_;
  DeviceBuffer device_object_boxes_;
  DeviceBuffer device_object_mask_boxes_;
  DeviceBuffer device_object_scores_;
  DeviceBuffer device_object_valid_;
  DeviceBuffer device_object_classes_;
  DeviceBuffer device_robot_box_;
  DeviceBuffer device_robot_score_;
  DeviceBuffer device_robot_mask_box_;
  DeviceBuffer device_object_mask_logits_;
  DeviceBuffer device_robot_roi_logits_;
  DeviceBuffer device_robot_fullres_logits_;
  DeviceBuffer device_object_probabilities_;
  DeviceBuffer device_robot_probability_;
  std::unique_ptr<npr::TrackingState> tracking_state_;
  std::unique_ptr<npr::DepthTemporalState> depth_state_;
  npr::TrackerConfiguration tracker_config_{45, 300, -1, 0, 0.03F, 0.20F, 0.70F, 0.70F};

  CalibrationMaps calibration_;
  std::unique_ptr<V4L2Camera> camera_;
  const std::uint8_t* camera_host_frame_{nullptr};
  DeviceBuffer device_camera_yuyv_;
  DeviceBuffer device_camera_source_pointer_;
  DeviceBuffer device_camera_left_rgb_;
  DeviceBuffer device_left_map_;
  DeviceBuffer device_right_map_;
};


}  // namespace robot_deploy::native
