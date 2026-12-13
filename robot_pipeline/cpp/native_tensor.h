// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace robot_deploy::native {
class FailureCleanup {
 public:
  explicit FailureCleanup(std::function<void()> cleanup)
      : cleanup_(std::move(cleanup)), exceptions_(std::uncaught_exceptions()) {}
  ~FailureCleanup() {
    if (std::uncaught_exceptions() > exceptions_) cleanup_();
  }

 private:
  std::function<void()> cleanup_;
  int exceptions_;
};
inline void finish_stream(cudaStream_t stream) noexcept {
  if (!stream) return;
  cudaStreamCaptureStatus status{};
  if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
      status != cudaStreamCaptureStatusNone) {
    cudaGraph_t graph{};
    cudaStreamEndCapture(stream, &graph);
    if (graph) cudaGraphDestroy(graph);
  }
  cudaStreamSynchronize(stream);
}
// Internal, contiguous host input. It never performs a conversion or owns data.
template <class T>
class HostView {
 public:
  HostView() = default;
  HostView(const T* data, std::vector<std::int64_t> shape) : data_(data), shape_(std::move(shape)) {
    for (auto n : shape_)
      if (n <= 0) throw std::invalid_argument("Invalid host input extent");
  }
  const T* data() const { return data_; }
  std::int64_t size() const {
    return data_
               ? std::accumulate(shape_.begin(), shape_.end(), std::int64_t{1}, std::multiplies<>())
               : 0;
  }
  std::size_t nbytes() const { return size() * sizeof(T); }
  int ndim() const { return shape_.size(); }
  std::int64_t shape(int i) const { return shape_.at(i); }
  explicit operator bool() const { return data_ != nullptr; }
  bool empty() const { return !data_; }
  HostView row(int i) const {
    if (ndim() < 2 || i < 0 || i >= shape(0)) throw std::out_of_range("Host input row");
    auto s = shape_;
    s.erase(s.begin());
    return {data_ + i * size() / shape(0), std::move(s)};
  }

 private:
  const T* data_{nullptr};
  std::vector<std::int64_t> shape_;
};
struct DeviceTensor {
  const void* pointer{nullptr};
  std::vector<std::int64_t> shape;
  std::string dtype;
  std::size_t bytes{0};
  template <class T>
  const T* data() const {
    return static_cast<const T*>(pointer);
  }
};
using TensorSet = std::map<std::string, DeviceTensor>;
inline DeviceTensor cuda_buffer_descriptor(const void* p, std::vector<std::int64_t> s,
                                           const char* dtype, std::size_t bytes, bool = true) {
  return {p, std::move(s), dtype, bytes};
}
struct BufferSet {
  TensorSet inputs, outputs;
  std::uintptr_t stream{0};
};
struct CaptureResult {
  float runtime_ms{0};
  BufferSet buffers;
  std::vector<TensorSet> views;
  std::vector<std::uint64_t> capture_timestamp_ns, capture_sequence, usb_queue_dropped_total;
  bool capture_timestamp_monotonic{false}, capture_timestamp_source_soe{false};
  std::uint64_t usb_read_timestamp_ns{0}, inference_completed_timestamp_ns{0};
  double usb_frame_wait_ms{0}, usb_queue_age_ms{0}, usb_read_to_inference_ms{0};
};
inline void check_tensor(const DeviceTensor& t, const char* dtype, std::size_t bytes = 0) {
  if (!t.pointer || t.dtype != dtype || (bytes && t.bytes != bytes))
    throw std::invalid_argument("Invalid native device tensor");
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, t.pointer) != cudaSuccess ||
      attr.type != cudaMemoryTypeDevice)
    throw std::invalid_argument("Native device tensor must be CUDA device memory");
}
}  // namespace robot_deploy::native
