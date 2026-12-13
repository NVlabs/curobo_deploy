// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <robot_deploy/raw_stereo.h>
#include <memory>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace robot_deploy {

struct CapturedFrame {
  std::size_t buffer_index{0};
  const std::uint8_t* device_address{nullptr};
  const std::uint8_t* host_address{nullptr};  // Pinned; valid until requeue_frame().
  std::uint64_t usb_read_timestamp_ns{0};
  std::uint64_t timestamp_ns{0};
  std::uint32_t sequence{0};
  bool timestamp_monotonic{false};
  bool timestamp_source_start_of_exposure{false};
  std::uint64_t capture_queue_dropped_total{0};
};

class V4L2Camera {
 public:
  V4L2Camera(
      const std::string& device,
      int width,
      int height,
      int fps, std::shared_ptr<RawStereoQueue> raw_stereo = {});
  ~V4L2Camera();

  V4L2Camera(const V4L2Camera&) = delete;
  V4L2Camera& operator=(const V4L2Camera&) = delete;

  const std::uint8_t* device_address(std::size_t index) const;
  void start();
  CapturedFrame acquire_latest_frame(int timeout_ms = 2000);
  void requeue_frame(std::size_t index);
  int width() const { return width_; }
  int height() const { return height_; }
  std::size_t frame_bytes() const { return frame_bytes_; }

 private:
  struct DriverFrame {
    CapturedFrame frame;
    std::uint64_t frames_dropped{0};
  };

  struct Buffer {
    void* address{nullptr};
    const std::uint8_t* device_address{nullptr};
    std::size_t length{0};
    bool cuda_registered{false};
  };

  std::optional<DriverFrame> try_dequeue_driver_frame(int timeout_ms);
  void capture_loop() noexcept;
  void queue_driver_buffer(std::size_t index);
  void cleanup() noexcept;

  int fd_{-1};
  std::shared_ptr<RawStereoQueue> raw_stereo_;
  int width_{0};
  int height_{0};
  std::size_t frame_bytes_{0};
  bool streaming_{false};
  std::vector<Buffer> buffers_;
  std::mutex ioctl_mutex_;
  std::mutex state_mutex_;
  std::condition_variable frame_ready_;
  std::thread capture_thread_;
  std::optional<CapturedFrame> latest_ready_frame_;
  std::exception_ptr capture_error_;
  bool stop_capture_{false};
  bool consumer_frame_outstanding_{false};
  std::size_t consumer_buffer_index_{0};
  std::uint64_t capture_queue_dropped_total_{0};
};

}  // namespace robot_deploy
