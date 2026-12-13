// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "v4l2_camera.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace robot_deploy {
namespace {

int checked_ioctl(int fd, unsigned long request, void* argument) {
  int result;
  do {
    result = ioctl(fd, request, argument);
  } while (result < 0 && errno == EINTR);
  return result;
}

[[noreturn]] void throw_system(const std::string& action) {
  throw std::runtime_error(action + ": " + std::strerror(errno));
}

void check_cuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(action) + ": " + cudaGetErrorString(status));
  }
}

void queue_buffer(int fd, std::size_t index) {
  v4l2_buffer buffer{};
  buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  buffer.memory = V4L2_MEMORY_MMAP;
  buffer.index = static_cast<__u32>(index);
  if (checked_ioctl(fd, VIDIOC_QBUF, &buffer) < 0) {
    throw_system("VIDIOC_QBUF failed");
  }
}

std::uint64_t monotonic_time_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

V4L2Camera::V4L2Camera(
    const std::string& device,
    int width,
    int height,
    int fps, std::shared_ptr<RawStereoQueue> raw_stereo)
    : raw_stereo_(std::move(raw_stereo)), width_(width), height_(height) {
  fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) {
    throw_system("Could not open " + device);
  }
  try {
    v4l2_capability capability{};
    if (checked_ioctl(fd_, VIDIOC_QUERYCAP, &capability) < 0) {
      throw_system("VIDIOC_QUERYCAP failed");
    }
    if ((capability.capabilities & V4L2_CAP_VIDEO_CAPTURE) == 0 ||
        (capability.capabilities & V4L2_CAP_STREAMING) == 0) {
      throw std::runtime_error(
          device + " is not a streaming V4L2 capture device");
    }

    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = static_cast<__u32>(width);
    format.fmt.pix.height = static_cast<__u32>(height);
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    format.fmt.pix.field = V4L2_FIELD_ANY;
    if (checked_ioctl(fd_, VIDIOC_S_FMT, &format) < 0) {
      throw_system("VIDIOC_S_FMT failed");
    }
    if (static_cast<int>(format.fmt.pix.width) != width ||
        static_cast<int>(format.fmt.pix.height) != height ||
        format.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
      throw std::runtime_error(
          "Camera did not accept the requested " + std::to_string(width) +
          "x" + std::to_string(height) + " YUYV format");
    }
    frame_bytes_ = static_cast<std::size_t>(width_) * height_ * 2;
    if (format.fmt.pix.sizeimage < frame_bytes_) {
      throw std::runtime_error("V4L2 sizeimage is smaller than one YUYV frame");
    }

    v4l2_streamparm parameters{};
    parameters.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parameters.parm.capture.timeperframe.numerator = 1;
    parameters.parm.capture.timeperframe.denominator = static_cast<__u32>(fps);
    if (checked_ioctl(fd_, VIDIOC_S_PARM, &parameters) < 0) {
      throw_system("VIDIOC_S_PARM failed");
    }
    const auto numerator = parameters.parm.capture.timeperframe.numerator;
    const auto denominator = parameters.parm.capture.timeperframe.denominator;
    if (fps <= 0 || numerator == 0 || denominator == 0) {
      throw std::runtime_error("Camera returned an invalid frame interval");
    }
    const double accepted_fps =
        static_cast<double>(denominator) / static_cast<double>(numerator);
    if (std::abs(accepted_fps - static_cast<double>(fps)) > 0.01) {
      throw std::runtime_error(
          "Camera did not accept " + std::to_string(fps) +
          " FPS; negotiated " + std::to_string(accepted_fps) + " FPS");
    }

    v4l2_requestbuffers request{};
    request.count = 4;
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    request.memory = V4L2_MEMORY_MMAP;
    if (checked_ioctl(fd_, VIDIOC_REQBUFS, &request) < 0) {
      throw_system("VIDIOC_REQBUFS failed");
    }
    if (request.count < 2) {
      throw std::runtime_error("V4L2 supplied fewer than two mmap buffers");
    }
    buffers_.resize(request.count);
    for (std::size_t index = 0; index < buffers_.size(); ++index) {
      v4l2_buffer buffer{};
      buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buffer.memory = V4L2_MEMORY_MMAP;
      buffer.index = static_cast<__u32>(index);
      if (checked_ioctl(fd_, VIDIOC_QUERYBUF, &buffer) < 0) {
        throw_system("VIDIOC_QUERYBUF failed");
      }
      void* address = mmap(
          nullptr,
          buffer.length,
          PROT_READ | PROT_WRITE,
          MAP_SHARED,
          fd_,
          static_cast<off_t>(buffer.m.offset));
      if (address == MAP_FAILED) {
        throw_system("mmap of V4L2 buffer failed");
      }
      buffers_[index].address = address;
      buffers_[index].length = buffer.length;
      check_cuda(
          cudaHostRegister(address, buffer.length, cudaHostRegisterMapped),
          "cudaHostRegister(V4L2 buffer)");
      buffers_[index].cuda_registered = true;
      void* device_address = nullptr;
      check_cuda(
          cudaHostGetDevicePointer(&device_address, address, 0),
          "cudaHostGetDevicePointer(V4L2 buffer)");
      buffers_[index].device_address =
          static_cast<const std::uint8_t*>(device_address);
      if (checked_ioctl(fd_, VIDIOC_QBUF, &buffer) < 0) {
        throw_system("VIDIOC_QBUF failed");
      }
    }
  } catch (...) {
    cleanup();
    throw;
  }
}

V4L2Camera::~V4L2Camera() {
  cleanup();
}

void V4L2Camera::cleanup() noexcept {
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    stop_capture_ = true;
    frame_ready_.notify_all();
  }
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  if (fd_ >= 0 && streaming_) {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    checked_ioctl(fd_, VIDIOC_STREAMOFF, &type);
    streaming_ = false;
  }
  for (const Buffer& buffer : buffers_) {
    if (buffer.cuda_registered) {
      cudaHostUnregister(buffer.address);
    }
    if (buffer.address != nullptr && buffer.address != MAP_FAILED) {
      munmap(buffer.address, buffer.length);
    }
  }
  buffers_.clear();
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
}

const std::uint8_t* V4L2Camera::device_address(std::size_t index) const {
  if (index >= buffers_.size()) {
    throw std::out_of_range("V4L2 buffer index is out of range");
  }
  return buffers_[index].device_address;
}

void V4L2Camera::start() {
  if (streaming_) {
    return;
  }
  v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (checked_ioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
    throw_system("VIDIOC_STREAMON failed");
  }
  streaming_ = true;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    stop_capture_ = false;
    capture_error_ = nullptr;
    latest_ready_frame_.reset();
    consumer_frame_outstanding_ = false;
    capture_queue_dropped_total_ = 0;
  }
  try {
    capture_thread_ = std::thread(&V4L2Camera::capture_loop, this);
  } catch (...) {
    v4l2_buf_type stop_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    checked_ioctl(fd_, VIDIOC_STREAMOFF, &stop_type);
    streaming_ = false;
    throw;
  }
}

void V4L2Camera::queue_driver_buffer(std::size_t index) {
  std::lock_guard<std::mutex> lock(ioctl_mutex_);
  queue_buffer(fd_, index);
}

std::optional<V4L2Camera::DriverFrame>
V4L2Camera::try_dequeue_driver_frame(int timeout_ms) {
  while (true) {
    pollfd descriptor{fd_, POLLIN, 0};
    const int ready = poll(&descriptor, 1, timeout_ms);
    if (ready == 0) {
      return std::nullopt;
    }
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw_system("poll on V4L2 camera failed");
    }
    std::vector<v4l2_buffer> dequeued;
    std::uint64_t newest_usb_read_timestamp_ns = 0;
    while (true) {
      v4l2_buffer buffer{};
      buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buffer.memory = V4L2_MEMORY_MMAP;
      int status = 0;
      {
        std::lock_guard<std::mutex> lock(ioctl_mutex_);
        status = checked_ioctl(fd_, VIDIOC_DQBUF, &buffer);
      }
      if (status < 0) {
        if (errno == EAGAIN) {
          break;
        }
        for (const v4l2_buffer& pending : dequeued) {
          try {
            queue_driver_buffer(pending.index);
          } catch (...) {
          }
        }
        throw_system("VIDIOC_DQBUF failed");
      }
      // This is the earliest userspace instant at which the complete UVC
      // frame is known to be available. The V4L2 timestamp below is SOE.
      newest_usb_read_timestamp_ns = monotonic_time_ns();
      if (buffer.index >= buffers_.size()) {
        for (const v4l2_buffer& pending : dequeued) {
          queue_driver_buffer(pending.index);
        }
        throw std::runtime_error("V4L2 returned an invalid buffer index");
      }
      const std::size_t available = std::min<std::size_t>(
          buffer.bytesused, buffers_[buffer.index].length);
      if (available < frame_bytes_) {
        queue_driver_buffer(buffer.index);
        for (const v4l2_buffer& pending : dequeued) {
          queue_driver_buffer(pending.index);
        }
        throw std::runtime_error("V4L2 returned a truncated YUYV frame");
      }
      dequeued.push_back(buffer);
    }
    if (dequeued.empty()) {
      continue;
    }
    for (std::size_t index = 0; index + 1 < dequeued.size(); ++index) {
      queue_driver_buffer(dequeued[index].index);
    }
    const v4l2_buffer& newest = dequeued.back();
    const std::uint64_t timestamp_ns =
        static_cast<std::uint64_t>(newest.timestamp.tv_sec) * 1000000000ULL +
        static_cast<std::uint64_t>(newest.timestamp.tv_usec) * 1000ULL;
    return DriverFrame{
        CapturedFrame{
            newest.index,
            buffers_[newest.index].device_address,
            static_cast<const std::uint8_t*>(buffers_[newest.index].address),
            newest_usb_read_timestamp_ns,
            timestamp_ns,
            newest.sequence,
            (newest.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) ==
                V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC,
            (newest.flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK) ==
                V4L2_BUF_FLAG_TSTAMP_SRC_SOE,
            0},
        static_cast<std::uint64_t>(dequeued.size() - 1)};
  }
}

void V4L2Camera::capture_loop() noexcept {
  try {
    while (true) {
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stop_capture_) {
          return;
        }
      }
      std::optional<DriverFrame> result = try_dequeue_driver_frame(100);
      if (!result.has_value()) {
        continue;
      }
      if (raw_stereo_) {
        const auto& f = result->frame;
        raw_stereo_->sample(static_cast<const std::uint8_t*>(buffers_[f.buffer_index].address),
                            width_, height_, f.timestamp_ns, f.usb_read_timestamp_ns,
                            f.sequence, f.timestamp_monotonic, f.timestamp_source_start_of_exposure);
      }
      std::optional<CapturedFrame> stale;
      bool stopping = false;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        stopping = stop_capture_;
        if (!stopping) {
          capture_queue_dropped_total_ += result->frames_dropped;
          if (latest_ready_frame_.has_value()) {
            stale = latest_ready_frame_;
            ++capture_queue_dropped_total_;
          }
          latest_ready_frame_ = result->frame;
          frame_ready_.notify_one();
        }
      }
      if (stopping) {
        queue_driver_buffer(result->frame.buffer_index);
        return;
      }
      if (stale.has_value()) {
        queue_driver_buffer(stale->buffer_index);
      }
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    capture_error_ = std::current_exception();
    frame_ready_.notify_all();
  }
}

CapturedFrame V4L2Camera::acquire_latest_frame(int timeout_ms) {
  std::unique_lock<std::mutex> lock(state_mutex_);
  if (!streaming_) {
    throw std::runtime_error("V4L2 capture has not been started");
  }
  if (consumer_frame_outstanding_) {
    throw std::runtime_error("Previous V4L2 frame has not been requeued");
  }
  const bool ready = frame_ready_.wait_for(
      lock, std::chrono::milliseconds(timeout_ms), [this] {
        return latest_ready_frame_.has_value() || capture_error_ != nullptr ||
               stop_capture_;
      });
  if (!ready) {
    throw std::runtime_error("Timed out waiting for the latest V4L2 frame");
  }
  if (capture_error_ != nullptr) {
    std::rethrow_exception(capture_error_);
  }
  if (!latest_ready_frame_.has_value()) {
    throw std::runtime_error("V4L2 capture stopped while waiting for a frame");
  }
  CapturedFrame frame = *latest_ready_frame_;
  latest_ready_frame_.reset();
  consumer_frame_outstanding_ = true;
  consumer_buffer_index_ = frame.buffer_index;
  frame.capture_queue_dropped_total = capture_queue_dropped_total_;
  return frame;
}

void V4L2Camera::requeue_frame(std::size_t index) {
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!consumer_frame_outstanding_ || index != consumer_buffer_index_) {
      throw std::invalid_argument("V4L2 buffer is not the consumer frame");
    }
    consumer_frame_outstanding_ = false;
  }
  queue_driver_buffer(index);
}

}  // namespace robot_deploy
