// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace robot_deploy {
struct RawStereoFrame {
  std::vector<std::uint8_t> yuyv;
  int width{}, height{};
  std::uint64_t timestamp_ns{}, usb_read_ns{}, dropped{};
  std::uint32_t sequence{};
  bool timestamp_monotonic{}, timestamp_source_soe{};
};

// Camera-thread sampling, independent of inference/planning and disk speed.
// Both eyes are copied together before returning the V4L2 buffer to the driver.
class RawStereoQueue {
 public:
  void enable(bool enabled, unsigned fps = 10, unsigned camera_fps = 0) {
    if (enabled && fps != 10 && fps != 30 && fps != 60)
      throw std::invalid_argument("Stereo recording rate must be 10, 30, or 60 fps");
    std::lock_guard lock(mutex_);
    if (enabled && !enabled_) {
      frames_.clear();
      next_ns_ = dropped_ = 0;
      // At the negotiated camera rate, keep every frame despite USB arrival jitter.
      interval_ns_ = camera_fps && fps >= camera_fps ? 0 : 1000000000ULL / fps;
    }
    enabled_ = enabled;
  }
  void sample(const std::uint8_t* data, int width, int height,
              std::uint64_t timestamp, std::uint64_t usb_read,
              std::uint32_t sequence, bool monotonic, bool soe) {
    std::lock_guard lock(mutex_);
    if (!enabled_) return;
    if (interval_ns_) {
      if (usb_read < next_ns_) return;
      if (!next_ns_) next_ns_ = usb_read;
      next_ns_ += ((usb_read - next_ns_) / interval_ns_ + 1) * interval_ns_;
    }
    if (frames_.size() == 4) { ++dropped_; return; }
    RawStereoFrame frame;
    frame.width = width; frame.height = height;
    frame.timestamp_ns = timestamp; frame.usb_read_ns = usb_read;
    frame.sequence = sequence; frame.timestamp_monotonic = monotonic;
    frame.timestamp_source_soe = soe; frame.dropped = dropped_;
    frame.yuyv.assign(data, data + std::size_t(width) * height * 2);
    frames_.push_back(std::move(frame));
  }
  std::optional<RawStereoFrame> take() {
    std::lock_guard lock(mutex_);
    if (frames_.empty()) return {};
    auto frame = std::move(frames_.front()); frames_.pop_front(); return frame;
  }
  bool recording() const { return enabled_.load(std::memory_order_relaxed); }
  std::uint64_t dropped() const { std::lock_guard lock(mutex_); return dropped_; }
 private:
  mutable std::mutex mutex_;
  std::atomic<bool> enabled_{};
  std::uint64_t next_ns_{}, dropped_{}, interval_ns_{};
  std::deque<RawStereoFrame> frames_;
};
}  // namespace robot_deploy
