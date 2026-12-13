// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace robot_deploy {
using CameraSettings = std::map<std::string, int>;
using CameraControls = std::map<std::string, CameraSettings>;

// Standard UVC controls only. Opening this descriptor does not start capture.
class CameraControlDevice {
 public:
  explicit CameraControlDevice(const std::string& device) {
    fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) fail("Open camera controls " + device);
  }
  ~CameraControlDevice() { close(fd_); }
  CameraControlDevice(const CameraControlDevice&) = delete;
  CameraControlDevice& operator=(const CameraControlDevice&) = delete;
  CameraControls query() const {
    CameraControls result;
    for (const auto& [name, id] : ids()) {
      v4l2_queryctrl info{};
      info.id = id;
      if (call(VIDIOC_QUERYCTRL, &info) < 0) {
        if (errno == EINVAL) continue;
        fail("Query camera control " + name);
      }
      if (info.flags & (V4L2_CTRL_FLAG_DISABLED | V4L2_CTRL_FLAG_READ_ONLY)) continue;
      v4l2_control value{.id = id, .value = 0};
      if (call(VIDIOC_G_CTRL, &value) < 0) fail("Read camera control " + name);
      result[name] = {{"minimum", info.minimum}, {"maximum", info.maximum},
                      {"step", info.step}, {"value", value.value}};
    }
    return result;
  }
  CameraSettings apply(const CameraSettings& values) const {
    const auto controls = query();
    // Validate every requested setting before modifying the device.
    for (const auto& [name, value] : values) {
      const auto it = controls.find(name);
      if (it == controls.end()) throw std::invalid_argument("Unsupported camera control: " + name);
      const auto& c = it->second;
      if (value < c.at("minimum") || value > c.at("maximum") ||
          (value - c.at("minimum")) % std::max(1, c.at("step")))
        throw std::invalid_argument("Camera control out of range: " + name);
    }
    CameraSettings changed;
    try {
      for (const auto& [name, value] : values) {
        changed[name] = controls.at(name).at("value");
        write(name, value);
      }
      CameraSettings actual;
      for (const auto& [name, info] : query()) actual[name] = info.at("value");
      for (const auto& [name, value] : values)
        if (actual.at(name) != value) throw std::runtime_error("Camera control readback mismatch: " + name);
      return actual;
    } catch (...) {
      for (const auto& [name, value] : changed) {
        v4l2_control control{.id = ids().at(name), .value = value};
        call(VIDIOC_S_CTRL, &control);
      }
      throw;
    }
  }
 private:
  static const std::map<std::string, unsigned>& ids() {
    static const std::map<std::string, unsigned> result{
        {"brightness", V4L2_CID_BRIGHTNESS}, {"contrast", V4L2_CID_CONTRAST}};
    return result;
  }
  int call(unsigned long request, void* value) const {
    int status;
    do { status = ioctl(fd_, request, value); } while (status < 0 && errno == EINTR);
    return status;
  }
  [[noreturn]] static void fail(const std::string& action) {
    throw std::runtime_error(action + ": " + std::strerror(errno));
  }
  void write(const std::string& name, int value) const {
    v4l2_control control{.id = ids().at(name), .value = value};
    if (call(VIDIOC_S_CTRL, &control) < 0) fail("Set camera control " + name);
  }
  int fd_;
};
inline CameraControls get_camera_controls(const std::string& device) {
  return CameraControlDevice(device).query();
}
inline CameraSettings set_camera_controls(const std::string& device, const CameraSettings& values) {
  return CameraControlDevice(device).apply(values);
}
}  // namespace robot_deploy
