// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Narrow CPU-only V4L2 probe. No robot/CUDA state is touched by this executable.
#include <linux/videodev2.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void call(int fd, unsigned long request, void* data) {
  int status;
  do { status = ioctl(fd, request, data); } while (status < 0 && errno == EINTR);
  if (status < 0) throw std::runtime_error(std::strerror(errno));
}
struct Camera {
  int fd = -1;
  bool streaming = false;
  struct Buffer { void* data; std::size_t size; };
  std::vector<Buffer> buffers;
  explicit Camera(const char* path) {
    fd = open(path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(std::strerror(errno));
  }
  ~Camera() {
    if (streaming) { int type = V4L2_BUF_TYPE_VIDEO_CAPTURE; ioctl(fd, VIDIOC_STREAMOFF, &type); }
    for (auto& buffer : buffers) munmap(buffer.data, buffer.size);
    if (fd >= 0) close(fd);
  }
  void check() {
    v4l2_capability capability{};
    call(fd, VIDIOC_QUERYCAP, &capability);
    auto caps = capability.capabilities & V4L2_CAP_DEVICE_CAPS ? capability.device_caps : capability.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING))
      throw std::runtime_error("Not a streaming V4L2 video capture device");
    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = 2560; format.fmt.pix.height = 720;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    format.fmt.pix.field = V4L2_FIELD_ANY;
    call(fd, VIDIOC_TRY_FMT, &format);
    if (format.fmt.pix.width != 2560 || format.fmt.pix.height != 720 ||
        format.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV)
      throw std::runtime_error("Camera does not support 2560x720 YUYV");
  }
  void capture() {
    check();
    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = 2560; format.fmt.pix.height = 720;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    format.fmt.pix.field = V4L2_FIELD_ANY;
    call(fd, VIDIOC_S_FMT, &format);
    if (format.fmt.pix.width != 2560 || format.fmt.pix.height != 720 ||
        format.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV || format.fmt.pix.bytesperline < 5120)
      throw std::runtime_error("Camera changed the requested stereo format");
    const auto stride = format.fmt.pix.bytesperline;
    v4l2_streamparm params{}; params.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    params.parm.capture.timeperframe.numerator = 1;
    params.parm.capture.timeperframe.denominator = 60;
    call(fd, VIDIOC_S_PARM, &params);
    v4l2_requestbuffers request{};
    request.count = 4; request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; request.memory = V4L2_MEMORY_MMAP;
    call(fd, VIDIOC_REQBUFS, &request);
    if (request.count < 2 || request.count > 64) throw std::runtime_error("Invalid camera buffer count");
    for (unsigned i = 0; i < request.count; ++i) {
      v4l2_buffer buffer{}; buffer.type = request.type; buffer.memory = request.memory; buffer.index = i;
      call(fd, VIDIOC_QUERYBUF, &buffer);
      void* data = mmap(nullptr, buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buffer.m.offset);
      if (data == MAP_FAILED) throw std::runtime_error(std::strerror(errno));
      buffers.push_back({data, buffer.length});
      call(fd, VIDIOC_QBUF, &buffer);
    }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    call(fd, VIDIOC_STREAMON, &type); streaming = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    v4l2_buffer buffer{};
    for (;;) {
      const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
      if (remaining <= 0) throw std::runtime_error("Camera frame timed out");
      pollfd ready{fd, POLLIN, 0};
      const int status = poll(&ready, 1, static_cast<int>(remaining));
      if (status < 0 && errno == EINTR) continue;
      if (status < 0) throw std::runtime_error(std::strerror(errno));
      if (status == 0) continue;
      buffer = {}; buffer.type = request.type; buffer.memory = request.memory;
      if (ioctl(fd, VIDIOC_DQBUF, &buffer) == 0) break;
      if (errno != EAGAIN && errno != EINTR) throw std::runtime_error(std::strerror(errno));
    }
    const std::size_t required = static_cast<std::size_t>(stride) * 719 + 5120;
    if (buffer.index >= buffers.size() || buffer.flags & V4L2_BUF_FLAG_ERROR ||
        buffer.bytesused < required || buffers[buffer.index].size < required)
      throw std::runtime_error("Incomplete stereo frame");
    const auto* data = static_cast<const char*>(buffers[buffer.index].data);
    for (int row = 0; row < 720; ++row) std::cout.write(data + row * stride, 5120);
    if (!std::cout) throw std::runtime_error("Could not write stereo frame");
  }
};
}
int main(int argc, char** argv) {
  try {
    if (argc != 3 || (std::string(argv[1]) != "check" && std::string(argv[1]) != "capture"))
      throw std::runtime_error("Usage: robot-camera-probe check|capture /dev/v4l/by-id/...");
    Camera camera(argv[2]);
    if (std::string(argv[1]) == "check") { camera.check(); std::cout << "2560x720 YUYV\n"; }
    else camera.capture();
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
