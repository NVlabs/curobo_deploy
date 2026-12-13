// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/raw_stereo.h>
#include <stdexcept>

void require(bool value) { if (!value) throw std::runtime_error("raw stereo queue assertion failed"); }
int main() {
  robot_deploy::RawStereoQueue queue;
  std::uint8_t data[]{1, 2, 3, 4, 5, 6, 7, 8};
  auto sample = [&](std::uint64_t t, std::uint32_t seq) {
    queue.sample(data, 4, 1, t - 10, t, seq, true, false);
  };
  sample(1000000000, 0); require(!queue.take());
  queue.enable(true);
  // Drain promptly: 60 fps camera delivers exactly ten samples in one second.
  int samples = 0;
  for (int i = 0; i < 60; ++i) {
    sample(1000000000ULL + i * 16666667ULL, i);
    auto frame = queue.take();
    if (!frame) continue;
    require(frame->sequence == unsigned(samples * 6));
    require(frame->timestamp_ns + 10 == frame->usb_read_ns);
    require(frame->timestamp_monotonic && !frame->timestamp_source_soe);
    require(frame->yuyv.front() == 1 && frame->yuyv.back() == 8);
    ++samples;
  }
  require(samples == 10);
  require(queue.dropped() == 0);
  require(!queue.take());
  // Slow disk is bounded and counted; disable preserves queued samples to drain.
  for (int i = 0; i < 10; ++i) sample(3000000000ULL + i * 333333334ULL, i);
  require(queue.dropped() == 6);
  queue.enable(false); data[0] = 99;
  sample(9000000000, 99);
  for (int i = 0; i < 4; ++i) { auto frame = queue.take(); require(frame && frame->yuyv[0] == 1); }
  require(!queue.take());
  queue.enable(true); require(queue.dropped() == 0);
  sample(10000000000ULL, 100);
  auto frame = queue.take(); require(frame && frame->sequence == 100 && frame->yuyv[0] == 99);
  queue.enable(false);
  queue.enable(true, 30, 60);
  for (unsigned i = 0; i < 60; ++i) {
    sample(11000000000ULL + i * 16666667ULL, i);
    auto pair = queue.take();
    require(bool(pair) == (i % 2 == 0));
    if (pair) require(pair->sequence == i);
  }
  queue.enable(false);
  queue.enable(true, 60, 60);
  for (unsigned i = 0; i < 60; ++i) {
    sample(13000000000ULL + i * 16666667ULL + (i % 2 ? 0 : 2700000), i);
    auto pair = queue.take();
    require(pair && pair->sequence == i);
  }
  queue.enable(false);
  try { queue.enable(true, 0); throw std::logic_error("zero recording rate accepted"); }
  catch (const std::invalid_argument&) {}
}
