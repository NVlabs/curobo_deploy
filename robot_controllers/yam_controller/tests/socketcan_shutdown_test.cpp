// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/robot_io.hpp"
#include "yam_controller/hardware_layout.hpp"

#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cmath>
#include <cstring>
#include <deque>
#include <linux/can.h>
#include <net/if.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <time.h>

namespace {
std::uint64_t clock_ns = 1'000'000'000ULL;
std::deque<can_frame> replies;
std::array<unsigned, yam::kDof> disable_attempts{};
std::array<double, yam::kDof> positions{};
unsigned fail_sends = 0;
unsigned drop_replies = 0;
std::uint32_t enabled_reply_mask = 0;
bool bus_down = false;
unsigned motion_sends = 0;
bool delayed_adapter = false;
std::uint64_t reply_ready_ns = 0;

void reply(std::size_t joint, unsigned status) {
    const auto& c = yam::hardware::motorConstants(joint);
    const auto p = yam::dm::floatToUint(positions[joint], c.position_min, c.position_max, 16);
    const auto v = yam::dm::floatToUint(0, c.velocity_min, c.velocity_max, 12);
    const auto t = yam::dm::floatToUint(0, c.torque_min, c.torque_max, 12);
    can_frame frame{};
    frame.can_id = yam::hardware::feedbackId(joint);
    frame.can_dlc = 8;
    frame.data[0] = static_cast<std::uint8_t>((status << 4) | yam::hardware::motorId(joint));
    frame.data[1] = static_cast<std::uint8_t>(p >> 8);
    frame.data[2] = static_cast<std::uint8_t>(p);
    frame.data[3] = static_cast<std::uint8_t>(v >> 4);
    frame.data[4] = static_cast<std::uint8_t>(((v & 15) << 4) | (t >> 8));
    frame.data[5] = static_cast<std::uint8_t>(t);
    replies.push_back(frame);
}
}

// All OS traffic from the production backend is intercepted. These tests
// require neither SocketCAN privileges nor an actual/virtual CAN interface.
extern "C" {
int __wrap_socket(int, int, int) { return 101; }
int __wrap_bind(int, const sockaddr*, socklen_t) { return 0; }
int __wrap_setsockopt(int, int, int, const void*, socklen_t) { return 0; }
int __wrap_close(int) { return 0; }
int __wrap_ioctl(int, unsigned long request_code, ...) {
    va_list args;
    va_start(args, request_code);
    auto* request = va_arg(args, ifreq*);
    request->ifr_ifindex = 1;
    va_end(args);
    return 0;
}
int __wrap_clock_gettime(clockid_t, timespec* ts) {
    clock_ns += 10'000;
    ts->tv_sec = static_cast<time_t>(clock_ns / 1'000'000'000ULL);
    ts->tv_nsec = static_cast<long>(clock_ns % 1'000'000'000ULL);
    return 0;
}
int __wrap_pselect(int, fd_set*, fd_set*, fd_set*, const timespec* timeout, const sigset_t*) {
    const auto end_ns = clock_ns + static_cast<std::uint64_t>(timeout->tv_sec) * 1'000'000'000ULL +
        static_cast<std::uint64_t>(timeout->tv_nsec);
    if (!replies.empty() && reply_ready_ns <= end_ns) {
        clock_ns = std::max(clock_ns, reply_ready_ns);
        return 1;
    }
    clock_ns = end_ns;
    return 0;
}
ssize_t __wrap_recv(int, void* buffer, size_t size, int) {
    if (replies.empty() || clock_ns < reply_ready_ns) { errno = EAGAIN; return -1; }
    assert(size >= sizeof(can_frame));
    std::memcpy(buffer, &replies.front(), sizeof(can_frame));
    replies.pop_front();
    return sizeof(can_frame);
}
ssize_t __wrap_send(int, const void* buffer, size_t size, int) {
    assert(size == sizeof(can_frame));
    const auto& frame = *static_cast<const can_frame*>(buffer);
    const std::size_t joint = frame.can_id - 1;
    std::array<std::uint8_t, 8> bytes{};
    std::copy_n(frame.data, 8, bytes.begin());
    if (bytes == yam::dm::kMotorDisable) {
        ++disable_attempts[joint];
        if (bus_down || fail_sends != 0) {
            if (fail_sends != 0) --fail_sends;
            errno = bus_down ? ENETDOWN : ENOBUFS;
            return -1;
        }
        if (drop_replies != 0) { --drop_replies; return sizeof(can_frame); }
        // A slow adapter loses an outstanding reply if flooded with another
        // request. The previous seven-frame/0.5-ms retry loop never drained it.
        if (delayed_adapter) {
            replies.clear();
            reply_ready_ns = clock_ns + 700'000ULL;
        }
        reply(joint, (enabled_reply_mask & (1U << joint)) != 0 ? 1U : 0U);
    } else {
        ++motion_sends;
        if (bytes != yam::dm::kMotorEnable && bytes != yam::dm::kMotorClearError) {
            positions[joint] = yam::dm::unpackMit(
                bytes, yam::hardware::motorConstants(joint)).position;
        }
        reply(joint, 1);
    }
    return sizeof(can_frame);
}
}

int main() {
    const double joint4_offset = -6.72 * std::acos(-1.0) / 180.0;
    positions[3] = .20275425;
    positions[6] = -2.25;
    auto io = yam::makeSocketCanRobotIo("mock-can", .012);
    yam::ArmRequest request;
    request.hold_kp.fill(1);
    yam::JointSample sample;
    std::string error;
    assert(io->arm(request, sample, error));
    // Exercise real SocketCAN packing/decoding with intercepted syscalls:
    // startup hold must not move by the J4 offset, and later model-space
    // targets must travel in encoder coordinates with the inverse offset.
    assert(std::abs(positions[3] - .20275425) < .0008);
    assert(std::abs(sample.position[3] - (.20275425 + joint4_offset)) < .0008);
    yam::JointCommand target;
    target.position = sample.position;
    target.position[3] = .1;
    target.kp.fill(1);
    assert(io->write(target, clock_ns + 4'000'000ULL));
    assert(std::abs(positions[3] - (.1 - joint4_offset)) < .0004);
    assert(io->read(sample));
    assert(std::abs(sample.position[3] - .1) < .0008);
    fail_sends = 9; // Include ENOBUFS for every motor in the first round.
    drop_replies = 9;
    auto start = clock_ns;
    io->disarm();
    assert(clock_ns - start < 21'000'000ULL);
    assert(io->disableConfirmed());
    assert(!io->armed());
    for (auto attempts : disable_attempts) assert(attempts >= 2);

    assert(io->arm(request, sample, error));
    delayed_adapter = true;
    start = clock_ns;
    io->disarm();
    assert(clock_ns - start < 21'000'000ULL);
    assert(io->disableConfirmed());
    delayed_adapter = false;

    assert(io->arm(request, sample, error));
    enabled_reply_mask = 1U << 2; // Healthy/enabled is not disabled.
    start = clock_ns;
    io->disarm();
    assert(clock_ns - start < 21'000'000ULL);
    assert(!io->disableConfirmed());
    assert(io->armed());
    assert(io->diagnostics().disable_unconfirmed_mask == (1U << 2));
    assert(io->fault() == yam::RobotIoFault::kDisableUnconfirmed);
    const auto before = motion_sends;
    assert(!io->write({}, clock_ns + 4'000'000ULL));
    assert(motion_sends == before);
    assert(!io->arm(request, sample, error));
    enabled_reply_mask = 0;
    io->disarm();
    assert(io->disableConfirmed());

    assert(io->arm(request, sample, error));
    bus_down = true;
    start = clock_ns;
    io->disarm();
    assert(clock_ns - start < 21'000'000ULL);
    assert(io->diagnostics().disable_unconfirmed_mask == 0x7f);
    bus_down = false;
    io->disarm();
    assert(io->disableConfirmed());
}
