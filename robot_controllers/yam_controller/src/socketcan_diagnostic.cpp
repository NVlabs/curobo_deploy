// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/dm_protocol.hpp"
#include "yam_controller/hardware_layout.hpp"
#include "yam_controller/types.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char** argv) {
    std::string interface_name = "can0";
    double duration_s = 5.0;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--can" && i + 1 < argc) {
            interface_name = argv[++i];
        } else if (argument == "--duration" && i + 1 < argc) {
            duration_s = std::stod(argv[++i]);
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--can INTERFACE] [--duration SECONDS]\n";
            return 1;
        }
    }
    if (duration_s <= 0.0) {
        std::cerr << "duration must be positive\n";
        return 1;
    }

    const int descriptor = socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK | SOCK_CLOEXEC, CAN_RAW);
    if (descriptor < 0) {
        std::cerr << "socket(PF_CAN): " << std::strerror(errno) << '\n';
        return 2;
    }
    ifreq request{};
    std::strncpy(request.ifr_name, interface_name.c_str(), IFNAMSIZ - 1);
    if (ioctl(descriptor, SIOCGIFINDEX, &request) < 0) {
        std::cerr << "unknown CAN interface " << interface_name << '\n';
        close(descriptor);
        return 2;
    }
    sockaddr_can address{};
    address.can_family = AF_CAN;
    address.can_ifindex = request.ifr_ifindex;
    if (bind(descriptor, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        std::cerr << "bind(" << interface_name << "): " << std::strerror(errno) << '\n';
        close(descriptor);
        return 2;
    }
    std::array<can_filter, yam::kDof> filters{};
    for (std::size_t joint = 0; joint < yam::kDof; ++joint) {
        filters[joint].can_id = yam::hardware::feedbackId(joint);
        filters[joint].can_mask = CAN_SFF_MASK;
    }
    if (setsockopt(
            descriptor, SOL_CAN_RAW, CAN_RAW_FILTER,
            filters.data(), static_cast<socklen_t>(sizeof(filters))) < 0) {
        std::cerr << "CAN_RAW_FILTER: " << std::strerror(errno) << '\n';
        close(descriptor);
        return 2;
    }

    std::cout << "elapsed_s,motor_id,position,velocity,effort,error\n";
    const auto start = std::chrono::steady_clock::now();
    const auto stop = start + std::chrono::duration<double>(duration_s);
    std::size_t samples = 0;
    while (std::chrono::steady_clock::now() < stop) {
        pollfd poll_descriptor{.fd = descriptor, .events = POLLIN, .revents = 0};
        const int ready = poll(&poll_descriptor, 1, 100);
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        if (ready <= 0) {
            continue;
        }
        can_frame frame{};
        const ssize_t bytes = recv(descriptor, &frame, sizeof(frame), MSG_DONTWAIT);
        if (bytes != static_cast<ssize_t>(sizeof(frame)) || frame.can_dlc != 8) {
            continue;
        }
        std::size_t index = 0;
        if (!yam::hardware::feedbackJoint(frame.can_id & CAN_SFF_MASK, index)) {
            continue;
        }
        std::array<std::uint8_t, 8> data{};
        std::copy_n(frame.data, data.size(), data.begin());
        const yam::dm::Feedback feedback =
            yam::dm::unpackFeedback(data, yam::hardware::motorConstants(index));
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        const unsigned error = feedback.error == 1U ? 0U : feedback.error;
        std::cout << elapsed << ',' << index + 1 << ','
                  << yam::hardware::jointPosition(index, feedback.position) << ','
                  << yam::hardware::jointVelocity(index, feedback.velocity) << ','
                  << feedback.torque << ',' << error << '\n';
        ++samples;
    }
    close(descriptor);
    if (samples == 0) {
        std::cerr << "no motor feedback observed; this passive tool never transmits\n";
        return 3;
    }
    return 0;
}
