// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/unix_socket_server.hpp"

#include "yam_controller/controller.hpp"
#include "yam_controller/ipc_protocol.hpp"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>

namespace yam {

UnixSocketServer::UnixSocketServer(std::string socket_path, Controller& controller)
    : socket_path_(std::move(socket_path)), controller_(controller) {}

UnixSocketServer::~UnixSocketServer() { close(); }

bool UnixSocketServer::open(std::string& error) noexcept {
    close();
    if (socket_path_.empty() || socket_path_.size() >= sizeof(sockaddr_un::sun_path)) {
        error = "Unix socket path is empty or too long";
        return false;
    }
    listener_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (listener_ < 0) {
        error = std::string("socket: ") + std::strerror(errno);
        return false;
    }
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, socket_path_.c_str(), socket_path_.size() + 1);
    struct stat existing{};
    if (lstat(socket_path_.c_str(), &existing) == 0) {
        if (!S_ISSOCK(existing.st_mode)) {
            error = "refusing to replace non-socket path: " + socket_path_;
            close();
            return false;
        }
        if (unlink(socket_path_.c_str()) != 0) {
            error = std::string("unlink stale socket: ") + std::strerror(errno);
            close();
            return false;
        }
    } else if (errno != ENOENT) {
        error = std::string("inspect socket path: ") + std::strerror(errno);
        close();
        return false;
    }
    if (bind(listener_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
        error = std::string("bind ") + socket_path_ + ": " + std::strerror(errno);
        close();
        return false;
    }
    owns_socket_path_ = true;
    if (chmod(socket_path_.c_str(), S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP) != 0) {
        error = std::string("chmod socket: ") + std::strerror(errno);
        close();
        return false;
    }
    if (listen(listener_, 1) != 0) {
        error = std::string("listen: ") + std::strerror(errno);
        close();
        return false;
    }
    return true;
}

void UnixSocketServer::run(std::stop_token stop_token) noexcept {
    const auto log_velocity_faults = [this] {
        VelocityFaultDiagnostic event;
        while (controller_.pollVelocityFault(event)) {
            std::cerr << "Velocity trip: " << (event.hard ? "disable" : "controlled-stop")
                      << " timestamp_ns=" << event.timestamp_ns
                      << " sequence=" << event.command_sequence
                      << " speed_scale=" << event.speed_scale << '\n';
            for (std::size_t joint = 0; joint < kDof; ++joint) {
                std::cerr << " joint=" << joint << " q=" << event.position[joint]
                          << " reported_qd=" << event.reported_velocity[joint]
                          << " checked_qd=" << event.checked_velocity[joint]
                          << " target_q=" << event.desired_position[joint]
                          << " target_qd=" << event.desired_velocity[joint] << '\n';
            }
        }
    };
    while (!stop_token.stop_requested() && listener_ >= 0) {
        log_velocity_faults();
        std::array<pollfd, 2> descriptors{
            pollfd{.fd = listener_, .events = POLLIN, .revents = 0},
            pollfd{.fd = client_, .events = POLLIN, .revents = 0},
        };
        const int descriptor_count = client_ >= 0 ? 2 : 1;
        const int result = poll(descriptors.data(), descriptor_count, 10);
        if (result < 0 && errno != EINTR) {
            std::cerr << "controller IPC poll failed: " << std::strerror(errno) << '\n';
            return;
        }
        // Handle the polled client before accepting its replacement. Otherwise
        // the old fd's POLLHUP/POLLIN can disconnect or read the new client.
        if (client_ >= 0 && descriptor_count == 2) {
            if ((descriptors[1].revents & POLLIN) != 0) {
                receiveCommands();
            }
            if ((descriptors[1].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                disconnectClient();
            }
        }
        if ((descriptors[0].revents & POLLIN) != 0) {
            acceptClient();
        }
        sendLatestState();
    }
    log_velocity_faults();
}

void UnixSocketServer::close() noexcept {
    disconnectClient();
    if (listener_ >= 0) {
        ::close(listener_);
        listener_ = -1;
    }
    if (owns_socket_path_) {
        static_cast<void>(unlink(socket_path_.c_str()));
        owns_socket_path_ = false;
    }
}

void UnixSocketServer::acceptClient() noexcept {
    const int connection = accept4(listener_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (connection < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            std::cerr << "controller IPC accept failed: " << std::strerror(errno) << '\n';
        }
        return;
    }
    disconnectClient();
    client_ = connection;
    ucred credentials{};
    socklen_t size = sizeof(credentials);
    if (getsockopt(client_, SOL_SOCKET, SO_PEERCRED, &credentials, &size) == 0) {
        std::cerr << "controller IPC client connected: pid=" << credentials.pid
                  << " uid=" << credentials.uid << '\n';
    }
}

void UnixSocketServer::receiveCommands() noexcept {
    while (client_ >= 0) {
        alignas(ipc::SampledTrajectoryPacketV2)
            std::array<std::byte, sizeof(ipc::SampledTrajectoryPacketV2)> storage{};
        const ssize_t size = recv(
            client_, storage.data(), storage.size(), MSG_DONTWAIT | MSG_TRUNC);
        if (size < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                return;
            }
            disconnectClient();
            return;
        }
        if (size == 0) {
            disconnectClient();
            return;
        }
        if (size < static_cast<ssize_t>(sizeof(ipc::MessageHeader))) {
            std::cerr << "rejected malformed controller IPC packet\n";
            continue;
        }
        ipc::MessageHeader header;
        std::memcpy(&header, storage.data(), sizeof(header));
        std::string error;
        std::uint64_t sequence = 0;
        bool accepted = false;
        if (header.message_type == ipc::MessageType::kFaultReset &&
            size == static_cast<ssize_t>(sizeof(ipc::FaultResetPacketV2)) &&
            header.magic == ipc::kMagic && header.abi_version == kAbiVersion &&
            header.payload_size == 16) {
            ipc::FaultResetPacketV2 packet;
            std::memcpy(&packet, storage.data(), sizeof(packet));
            sequence = packet.sequence;
            accepted = controller_.requestFaultReset(
                sequence, packet.generated_monotonic_ns, monotonicNowNs(), error);
        } else if (header.message_type == ipc::MessageType::kRetimedSplineCommand &&
            size == static_cast<ssize_t>(sizeof(ipc::RetimedSplinePacketV2)) &&
            header.magic == ipc::kMagic && header.abi_version == kAbiVersion &&
            header.payload_size == sizeof(RetimedSplineCommandV2)) {
            ipc::RetimedSplinePacketV2 packet;
            std::memcpy(&packet, storage.data(), sizeof(packet));
            sequence = packet.payload.sequence;
            accepted = controller_.submitCommand(packet.payload, monotonicNowNs(), error);
        } else if (header.message_type == ipc::MessageType::kCubicBSplineCommand &&
            size == static_cast<ssize_t>(sizeof(ipc::CommandPacketV2))) {
            ipc::CommandPacketV2 packet;
            std::memcpy(&packet, storage.data(), sizeof(packet));
            if (!ipc::valid(packet)) {
                std::cerr << "rejected malformed controller IPC packet\n";
                continue;
            }
            sequence = packet.payload.sequence;
            accepted = controller_.submitCommand(
                packet.payload, monotonicNowNs(), error);
        } else if (
            header.message_type == ipc::MessageType::kSampledTrajectoryCommand &&
            size == static_cast<ssize_t>(sizeof(ipc::SampledTrajectoryPacketV2))) {
            ipc::SampledTrajectoryPacketV2 packet;
            std::memcpy(&packet, storage.data(), sizeof(packet));
            if (!ipc::valid(packet)) {
                std::cerr << "rejected malformed controller IPC packet\n";
                continue;
            }
            sequence = packet.payload.sequence;
            accepted = controller_.submitCommand(
                packet.payload, monotonicNowNs(), error);
        } else {
            std::cerr << "rejected malformed controller IPC packet\n";
            continue;
        }
        if (!accepted) {
            std::cerr << "rejected controller command " << sequence
                      << ": " << error << '\n';
        }
    }
}

void UnixSocketServer::sendLatestState() noexcept {
    JointStateV2 latest;
    bool have_state = false;
    while (controller_.pollState(latest)) {
        have_state = true;
    }
    if (!have_state || client_ < 0) {
        return;
    }
    ipc::StatePacketV2 packet;
    packet.payload = latest;
    const ssize_t size = send(client_, &packet, sizeof(packet), MSG_DONTWAIT | MSG_NOSIGNAL);
    if ((size < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) ||
        (size >= 0 && size != static_cast<ssize_t>(sizeof(packet)))) {
        disconnectClient();
    }
}

void UnixSocketServer::disconnectClient() noexcept {
    if (client_ >= 0) {
        ::close(client_);
        client_ = -1;
    }
}

}  // namespace yam
