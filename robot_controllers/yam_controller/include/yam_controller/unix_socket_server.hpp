// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stop_token>
#include <string>

namespace yam {

class Controller;

class UnixSocketServer {
public:
    UnixSocketServer(std::string socket_path, Controller& controller);
    ~UnixSocketServer();

    UnixSocketServer(const UnixSocketServer&) = delete;
    UnixSocketServer& operator=(const UnixSocketServer&) = delete;

    bool open(std::string& error) noexcept;
    void run(std::stop_token stop_token) noexcept;
    void close() noexcept;

private:
    void acceptClient() noexcept;
    void receiveCommands() noexcept;
    void sendLatestState() noexcept;
    void disconnectClient() noexcept;

    std::string socket_path_;
    Controller& controller_;
    int listener_{-1};
    int client_{-1};
    bool owns_socket_path_{false};
};

}  // namespace yam
