// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <robot_deploy/execution.h>

#include <memory>
#include <functional>
#include <optional>
#include <string>

namespace robot_deploy {

struct ControllerFeedback {
  std::uint64_t sample_ns{0}, sequence{0}, accepted{0}, applied{0};
  JointPosition position{}, velocity{}, command_position{};
  JointPosition effort{}, command_effort{};
  std::uint32_t state{0}, fault{0};
};

struct ControllerStatus {
  std::optional<ControllerFeedback> feedback;
  std::uint64_t pending{0};
  std::string error;
  float payload_mass_kg{0};
};

// One owner, one receiver thread, canonical SOCK_SEQPACKET ABI, no command replay.
// Start with an empty gripper; ABI v2 does not report the daemon payload mass.
// This client must be the only command writer for its session.
class ControllerClient final {
 public:
  ControllerClient(const std::string& socket, ExecutionMode mode);
  ~ControllerClient();
  ControllerClient(const ControllerClient&) = delete;
  ControllerClient& operator=(const ControllerClient&) = delete;

  ControllerStatus status() const;
  // Fresh acknowledged Holding reference, independent of measured tracking lag.
  JointPosition held_planning_position() const;
  std::uint64_t send_phase(const RetimedMotionPhase& phase, double speed, const std::function<bool()>& permit = {});
  std::uint64_t set_gripper(bool closed, float speed, const std::function<bool()>& permit = {});
  std::uint64_t set_payload(float mass_kg, const std::function<bool()>& permit = {});
  std::uint64_t stop();
  // Explicit soft-stop recovery only; holds current pose and never replays motion.
  std::uint64_t reset_fault();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace robot_deploy
