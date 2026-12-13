// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <robot_deploy/controller_client.h>
#include <memory>
#include <functional>

namespace robot_deploy {
enum class WorkKind { None, Attach, Detach, TransferPlan, HomePlan };
struct TaskStatus {
  std::string phase{"idle"}, error;
  WorkKind work{WorkKind::None};
  std::uint64_t token{0};
  bool active{false};
  bool drop_reached{false};
};

// Executes one admitted pick with fixed policy; GPU work completes exact tokens.
// The borrowed controller must outlive this executor. Stop invalidates pending work.
// Attachment completion follows the existing two-map-updates-before/after gather contract.
class TaskExecutor final {
 public:
  explicit TaskExecutor(ControllerClient& controller);
  ~TaskExecutor();
  TaskExecutor(const TaskExecutor&) = delete;
  TaskExecutor& operator=(const TaskExecutor&) = delete;
  void start_pick(int object_id, RetimedPlan grasp, bool automatic = false, int minimum_points = 1, const std::function<bool()>& permit = {});
  void start_home(RetimedPlan home, const std::function<bool()>& permit = {});
  void start_move(RetimedPlan move, const std::function<bool()>& permit = {});
  void complete_attachment(std::uint64_t token, int real_point_count, bool retry = false);
  void complete_detachment(std::uint64_t token);
  void complete_plan(std::uint64_t token, RetimedPlan plan);
  void retry_plan(std::uint64_t token);
  void fail_work(std::uint64_t token, std::string reason, bool release_failed_transfer = false);
  void manual_gripper(bool closed, float speed, bool clear_only = false);
  void stop();
  void reset_fault();
  TaskStatus status() const;
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace robot_deploy
