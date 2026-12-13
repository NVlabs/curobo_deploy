// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace robot_deploy {

inline constexpr int kMinimumGraspPoints = 1;
inline constexpr int kHeldObjectRobotMaskDilation = 0;

// Choose from current detections only; count rejected plans and failed pickups.
class AutoPickLoop {
 public:
  void start(std::uint64_t generation) {
    running_ = true; empty_since_ = -1.; planning_failures_ = 0;
    empty_home_ = false;
    settle(generation); status_ = "Waiting for fresh mapping";
  }
  void stop() { running_ = false; empty_home_ = false; status_ = "Stopped"; }
  bool take_empty_home() {
    const bool requested = running_ && empty_home_;
    empty_home_ = false;
    return requested;
  }
  bool planning_failed() {
    if (!running_) return false;
    if (++planning_failures_ < 6) {
      status_ = "Grasp attempt failed; retry " + std::to_string(planning_failures_) + "/5";
      return false;
    }
    planning_failures_ = 0;
    status_ = "Grasp and five retries failed; going home before retrying";
    return true;
  }
  void planning_succeeded() { planning_failures_ = 0; }
  void settle(std::uint64_t generation) { ready_ = generation + 5; last_ = generation; }
  int next(std::uint64_t generation, int object_count, double now) {
    if (!std::isfinite(now) || now < 0) throw std::invalid_argument("invalid monotonic time");
    if (object_count < 0) throw std::invalid_argument("negative object count");
    if (!running_ || generation < ready_ || generation <= last_) return -1;
    last_ = generation;
    if (object_count == 0) {
      if (empty_since_ < 0) { empty_since_ = now; empty_home_ = true; }
      status_ = "Waiting for objects (" + std::to_string(
          static_cast<int>(std::ceil(std::max(0., 120. - (now - empty_since_))))) + " s)";
      if (now - empty_since_ >= 120.) { running_ = false; status_ = "Region empty"; }
      return -1;
    }
    empty_since_ = -1.; empty_home_ = false;
    status_ = "Picking";
    return std::uniform_int_distribution<int>(0, object_count - 1)(random_);
  }
  bool running() const { return running_; }
  const std::string& status() const { return status_; }
 private:
  bool running_{false};
  bool empty_home_{false};
  int planning_failures_{0};
  double empty_since_{-1.};
  std::uint64_t ready_{0}, last_{0};
  std::mt19937 random_{std::random_device{}()};
  std::string status_{"Ready"};
};

// Hardware-independent task policy. Adapters may complete only the exact issued
// action; stale callbacks cannot advance a new task or an aborted sequence.
class PickPlaceTask {
 public:
  void select(int object_id, bool automatic, double now) {
    if (state_ != "idle") throw std::logic_error("task is not idle");
    if (object_id < 0) throw std::invalid_argument("object ID must be nonnegative");
    validate_time(now);
    object_id_ = object_id; automatic_ = automatic;
    index_ = 0; home_ = false; failed_grasp_ = false; retry_grasp_ = false;
    gather_finished_ = false; drop_reached_ = false; error_.clear();
    issue(now);
  }
  void complete(std::uint64_t token, double now) {
    validate_time(now);
    if (token != token_ || !actionable()) throw std::logic_error("stale task completion");
    if (state_ == "transfer") drop_reached_ = true;
    // Failed gathers finish the restored-dilation map wait before release and
    // retry/home. Keep the arm stationary until the adapter completes it.
    if (state_ == "attach" && failed_grasp_) {
      index_ = 0; issue(now); return;
    }
    // Auto mode retries failed pickups after release while its budget remains.
    // Exhausted grasp retries and explicit Home retain home recovery.
    if (state_ == "detach" && automatic_ && (!failed_grasp_ || retry_grasp_) && !home_) {
      state_ = "idle"; object_id_ = -1; ++token_; return;
    }
    ++index_;
    if (index_ == steps().size()) { state_ = "idle"; ++token_; return; }
    if (steps()[index_] == "confirm" && automatic_) ++index_;
    issue(now);
  }
  void confirm(double now) {
    if (state_ != "confirm") throw std::logic_error("no preview awaiting confirmation");
    ++index_; issue(now);
  }
  void go_home(double now) {
    if (busy() && state_ != "confirm")
      throw std::logic_error("abort the active task before going home");
    validate_time(now);
    home_ = true; failed_grasp_ = false; drop_reached_ = false;
    index_ = 0; object_id_ = -1; error_.clear(); issue(now);
  }
  bool gathered(int point_count, double now, int minimum_points, bool retry = false) {
    if (state_ != "attach") throw std::logic_error("not gathering a grasp");
    validate_time(now);
    if (point_count < 0) throw std::invalid_argument("negative point count");
    if (minimum_points < 1) throw std::invalid_argument("minimum points must be positive");
    gather_finished_ = true;
    if (point_count >= minimum_points) return true;
    failed_grasp_ = true;
    retry_grasp_ = automatic_ && retry;
    error_ = "Grasp failed: " + std::to_string(point_count) + " attachment points < " +
        std::to_string(minimum_points) + " required; opening then " +
        (retry_grasp_ ? "retrying another object" : "going home");
    return false;
  }
  void fail(std::string reason) { error_ = std::move(reason); state_ = "error"; ++token_; }
  void retry_home(double now) {
    if (state_ != "plan_home") throw std::logic_error("not planning home");
    validate_time(now);
    // The same planning action remains pending. Refresh its timeout only after
    // a completed unsuccessful plan, never while waiting for mapping/feedback.
    deadline_ = now + 120.0;
  }
  void retry_transfer(double now) {
    if (state_ != "plan_transfer") throw std::logic_error("not planning a drop");
    validate_time(now);
    // A completed retryable plan refreshes the planning deadline; stalled work
    // and controller commands retain their normal timeouts.
    deadline_ = now + 120.0;
  }
  void drop_failed(double now) {
    if (state_ != "plan_transfer") throw std::logic_error("not planning a drop");
    validate_time(now);
    failed_grasp_ = true; retry_grasp_ = automatic_; index_ = 0;
    error_ = std::string("Drop planning failed; opening then ") +
        (automatic_ ? "retrying another object" : "going home");
    issue(now);
  }
  // Discard a pre-motion plan, failed or awaiting user confirmation.
  // Execution must be stopped before selecting another plan.
  void discard_grasp(std::string reason) {
    if (state_ != "generate" && state_ != "plan_grasp" && state_ != "confirm")
      throw std::logic_error("grasp retry requires a pre-motion planning phase");
    state_ = "idle"; object_id_ = -1;
    error_ = std::move(reason); ++token_;
  }
  void abort() { error_ = "Aborted"; state_ = "aborted"; ++token_; }
  void reset() {
    if (busy()) throw std::logic_error("stop task before reset");
    state_ = "idle"; object_id_ = -1; drop_reached_ = false; error_.clear(); ++token_;
  }
  void tick(double now) {
    validate_time(now);
    if (actionable() && now > deadline_) fail("Task action timed out: " + state_);
  }
  bool busy() const { return state_ != "idle" && state_ != "error" && state_ != "aborted"; }
  bool actionable() const { return busy() && state_ != "confirm"; }
  const std::string& state() const { return state_; }
  const std::string& error() const { return error_; }
  std::uint64_t token() const { return token_; }
  int object_id() const { return object_id_; }
  bool gather_finished() const { return gather_finished_; }
  bool drop_reached() const { return drop_reached_; }
  bool mapping_ready(std::uint64_t generation, int updates = 2) {
    if (updates < 1) throw std::invalid_argument("mapping updates must be positive");
    if (state_ != "attach") throw std::logic_error("not in attachment phase");
    if (wait_token_ != token_ || wait_after_gather_ != gather_finished_) {
      wait_token_ = token_;
      wait_after_gather_ = gather_finished_;
      wait_generation_ = generation;
    }
    return generation >= wait_generation_ && generation - wait_generation_ >= static_cast<std::uint64_t>(updates);
  }
  int robot_mask_dilation(int configured) const {
    // Online MPC must see the normal robot-filtered scene throughout motion.
    // Reveal held geometry only after lift, while the controller is Holding.
    const bool gathering = state_ == "attach" && !gather_finished_;
    return gathering ? kHeldObjectRobotMaskDilation : configured;
  }
 private:
  const std::vector<std::string>& steps() const {
    static const std::vector<std::string> home_steps{"plan_home", "home"};
    static const std::vector<std::string> failed_steps{"release", "detach", "plan_home", "home"};
    static const std::vector<std::string> value{
      "open", "generate", "plan_grasp", "confirm", "approach", "insert",
      "close", "lift", "attach", "plan_transfer",
      "transfer", "release", "detach", "plan_home", "home"};
    return failed_grasp_ ? failed_steps : home_ ? home_steps : value;
  }
  static void validate_time(double now) {
    if (!std::isfinite(now) || now < 0) throw std::invalid_argument("invalid monotonic time");
  }
  void issue(double now) {
    validate_time(now); state_ = steps().at(index_); ++token_;
    deadline_ = now + 120.0;
  }
  std::string state_{"idle"}, error_;
  std::size_t index_{0};
  std::uint64_t token_{0};
  int object_id_{-1};
  bool automatic_{false}, home_{false}, failed_grasp_{false}, retry_grasp_{false};
  bool gather_finished_{false}, drop_reached_{false};
  std::uint64_t wait_token_{0}, wait_generation_{0};
  bool wait_after_gather_{false};
  double deadline_{0};
};
}  // namespace robot_deploy
