// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/task_executor.h>
#include "task_policy.h"

#include <atomic>
#include <functional>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <pthread.h>

namespace robot_deploy {
namespace {
double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}
class TaskExecutor::Impl {
 public:
  explicit Impl(ControllerClient& client) : controller(client), worker([this] { run(); }) {}
  ~Impl() {
    try { if (status().active || controller.status().pending) stop(); } catch (...) {}
    quitting = true;
    if (worker.joinable()) worker.join();
  }
  TaskStatus status() {
    std::lock_guard lock(mutex);
    return {resetting ? "resetting_fault" : manual ? "gripper_action" : task.state(), error.empty() ? task.error() : error,
            work, manual ? manual_token : task.token(), resetting || manual || task.busy(),
            !manual && task.drop_reached()};
  }
  void require_idle() {
    if (stopping || resetting || task.busy() || manual) throw std::logic_error("Task is already active");
    const auto state = controller.status();
    if (!state.error.empty() || state.pending || !state.feedback ||
        seconds() - state.feedback->sample_ns / 1.e9 > .25 ||
        state.feedback->fault || state.feedback->state != 1 ||
        state.feedback->accepted != state.feedback->applied)
      throw std::logic_error("Fresh acknowledged fault-free Holding required");
    task.reset(); work = WorkKind::None; action_token = 0; error.clear();
  }
  void check_token(std::uint64_t token, WorkKind expected) {
    if (token != task.token() || work != expected || expected == WorkKind::None)
      throw std::logic_error("Stale task work completion");
  }
  void fail(std::string reason) {
    ++command_epoch; dispatch = {};
    error = std::move(reason); manual = false; task.fail(error); work = WorkKind::None;
    try { controller.stop(); }
    catch (const std::exception& e) { error += "; hold unconfirmed: " + std::string(e.what()); }
  }
  void stop() {
    stopping = true;
    ++command_epoch;
    // Controller admission is outside task/status locks. The atomic permit
    // prevents a packet being committed after this Hold, even if CPU admission
    // was already in progress on the control owner.
    std::string stop_error;
    try { controller.stop(); }
    catch (const std::exception& e) { stop_error = e.what(); }
    std::lock_guard lock(mutex);
    if (task.busy()) task.abort();
    work = WorkKind::None; action_token = 0;
    grasp.reset(); next.reset(); manual = false; ++manual_token; dispatch = {};
    resetting = false;
    if (!stop_error.empty()) error = "Hold unconfirmed: " + stop_error;
    stopping = false;
  }
  void queue_gripper(bool closed, float speed) {
    const auto token = command_epoch.load();
    dispatch = [this, closed, speed, token] {
      controller.set_gripper(closed, speed, [this, token] { return !stopping && command_epoch == token; });
    };
  }
  void queue_phase(RetimedMotionPhase phase, float speed) {
    const auto token = command_epoch.load();
    dispatch = [this, phase = std::move(phase), speed, token] {
      controller.send_phase(phase, speed, [this, token] { return !stopping && command_epoch == token; });
    };
  }
  void queue_payload(float mass) {
    const auto token = command_epoch.load();
    dispatch = [this, mass, token] {
      controller.set_payload(mass, [this, token] { return !stopping && command_epoch == token; });
    };
  }
  void advance() {
    if (stopping) return;
    if (resetting) {
      const auto state = controller.status();
      if (!state.error.empty()) {
        error = state.error; task.fail(error); resetting = false;
      } else if (!state.pending && state.feedback && !state.feedback->fault && state.feedback->state == 1) {
        resetting = false;
      }
      return;
    }
    if (manual) {
      const auto state = controller.status();
      if (!state.error.empty()) throw std::runtime_error(state.error);
      if (!state.feedback || seconds() - state.feedback->sample_ns / 1.e9 > .25)
        throw std::runtime_error("Stale controller feedback");
      if (work != WorkKind::None) return;
      if (manual_stage == 0) {
        if (!manual_clear) queue_gripper(manual_closed, speeds.arm);
        manual_stage = 1; return;
      }
      if (state.pending) return;
      if (manual_stage == 1) {
        if (manual_closed) { manual = false; return; }
        if (std::abs(state.feedback->position[6] + .045F) > .004F)
          throw std::runtime_error("Open gripper before clearing attached spheres");
        queue_payload(0); manual_stage = 2; return;
      }
      work = WorkKind::Detach; return;
    }
    if (!task.busy()) return;
    const auto now = seconds();
    task.tick(now);
    if (!task.busy()) { fail(task.error()); return; }
    const auto state = controller.status();
    if (!state.error.empty()) { fail(state.error); return; }
    if (!state.feedback || now - state.feedback->sample_ns / 1.e9 > .25) { fail("Stale controller feedback"); return; }
    if (work != WorkKind::None) return;
    const auto& phase = task.state();
    if (phase == "confirm") { task.confirm(now); return; }
    if (phase == "generate" || phase == "plan_grasp") { task.complete(task.token(), now); return; }
    if (phase == "attach") { work = WorkKind::Attach; return; }
    if (phase == "plan_transfer" || phase == "plan_home") {
      if (!next) { work = phase == "plan_transfer" ? WorkKind::TransferPlan : WorkKind::HomePlan; return; }
      task.complete(task.token(), now); action_token = 0; return;
    }
    if (action_token != task.token()) {
      if (phase == "open" || phase == "release") queue_gripper(false, speeds.arm);
      else if (phase == "close") queue_gripper(true, speeds.arm);
      else if (phase == "detach") queue_payload(0);
      else {
        if (phase == "approach" || phase == "insert" || phase == "lift") {
          const int index = phase == "approach" ? 0 : phase == "insert" ? 1 : 2;
          queue_phase(grasp->phases[index], speeds.for_phase(grasp->phases[index].kind));
        } else if (phase == "transfer" || phase == "home") {
          if (!next) throw std::logic_error("Missing executable task plan");
          queue_phase(next->phases[0], speeds.arm);
        } else throw std::logic_error("Unsupported task phase");
      }
      action_token = task.token(); settle_since = 0;
      return;
    }
    if (state.pending || !state.feedback) return;
    if ((phase == "open" || phase == "release") && std::abs(state.feedback->position[6] + .045) > .004)
      throw std::runtime_error("Gripper opening unconfirmed; payload retained");
    if (phase == "close") {
      bool settled = true;
      for (std::size_t j = 0; j < 7; ++j)
        settled = settled && std::abs(state.feedback->velocity[j]) <= (j == 6 ? .002 : .05);
      if (!settled) { settle_since = 0; return; }
      if (!settle_since) settle_since = now;
      if (now - settle_since < .25) return;
    }
    if (phase == "detach") { work = WorkKind::Detach; return; }
    if (phase == "transfer" || phase == "home") next.reset();
    task.complete(task.token(), now);
    if (!task.busy()) grasp.reset();
  }
  void run() noexcept {
    pthread_setname_np(pthread_self(), "native-control");
    while (!quitting) {
      std::function<void()> action;
      std::uint64_t token;
      {
        std::lock_guard lock(mutex);
        try { advance(); }
        catch (const std::exception& e) { fail(e.what()); }
        action = std::move(dispatch); dispatch = {}; token = command_epoch;
      }
      if (action && !stopping && token == command_epoch) {
        try { action(); }
        catch (const std::exception& e) {
          std::lock_guard lock(mutex);
          if (!stopping && token == command_epoch) fail(e.what());
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  ControllerClient& controller;
  mutable std::mutex mutex;
  PickPlaceTask task;
  WorkKind work{WorkKind::None};
  std::string error;
  std::function<void()> dispatch;
  std::atomic<bool> stopping{false};
  std::atomic<std::uint64_t> command_epoch{0};
  ExecutionSpeeds speeds;
  int minimum_points{kMinimumGraspPoints};
  std::optional<RetimedPlan> grasp, next;
  std::uint64_t action_token{0};
  double settle_since{0};
  bool manual{false}, manual_closed{false}, manual_clear{false};
  bool resetting{false};
  int manual_stage{0};
  std::uint64_t manual_token{0};
  std::atomic<bool> quitting{false};
  std::thread worker;
};
TaskExecutor::TaskExecutor(ControllerClient& controller) : impl_(std::make_unique<Impl>(controller)) {}
TaskExecutor::~TaskExecutor() = default;
TaskStatus TaskExecutor::status() const { return impl_->status(); }
void TaskExecutor::stop() { impl_->stop(); }
void TaskExecutor::reset_fault() {
  std::lock_guard lock(impl_->mutex);
  if (impl_->resetting) throw std::logic_error("Wait for the reset acknowledgement");
  // Only a latched protective stop can enter recovery. Cancel all task work
  // before sending the reset; the daemon independently checks stationarity.
  const auto state = impl_->controller.status();
  if (!state.feedback || state.feedback->state != 5 || !state.feedback->fault ||
      seconds() - state.feedback->sample_ns / 1.e9 > .25)
    throw std::logic_error("Reset requires fresh protective-stop feedback");
  ++impl_->command_epoch;
  if (impl_->task.busy()) impl_->task.abort();
  impl_->task.reset(); impl_->work = WorkKind::None; impl_->action_token = 0;
  impl_->grasp.reset(); impl_->next.reset(); impl_->dispatch = {};
  impl_->manual = false; ++impl_->manual_token; impl_->error.clear();
  try {
    impl_->controller.reset_fault();
    impl_->resetting = true;
  } catch (const std::exception& e) {
    impl_->error = e.what(); impl_->task.fail(impl_->error);
    throw;
  }
}
void TaskExecutor::manual_gripper(bool closed, float speed, bool clear_only) {
  ExecutionSpeeds{speed, 1}.validate();
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle();
  impl_->manual = true; impl_->manual_closed = closed; impl_->manual_clear = clear_only;
  impl_->manual_stage = 0; ++impl_->manual_token; impl_->speeds.arm = speed;
}
void TaskExecutor::start_pick(int object, RetimedPlan plan, bool automatic, int minimum_points, const std::function<bool()>& permit) {
  if (minimum_points < kMinimumGraspPoints || minimum_points > 200)
    throw std::invalid_argument("Attachment points must be in [1, 200]");
  preflight_plan(plan);
  if (plan.phases.size() != 3) throw std::invalid_argument("Pick requires three retimed phases");
  const auto version = impl_->command_epoch.load();
  const auto feedback = impl_->controller.status();
  if (!feedback.feedback || feedback.payload_mass_kg != 0) throw std::logic_error("Holding without payload required");
  admit_phase(plan.phases.front(), plan.speeds.arm, feedback.feedback->command_position);
  std::lock_guard lock(impl_->mutex);
  if (version != impl_->command_epoch || (permit && !permit())) throw std::logic_error("Task start cancelled");
  impl_->require_idle();
  if (impl_->controller.status().feedback->command_position != feedback.feedback->command_position)
    throw std::logic_error("Controller reference changed during task admission");
  impl_->task.select(object, automatic, seconds());
  impl_->speeds = plan.speeds; impl_->grasp = std::move(plan); impl_->next.reset();
  impl_->minimum_points = minimum_points;
}
void TaskExecutor::start_home(RetimedPlan plan, const std::function<bool()>& permit) {
  if (plan.phases.size() != 1 || plan.phases[0].kind != PhaseKind::Home)
    throw std::invalid_argument("Home requires one home phase");
  start_move(std::move(plan), permit);
}
void TaskExecutor::start_move(RetimedPlan plan, const std::function<bool()>& permit) {
  preflight_plan(plan);
  if (plan.phases.size() != 1 || (plan.phases[0].kind != PhaseKind::Home && plan.phases[0].kind != PhaseKind::Transfer))
    throw std::invalid_argument("Move requires one retimed home or transfer phase");
  const auto version = impl_->command_epoch.load();
  const auto feedback = impl_->controller.status();
  if (!feedback.feedback || plan.phases[0].payload_mass_kg != feedback.payload_mass_kg)
    throw std::logic_error("Home plan payload differs from held payload");
  admit_phase(plan.phases[0], plan.speeds.arm, feedback.feedback->command_position);
  std::lock_guard lock(impl_->mutex);
  if (version != impl_->command_epoch || (permit && !permit())) throw std::logic_error("Task start cancelled");
  impl_->require_idle();
  if (impl_->controller.status().feedback->command_position != feedback.feedback->command_position)
    throw std::logic_error("Controller reference changed during task admission");
  impl_->speeds = plan.speeds; impl_->next = std::move(plan);
  impl_->task.go_home(seconds());
}
void TaskExecutor::complete_attachment(std::uint64_t token, int count, bool retry) {
  std::lock_guard lock(impl_->mutex);
  impl_->check_token(token, WorkKind::Attach);
  impl_->task.gathered(count, seconds(), impl_->minimum_points, retry);
  impl_->task.complete(token, seconds()); impl_->work = WorkKind::None;
}
void TaskExecutor::complete_detachment(std::uint64_t token) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->manual) {
    if (token != impl_->manual_token || impl_->work != WorkKind::Detach)
      throw std::logic_error("Stale manual detachment completion");
    const auto state = impl_->controller.status();
    if (state.pending || !state.error.empty() || state.payload_mass_kg != 0)
      throw std::logic_error("Manual detachment requires acknowledged zero payload");
    impl_->manual = false; impl_->work = WorkKind::None; return;
  }
  impl_->check_token(token, WorkKind::Detach);
  const auto state = impl_->controller.status();
  if (state.pending || !state.error.empty() || state.payload_mass_kg != 0)
    throw std::logic_error("Detachment requires acknowledged zero payload");
  impl_->task.complete(token, seconds()); impl_->work = WorkKind::None;
  if (!impl_->task.busy()) impl_->grasp.reset();
}
void TaskExecutor::complete_plan(std::uint64_t token, RetimedPlan plan) {
  preflight_plan(plan);
  std::lock_guard lock(impl_->mutex);
  const auto expected = impl_->work;
  if (expected != WorkKind::TransferPlan && expected != WorkKind::HomePlan)
    throw std::logic_error("Task is not waiting for a plan");
  impl_->check_token(token, expected);
  const auto kind = expected == WorkKind::TransferPlan ? PhaseKind::Transfer : PhaseKind::Home;
  const float mass = impl_->controller.status().payload_mass_kg;
  if (plan.phases.size() != 1 || plan.phases[0].kind != kind || plan.phases[0].payload_mass_kg != mass ||
      plan.speeds.arm != impl_->speeds.arm || plan.speeds.grasp_insertion != impl_->speeds.grasp_insertion)
    throw std::invalid_argument("Task plan speed, phase, or payload differs from active operation");
  impl_->next = std::move(plan); impl_->work = WorkKind::None;
}
void TaskExecutor::retry_plan(std::uint64_t token) {
  std::lock_guard lock(impl_->mutex);
  impl_->check_token(token, impl_->work);
  if (impl_->work == WorkKind::TransferPlan) impl_->task.retry_transfer(seconds());
  else if (impl_->work == WorkKind::HomePlan) impl_->task.retry_home(seconds());
  else throw std::logic_error("Task is not waiting for a plan");
}
void TaskExecutor::fail_work(std::uint64_t token, std::string reason, bool release_failed_transfer) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->manual) {
    if (token != impl_->manual_token) throw std::logic_error("Stale manual work completion");
  } else impl_->check_token(token, impl_->work);
  if (release_failed_transfer && impl_->work == WorkKind::TransferPlan) {
    impl_->task.drop_failed(seconds());
    impl_->work = WorkKind::None;
    impl_->action_token = 0;
    impl_->next.reset();
    impl_->error.clear();
    return;
  }
  impl_->fail(std::move(reason));
}
}  // namespace robot_deploy
