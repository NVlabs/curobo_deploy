// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/controller_client.h>
#include <yam_controller/ipc_protocol.hpp>
#include <yam_controller/trajectory.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace robot_deploy {
namespace {
std::uint64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr std::uint64_t kFeedbackAge = 250000000, kAckTimeout = 1000000000;
std::uint64_t deadline(std::uint64_t now, double seconds) {
  if (!std::isfinite(seconds) || seconds < 0 ||
      seconds >= (std::numeric_limits<std::uint64_t>::max() - now) / 1.e9)
    throw std::invalid_argument("Invalid command deadline");
  return now + static_cast<std::uint64_t>(seconds * 1.e9);
}
}

class ControllerClient::Impl {
 public:
  Impl(const std::string& path, ExecutionMode mode) : mode_(mode) {
    if (mode == ExecutionMode::Preview) return;
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.empty() || path.find('\0') != std::string::npos || path.size() >= sizeof(address.sun_path))
      throw std::invalid_argument("Invalid controller socket path");
    std::copy(path.begin(), path.end(), address.sun_path);
    fd_ = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd_ < 0) throw std::runtime_error("Cannot create controller socket");
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
      const int error = errno;
      ::close(fd_); fd_ = -1;
      throw std::runtime_error("Cannot connect controller: " + std::string(std::strerror(error)));
    }
    try { receiver_ = std::thread([this] { receive(); }); }
    catch (...) { ::close(fd_); fd_ = -1; throw; }
  }

  ~Impl() {
    if (fd_ < 0) return;
    try {
      {
        std::lock_guard lock(mutex_);
        if (status_.pending && status_.feedback) stop_locked();
      }
      // Never block shutdown on an unresponsive daemon or execute home/open.
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
      while (std::chrono::steady_clock::now() < end) {
        { std::lock_guard lock(mutex_); if (!status_.pending) break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    } catch (...) {}
    quitting_ = true;
    ::shutdown(fd_, SHUT_RDWR);
    if (receiver_.joinable()) receiver_.join();
    ::close(fd_);
  }

  ControllerStatus status() {
    std::lock_guard lock(mutex_);
    update_pending();
    return status_;
  }

  const ControllerFeedback& ready(bool stopping = false) {
    if (mode_ != ExecutionMode::Execute) throw std::logic_error("Preview cannot send robot commands");
    const auto now = monotonic_ns();
    if (!status_.feedback || now < status_.feedback->sample_ns || now - status_.feedback->sample_ns > kFeedbackAge)
      throw std::logic_error("Fresh controller feedback required");
    update_pending();
    const auto& feedback = *status_.feedback;
    if (!stopping && (!status_.error.empty() || status_.pending || feedback.fault || feedback.state != 1 ||
                     feedback.accepted != feedback.applied))
      throw std::logic_error(status_.error.empty() ? "Acknowledged fault-free Holding required" : status_.error);
    return feedback;
  }

  template<class Packet>
  std::uint64_t send(Packet packet, double duration, bool stopping = false) {
    const auto& feedback = ready(stopping);
    const auto now = monotonic_ns();
    const auto last = std::max({sequence_, feedback.accepted, feedback.applied, now});
    if (last == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("Controller sequence exhausted");
    const auto until = deadline(now, duration);
    packet.payload.sequence = sequence_ = last + 1;
    packet.payload.generated_monotonic_ns = now;
    packet.payload.start_monotonic_ns = now + 50000000;
    packet.payload.valid_until_monotonic_ns = until;
    // Mark pending before send; an uncertain delivery can never be retried.
    status_.pending = sequence_;
    resetting_ = false;
    sent_ns_ = now; deadline_ns_ = until; stopping_ = stopping;
    const auto bytes = ::send(fd_, &packet, sizeof(packet), MSG_DONTWAIT | MSG_NOSIGNAL);
    if (bytes != static_cast<ssize_t>(sizeof(packet))) {
      status_.error = "Controller delivery unconfirmed; command was not retried";
      throw std::runtime_error(status_.error);
    }
    if (stopping) status_.error.clear();
    return sequence_;
  }

  std::uint64_t stop_locked() {
    ready(true);
    if (stopping_ && status_.pending) return status_.pending;
    yam::ipc::CommandPacketV2 packet;
    packet.payload.control_mode = yam::ControlMode::kStop;
    packet.payload.speed_scale = 0;
    packet.payload.payload_mass_kg = status_.payload_mass_kg;
    return send(packet, 5., true);
  }

  void update_pending() {
    if (feedback_failed_) return;
    if (!status_.pending || !status_.feedback) return;
    const auto now = monotonic_ns();
    const auto& f = *status_.feedback;
    if (resetting_) {
      if (now < f.sample_ns || now - f.sample_ns > kFeedbackAge) {
        status_.error = "Reset unconfirmed: stale controller feedback";
        resetting_ = false;
      } else if (f.accepted > status_.pending || f.applied > status_.pending) {
        status_.error = "Reset superseded; holding unconfirmed";
        resetting_ = false;
      } else if (f.accepted == status_.pending && f.applied == status_.pending && f.state == 1 && !f.fault) {
        status_.pending = 0;
        resetting_ = false;
        status_.error.clear();
      } else if (now - sent_ns_ > kAckTimeout) {
        status_.error = "Reset not applied; protective stop must be settled with healthy feedback. No retry sent";
        resetting_ = false;
      }
      return;
    }
    if (now < f.sample_ns || now - f.sample_ns > kFeedbackAge) {
      if (status_.error.empty()) status_.error = "Stale controller feedback";
    } else if (f.fault || f.state >= 5) {
      if (status_.error.empty()) status_.error = "Controller protection active";
    } else if (f.accepted > status_.pending || f.applied > status_.pending) {
      status_.error = "Controller command superseded; completion unconfirmed";
    } else if (f.accepted == status_.pending && f.applied == status_.pending && f.state == 1) {
      if (status_.error.empty() || stopping_) {
        status_.pending = 0; stopping_ = false;
      }
    } else if (now - sent_ns_ > kAckTimeout && f.accepted < status_.pending) {
      if (status_.error.empty()) status_.error = "Controller command not acknowledged; no retry sent";
    } else if (now > deadline_ns_ && status_.error.empty()) {
      status_.error = "Controller completion unconfirmed";
    }
  }

  void receive() noexcept {
    try {
      while (!quitting_) {
        pollfd descriptor{fd_, POLLIN, 0};
        const auto result = ::poll(&descriptor, 1, 50);
        if (result < 0 && errno == EINTR) continue;
        if (result < 0) throw std::runtime_error("Controller feedback poll failed");
        if (!result) continue;
        yam::ipc::StatePacketV2 packet;
        iovec buffer{&packet, sizeof(packet)};
        msghdr message{}; message.msg_iov = &buffer; message.msg_iovlen = 1;
        const auto size = ::recvmsg(fd_, &message, MSG_DONTWAIT);
        if (size < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        if (size <= 0) throw std::runtime_error("Controller connection lost");
        if (size != sizeof(packet) || (message.msg_flags & MSG_TRUNC) ||
            packet.header.magic != yam::ipc::kMagic || packet.header.abi_version != yam::kAbiVersion ||
            packet.header.message_type != yam::ipc::MessageType::kJointState ||
            packet.header.payload_size != sizeof(yam::JointStateV2) ||
            packet.payload.abi_version != yam::kAbiVersion || packet.payload.num_joints != 7)
          throw std::runtime_error("Malformed controller feedback packet");
        const auto& p = packet.payload;
        if (p.sample_monotonic_ns > monotonic_ns() ||
            static_cast<unsigned>(p.controller_state) > 6 || static_cast<unsigned>(p.fault_code) > 17)
          throw std::runtime_error("Invalid controller feedback timestamp or state");
        ControllerFeedback f;
        f.sample_ns = p.sample_monotonic_ns; f.sequence = p.sequence;
        f.accepted = p.accepted_command_sequence; f.applied = p.applied_command_sequence;
        f.state = static_cast<unsigned>(p.controller_state); f.fault = static_cast<unsigned>(p.fault_code);
        for (std::size_t j = 0; j < 7; ++j) {
          if (!std::isfinite(p.position[j]) || !std::isfinite(p.velocity[j]) || !std::isfinite(p.command_position[j]))
            throw std::runtime_error("Nonfinite controller feedback");
          f.position[j] = p.position[j]; f.velocity[j] = p.velocity[j]; f.command_position[j] = p.command_position[j];
          f.effort[j] = p.effort[j]; f.command_effort[j] = p.command_effort[j];
          if (!std::isfinite(f.effort[j]) || !std::isfinite(f.command_effort[j]))
            throw std::runtime_error("Nonfinite controller effort feedback");
        }
        std::lock_guard lock(mutex_);
        if (!status_.feedback || f.sample_ns >= status_.feedback->sample_ns) status_.feedback = f;
        update_pending();
      }
    } catch (const std::exception& error) {
      std::lock_guard lock(mutex_);
      feedback_failed_ = true;
      if (!quitting_) status_.error = error.what();
    }
  }

  ExecutionMode mode_;
  int fd_{-1};
  std::thread receiver_;
  std::atomic<bool> quitting_{false};
  mutable std::mutex mutex_;
  ControllerStatus status_;
  std::uint64_t sequence_{0}, sent_ns_{0}, deadline_ns_{0};
  bool stopping_{false};
  bool resetting_{false}, feedback_failed_{false};
  std::uint64_t command_revision_{0};
};

ControllerClient::ControllerClient(const std::string& path, ExecutionMode mode)
    : impl_(std::make_unique<Impl>(path, mode)) {}
ControllerClient::~ControllerClient() = default;
ControllerStatus ControllerClient::status() const { return impl_->status(); }
JointPosition ControllerClient::held_planning_position() const {
  std::lock_guard lock(impl_->mutex_);
  return impl_->ready().command_position;
}
std::uint64_t ControllerClient::stop() {
  std::lock_guard lock(impl_->mutex_);
  ++impl_->command_revision_;
  return impl_->stop_locked();
}
std::uint64_t ControllerClient::reset_fault() {
  std::lock_guard lock(impl_->mutex_);
  const auto& f = impl_->ready(true);
  if (impl_->feedback_failed_) throw std::logic_error(impl_->status_.error);
  if (impl_->resetting_) throw std::logic_error("Wait for the reset acknowledgement");
  if (f.state != 5 || !f.fault)
    throw std::logic_error("Reset requires a protective stop; hard faults require driver restart");
  const auto now = monotonic_ns();
  const auto last = std::max({impl_->sequence_, f.accepted, f.applied, now});
  if (last == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("Controller sequence exhausted");
  yam::ipc::FaultResetPacketV2 packet;
  packet.sequence = impl_->sequence_ = last + 1;
  packet.generated_monotonic_ns = now;
  ++impl_->command_revision_;
  impl_->status_.pending = packet.sequence;
  impl_->sent_ns_ = now;
  impl_->resetting_ = true;
  impl_->stopping_ = false;
  impl_->status_.error.clear();
  if (::send(impl_->fd_, &packet, sizeof(packet), MSG_DONTWAIT | MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof(packet))) {
    impl_->status_.error = "Reset delivery unconfirmed; no retry sent";
    throw std::runtime_error(impl_->status_.error);
  }
  return packet.sequence;
}
std::uint64_t ControllerClient::send_phase(const RetimedMotionPhase& phase, double speed, const std::function<bool()>& permit) {
  ControllerFeedback feedback;
  std::uint64_t revision;
  { std::lock_guard lock(impl_->mutex_); feedback = impl_->ready(); revision = impl_->command_revision_; }
  const double duration = admit_phase(phase, speed, feedback.command_position);
  yam::ipc::RetimedSplinePacketV2 packet;
  auto& command = packet.payload;
  command.num_spatial_controls = phase.spatial_controls.size();
  command.speed_scale = speed; command.payload_mass_kg = phase.payload_mass_kg;
  command.gripper_position = feedback.command_position[6];
  for (std::size_t i = 0; i < phase.spatial_controls.size(); ++i)
    std::copy(phase.spatial_controls[i].begin(), phase.spatial_controls[i].end(), command.spatial_controls[i]);
  std::copy(phase.timing_controls.begin(), phase.timing_controls.end(), command.timing_controls);
  std::lock_guard lock(impl_->mutex_);
  if (permit && !permit()) throw std::logic_error("Command cancelled before commit");
  const auto& current = impl_->ready();
  if (revision != impl_->command_revision_ || current.accepted != feedback.accepted ||
      current.command_position != feedback.command_position)
    throw std::logic_error("Controller reference changed during trajectory admission");
  ++impl_->command_revision_;
  impl_->status_.payload_mass_kg = phase.payload_mass_kg;
  return impl_->send(packet, duration + 5.1);
}
std::uint64_t ControllerClient::set_gripper(bool closed, float speed, const std::function<bool()>& permit) {
  ExecutionSpeeds{speed, 1}.validate();
  std::array<double, 7> held;
  float payload;
  std::uint64_t revision;
  { std::lock_guard lock(impl_->mutex_); held = impl_->ready().command_position;
    payload = impl_->status_.payload_mass_kg; revision = impl_->command_revision_; }
  yam::ipc::CommandPacketV2 packet;
  packet.payload.num_control_points = 7;
  packet.payload.knot_dt_s = .125;  // Existing nominal 0.5 second gripper target.
  packet.payload.speed_scale = speed;
  packet.payload.payload_mass_kg = payload;
  for (std::size_t i = 0; i < 7; ++i) {
    std::copy(held.begin(), held.end(), packet.payload.control_points[i]);
    if (i >= 3) packet.payload.control_points[i][6] = closed ? 0 : -.045;
  }
  const auto now = monotonic_ns();
  packet.payload.start_monotonic_ns = now + 50000000;
  packet.payload.valid_until_monotonic_ns = deadline(now, 10.1);
  yam::KinematicState predicted; predicted.position = held;
  const auto admitted = yam::TrajectoryBuilder(yam::ControllerConfig::yamDefaults()).build(packet.payload, predicted);
  if (!admitted.ok) throw std::invalid_argument("Gripper admission: " + admitted.message);
  std::lock_guard lock(impl_->mutex_);
  if (permit && !permit()) throw std::logic_error("Command cancelled before commit");
  const auto& current = impl_->ready();
  if (revision != impl_->command_revision_ || current.command_position != held)
    throw std::logic_error("Controller reference changed during gripper admission");
  ++impl_->command_revision_;
  return impl_->send(packet, admitted.trajectory.durationS() + 5.1);
}
std::uint64_t ControllerClient::set_payload(float mass, const std::function<bool()>& permit) {
  if (!std::isfinite(mass) || (mass != 0 && mass != .1F))
    throw std::invalid_argument("Payload must be 0 or 0.1 kg");
  std::lock_guard lock(impl_->mutex_);
  if (permit && !permit()) throw std::logic_error("Payload command cancelled before commit");
  impl_->ready();
  yam::ipc::CommandPacketV2 packet;
  packet.payload.control_mode = yam::ControlMode::kStop;
  packet.payload.speed_scale = 0;
  packet.payload.payload_mass_kg = mass;
  ++impl_->command_revision_;
  impl_->status_.payload_mass_kg = mass;
  return impl_->send(packet, 5.);
}
}  // namespace robot_deploy
