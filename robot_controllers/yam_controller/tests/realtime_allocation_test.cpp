// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/config.hpp"
#include "yam_controller/controller.hpp"
#include "yam_controller/dynamics.hpp"
#include "yam_controller/robot_io.hpp"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <thread>

namespace {

std::atomic<std::size_t> allocations{0};
thread_local bool pause_next_allocation = false;
std::atomic<bool> builder_paused{false};
std::atomic<bool> release_builder{false};

class AllocationTestIo final : public yam::RobotIo {
public:
    bool arm(
        const yam::ArmRequest&,
        yam::JointSample& initial_sample,
        std::string&) override {
        armed_ = true;
        initial_sample = sample_;
        return true;
    }
    void disarm() noexcept override { armed_ = false; }
    bool read(yam::JointSample& sample) noexcept override {
        sample = sample_;
        return armed_;
    }
    bool write(const yam::JointCommand&, std::uint64_t) noexcept override {
        return armed_;
    }
    [[nodiscard]] bool armed() const noexcept override { return armed_; }
    [[nodiscard]] yam::RobotIoFault fault() const noexcept override {
        return yam::RobotIoFault::kNone;
    }

private:
    bool armed_{false};
    yam::JointSample sample_{};
};

}  // namespace

void* operator new(std::size_t size) {
    if (pause_next_allocation) {
        pause_next_allocation = false;
        builder_paused.store(true, std::memory_order_release);
        while (!release_builder.load(std::memory_order_acquire)) std::this_thread::yield();
    }
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* memory = std::malloc(size)) {
        return memory;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

int main() {
    yam::ControllerConfig config = yam::ControllerConfig::yamDefaults();
    yam::Controller controller(
        config,
        std::make_unique<AllocationTestIo>(),
        yam::makeZeroDynamics());
    std::string error;
    assert(controller.arm(error));

    yam::CubicBSplineCommandV2 freedrive;
    freedrive.sequence = 1;
    freedrive.generated_monotonic_ns = 1'000'000'000ULL;
    freedrive.start_monotonic_ns = 1'004'000'000ULL;
    freedrive.valid_until_monotonic_ns = 20'000'000'000ULL;
    freedrive.control_mode = yam::ControlMode::kFreedrive;
    freedrive.speed_scale = 0.0;
    assert(controller.submitCommand(
        freedrive, freedrive.generated_monotonic_ns, error));

    const std::size_t before = allocations.load(std::memory_order_relaxed);
    std::uint64_t now_ns = 1'000'000'000ULL;
    for (int tick = 0; tick < 1'000; ++tick) {
        now_ns += 4'000'000ULL;
        assert(controller.step(now_ns));
    }
    const std::size_t after = allocations.load(std::memory_order_relaxed);
    assert(after == before);
    // Reset and the complete RT recovery path remain allocation-free.
    now_ns = freedrive.valid_until_monotonic_ns;
    for (int tick = 0; tick < 200; ++tick) {
        now_ns += 4'000'000ULL;
        assert(controller.step(now_ns));
    }
    assert(controller.state() == yam::ControllerState::kProtectiveStop);
    const auto before_reset = allocations.load(std::memory_order_relaxed);
    assert(controller.requestFaultReset(2, now_ns, now_ns, error));
    assert(controller.step(now_ns + 4'000'000ULL));
    assert(controller.state() == yam::ControllerState::kHolding);
    assert(controller.fault() == yam::FaultCode::kNone);
    assert(allocations.load(std::memory_order_relaxed) == before_reset);
    controller.disarm();

    yam::TrajectoryBuilder braking_builder(config);
    yam::KinematicState braking_start{};
    braking_start.velocity[0] = 3.2;
    yam::QuinticTrajectory braking_trajectory;
    const auto before_braking = allocations.load(std::memory_order_relaxed);
    assert(braking_builder.makeStopRealtime(1, now_ns, braking_start, braking_trajectory));
    assert(allocations.load(std::memory_order_relaxed) == before_braking);

    // Deterministic submission/activation race: pause the non-RT builder at
    // its first allocation, after it captured the outgoing reference. Let a
    // pending command activate, then finish building against the stale snapshot.
    yam::Controller race(config, std::make_unique<AllocationTestIo>(), yam::makeZeroDynamics());
    assert(race.arm(error));
    yam::CubicBSplineCommandV2 first;
    first.sequence = 1;
    first.generated_monotonic_ns = 1'000'000'000ULL;
    first.start_monotonic_ns = 1'020'000'000ULL;
    first.valid_until_monotonic_ns = 5'000'000'000ULL;
    first.num_control_points = 4;
    first.knot_dt_s = .5;
    for (int i = 0; i < 4; ++i) first.control_points[i][0] = .005 * i;
    assert(race.submitCommand(first, first.generated_monotonic_ns, error));
    assert(race.step(1'004'000'000ULL)); // First command becomes pending.
    auto second = first;
    second.sequence = 2;
    second.start_monotonic_ns = 1'040'000'000ULL;
    std::thread builder([&] {
        pause_next_allocation = true;
        std::string build_error;
        assert(race.submitCommand(second, second.generated_monotonic_ns, build_error));
    });
    while (!builder_paused.load(std::memory_order_acquire)) std::this_thread::yield();
    assert(race.step(first.start_monotonic_ns));
    release_builder.store(true, std::memory_order_release);
    builder.join();
    assert(race.step(second.start_monotonic_ns));
    // Stale submissions are discarded, without interrupting the valid motion.
    assert(race.fault() == yam::FaultCode::kNone);
    assert(race.state() == yam::ControllerState::kTracking);
    yam::JointStateV2 state;
    while (race.pollState(state)) {}
    assert(state.applied_command_sequence == 1); // Stale command never applied.
    // Retimed evaluation, activation, completion and controlled stopping use
    // fixed storage. Reject replacing a moving spline with another spline.
    yam::Controller spline(config, std::make_unique<AllocationTestIo>(), yam::makeZeroDynamics());
    assert(spline.arm(error));
    now_ns = 1'000'000'000ULL;
    assert(spline.step(now_ns));
    yam::RetimedSplineCommandV2 retimed;
    retimed.sequence = 1;
    retimed.generated_monotonic_ns = now_ns;
    retimed.start_monotonic_ns = now_ns+20'000'000ULL;
    retimed.valid_until_monotonic_ns = now_ns+5'000'000'000ULL;
    retimed.num_spatial_controls = 8;
    for (auto& x : retimed.timing_controls) x = 1.0;
    for (std::size_t k = 4; k < 8; ++k) retimed.spatial_controls[k][0] = .001;
    assert(spline.submitCommand(retimed,now_ns,error));
    const auto before_spline = allocations.load(std::memory_order_relaxed);
    for (int tick = 0; tick < 300; ++tick) {
        now_ns += 4'000'000ULL;
        assert(spline.step(now_ns));
        while (spline.pollState(state)) {}
    }
    assert(allocations.load(std::memory_order_relaxed) == before_spline);
    assert(spline.state() == yam::ControllerState::kHolding);
    while (spline.pollState(state)) {}
    assert(state.applied_command_sequence == 1);
    assert(std::abs(state.command_position[0]-.001) < 1e-12);
    retimed.sequence = 2;
    retimed.generated_monotonic_ns = now_ns;
    retimed.start_monotonic_ns = now_ns+20'000'000ULL;
    retimed.valid_until_monotonic_ns = now_ns+5'000'000'000ULL;
    for (std::size_t k = 0; k < 4; ++k) retimed.spatial_controls[k][0] = .001;
    for (std::size_t k = 4; k < 8; ++k) retimed.spatial_controls[k][0] = .002;
    assert(spline.submitCommand(retimed,now_ns,error));
    const auto before_activation = allocations.load(std::memory_order_relaxed);
    for (int tick = 0; tick < 100; ++tick) {
        now_ns += 4'000'000ULL;
        assert(spline.step(now_ns));
        while (spline.pollState(state)) {}
    }
    assert(allocations.load(std::memory_order_relaxed) == before_activation);
    assert(spline.state() == yam::ControllerState::kTracking);
    retimed.sequence = 3;
    assert(!spline.submitCommand(retimed,now_ns,error));
    yam::CubicBSplineCommandV2 stop_command;
    stop_command.sequence = 3;
    stop_command.control_mode = yam::ControlMode::kStop;
    stop_command.speed_scale = 0.0;
    stop_command.generated_monotonic_ns = stop_command.start_monotonic_ns = now_ns;
    stop_command.valid_until_monotonic_ns = now_ns+5'000'000'000ULL;
    assert(spline.submitCommand(stop_command,now_ns,error));
    const auto before_stop = allocations.load(std::memory_order_relaxed);
    for (int tick = 0; tick < 200; ++tick) {
        now_ns += 4'000'000ULL;
        assert(spline.step(now_ns));
        while (spline.pollState(state)) {}
    }
    assert(allocations.load(std::memory_order_relaxed) == before_stop);
    assert(spline.state() == yam::ControllerState::kHolding);
    return 0;
}
