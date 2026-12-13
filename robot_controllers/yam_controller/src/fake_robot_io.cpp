// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "yam_controller/robot_io.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace yam {
namespace {

class FakeRobotIo final : public RobotIo {
public:
    explicit FakeRobotIo(double control_period_s) : control_period_s_(control_period_s) {}

    bool arm(
        const ArmRequest&,
        JointSample& initial_sample,
        std::string&) override {
        armed_ = true;
        initial_sample = state_;
        return true;
    }

    void disarm() noexcept override { armed_ = false; }

    bool read(JointSample& sample) noexcept override {
        sample = state_;
        return true;
    }

    bool write(const JointCommand& command, std::uint64_t deadline_ns) noexcept override {
        if (!armed_) {
            return false;
        }
        state_.monotonic_ns = deadline_ns;
        for (std::size_t joint = 0; joint < kDof; ++joint) {
            const double error = command.position[joint] - state_.position[joint];
            const double acceleration = std::clamp(
                20.0 * error - 4.0 * state_.velocity[joint], -5.0, 5.0);
            state_.velocity[joint] += acceleration * control_period_s_;
            state_.position[joint] += state_.velocity[joint] * control_period_s_;
            state_.effort[joint] =
                command.kp[joint] * error - command.kd[joint] * state_.velocity[joint] +
                command.feedforward[joint];
        }
        return true;
    }

    [[nodiscard]] bool armed() const noexcept override { return armed_; }
    [[nodiscard]] RobotIoFault fault() const noexcept override {
        return RobotIoFault::kNone;
    }

private:
    double control_period_s_{0.004};
    bool armed_{false};
    JointSample state_{};
};

}  // namespace

std::unique_ptr<RobotIo> makeFakeRobotIo(double control_period_s) {
    return std::make_unique<FakeRobotIo>(control_period_s);
}

}  // namespace yam
