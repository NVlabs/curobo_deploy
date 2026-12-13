// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace yam::dm {

struct MotorConstants {
    double position_min{-12.5};
    double position_max{12.5};
    double velocity_min{-30.0};
    double velocity_max{30.0};
    double torque_min{-10.0};
    double torque_max{10.0};
    double kp_min{0.0};
    double kp_max{500.0};
    double kd_min{0.0};
    double kd_max{5.0};
};

inline constexpr MotorConstants kDm4340{
    .position_min = -12.5,
    .position_max = 12.5,
    .velocity_min = -10.0,
    .velocity_max = 10.0,
    .torque_min = -28.0,
    .torque_max = 28.0,
};

inline constexpr MotorConstants kDm4310{};

// The arm firmware is commissioned with VMAX=5 so its 12-bit velocity field
// must be encoded and decoded over the same range. Keep the factory constants
// above for recovery and for the gripper, whose VMAX remains unchanged.
inline constexpr MotorConstants kDm4340Vmax5{
    .position_min = -12.5,
    .position_max = 12.5,
    .velocity_min = -5.0,
    .velocity_max = 5.0,
    .torque_min = -28.0,
    .torque_max = 28.0,
};

inline constexpr MotorConstants kDm4310Vmax5{
    .velocity_min = -5.0,
    .velocity_max = 5.0,
};

inline std::uint32_t floatToUint(double value, double minimum, double maximum, int bits) {
    const double clamped = std::clamp(value, minimum, maximum);
    const double levels = static_cast<double>((std::uint32_t{1} << bits) - 1U);
    return static_cast<std::uint32_t>((clamped - minimum) * levels / (maximum - minimum));
}

inline double uintToFloat(std::uint32_t value, double minimum, double maximum, int bits) {
    const double levels = static_cast<double>((std::uint32_t{1} << bits) - 1U);
    return static_cast<double>(value) * (maximum - minimum) / levels + minimum;
}

inline std::array<std::uint8_t, 8> packMit(
    double position,
    double velocity,
    double kp,
    double kd,
    double torque,
    const MotorConstants& constants) {
    const std::uint32_t p = floatToUint(
        position, constants.position_min, constants.position_max, 16);
    const std::uint32_t v = floatToUint(
        velocity, constants.velocity_min, constants.velocity_max, 12);
    const std::uint32_t k = floatToUint(kp, constants.kp_min, constants.kp_max, 12);
    const std::uint32_t d = floatToUint(kd, constants.kd_min, constants.kd_max, 12);
    const std::uint32_t t = floatToUint(
        torque, constants.torque_min, constants.torque_max, 12);

    return {
        static_cast<std::uint8_t>(p >> 8U),
        static_cast<std::uint8_t>(p & 0xFFU),
        static_cast<std::uint8_t>(v >> 4U),
        static_cast<std::uint8_t>(((v & 0xFU) << 4U) | (k >> 8U)),
        static_cast<std::uint8_t>(k & 0xFFU),
        static_cast<std::uint8_t>(d >> 4U),
        static_cast<std::uint8_t>(((d & 0xFU) << 4U) | (t >> 8U)),
        static_cast<std::uint8_t>(t & 0xFFU),
    };
}

struct Feedback {
    std::uint8_t error{0};
    double position{0.0};
    double velocity{0.0};
    double torque{0.0};
    std::uint8_t mos_temperature{0};
    std::uint8_t rotor_temperature{0};
};

struct MitCommand {
    double position, velocity, kp, kd, torque;
};

inline MitCommand unpackMit(
    const std::array<std::uint8_t, 8>& data,
    const MotorConstants& constants) noexcept {
    return {
        uintToFloat((std::uint32_t{data[0]} << 8U) | data[1],
                    constants.position_min, constants.position_max, 16),
        uintToFloat((std::uint32_t{data[2]} << 4U) | (data[3] >> 4U),
                    constants.velocity_min, constants.velocity_max, 12),
        uintToFloat((std::uint32_t{data[3] & 15U} << 8U) | data[4],
                    constants.kp_min, constants.kp_max, 12),
        uintToFloat((std::uint32_t{data[5]} << 4U) | (data[6] >> 4U),
                    constants.kd_min, constants.kd_max, 12),
        uintToFloat((std::uint32_t{data[6] & 15U} << 8U) | data[7],
                    constants.torque_min, constants.torque_max, 12),
    };
}

inline Feedback unpackFeedback(
    const std::array<std::uint8_t, 8>& data,
    const MotorConstants& constants) {
    const std::uint32_t p = (static_cast<std::uint32_t>(data[1]) << 8U) | data[2];
    const std::uint32_t v =
        (static_cast<std::uint32_t>(data[3]) << 4U) | (data[4] >> 4U);
    const std::uint32_t t =
        (static_cast<std::uint32_t>(data[4] & 0xFU) << 8U) | data[5];
    return Feedback{
        .error = static_cast<std::uint8_t>(data[0] >> 4U),
        .position = uintToFloat(p, constants.position_min, constants.position_max, 16),
        .velocity = uintToFloat(v, constants.velocity_min, constants.velocity_max, 12),
        .torque = uintToFloat(t, constants.torque_min, constants.torque_max, 12),
        .mos_temperature = data[6],
        .rotor_temperature = data[7],
    };
}

inline constexpr std::array<std::uint8_t, 8> kMotorEnable{
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC};
inline constexpr std::array<std::uint8_t, 8> kMotorClearError{
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFB};
inline constexpr std::array<std::uint8_t, 8> kMotorDisable{
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFD};

// Observed on DM4340 firmware 51 immediately after enable. The vendor Python
// driver clears this state and retries enable; keep that recovery bounded here.
inline constexpr std::uint8_t kStartupNeedsClear = 0x2;

}  // namespace yam::dm
