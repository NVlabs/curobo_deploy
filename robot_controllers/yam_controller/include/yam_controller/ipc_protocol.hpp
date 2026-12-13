// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "yam_controller/types.hpp"

namespace yam::ipc {

inline constexpr std::uint32_t kMagic = 0x314d4159U;  // "YAM1" on little endian.

enum class MessageType : std::uint32_t {
    kCubicBSplineCommand = 1,
    kJointState = 2,
    kSampledTrajectoryCommand = 3,
    kFaultReset = 4,
    kRetimedSplineCommand = 6,  // Type 5 is reserved for Ada payload updates.
};

struct MessageHeader {
    std::uint32_t magic{kMagic};
    std::uint32_t abi_version{kAbiVersion};
    MessageType message_type{MessageType::kCubicBSplineCommand};
    std::uint32_t payload_size{0};
};

struct FaultResetPacketV2 {
    MessageHeader header{
        .magic = kMagic, .abi_version = kAbiVersion,
        .message_type = MessageType::kFaultReset, .payload_size = 16,
    };
    std::uint64_t sequence{0};
    std::uint64_t generated_monotonic_ns{0};
};
static_assert(sizeof(FaultResetPacketV2) == 32);

struct CommandPacketV2 {
    MessageHeader header{
        .magic = kMagic,
        .abi_version = kAbiVersion,
        .message_type = MessageType::kCubicBSplineCommand,
        .payload_size = sizeof(CubicBSplineCommandV2),
    };
    CubicBSplineCommandV2 payload{};
};

struct StatePacketV2 {
    MessageHeader header{
        .magic = kMagic,
        .abi_version = kAbiVersion,
        .message_type = MessageType::kJointState,
        .payload_size = sizeof(JointStateV2),
    };
    JointStateV2 payload{};
};

struct RetimedSplinePacketV2 {
    MessageHeader header{.magic = kMagic, .abi_version = kAbiVersion,
        .message_type = MessageType::kRetimedSplineCommand, .payload_size = sizeof(RetimedSplineCommandV2)};
    RetimedSplineCommandV2 payload{};
};
static_assert(sizeof(RetimedSplineCommandV2) == 3696);
static_assert(sizeof(RetimedSplinePacketV2) == 3712);
static_assert(offsetof(RetimedSplineCommandV2, spatial_controls) == 80);
static_assert(std::is_trivially_copyable_v<RetimedSplinePacketV2>);

struct SampledTrajectoryPacketV2 {
    MessageHeader header{
        .magic = kMagic,
        .abi_version = kAbiVersion,
        .message_type = MessageType::kSampledTrajectoryCommand,
        .payload_size = sizeof(SampledTrajectoryCommandV2),
    };
    SampledTrajectoryCommandV2 payload{};
};

inline bool valid(const CommandPacketV2& packet) noexcept {
    return packet.header.magic == kMagic && packet.header.abi_version == kAbiVersion &&
        packet.header.message_type == MessageType::kCubicBSplineCommand &&
        packet.header.payload_size == sizeof(CubicBSplineCommandV2);
}

inline bool valid(const SampledTrajectoryPacketV2& packet) noexcept {
    return packet.header.magic == kMagic && packet.header.abi_version == kAbiVersion &&
        packet.header.message_type == MessageType::kSampledTrajectoryCommand &&
        packet.header.payload_size == sizeof(SampledTrajectoryCommandV2);
}

static_assert(std::is_standard_layout_v<MessageHeader>);
static_assert(std::is_trivially_copyable_v<CommandPacketV2>);
static_assert(std::is_trivially_copyable_v<StatePacketV2>);
static_assert(std::is_trivially_copyable_v<SampledTrajectoryPacketV2>);
static_assert(sizeof(MessageHeader) == 16);
static_assert(sizeof(CubicBSplineCommandV2) == 1192);
static_assert(sizeof(SampledTrajectoryCommandV2) == 14312);
static_assert(sizeof(JointStateV2) == 400);
static_assert(sizeof(CommandPacketV2) == 1208);
static_assert(sizeof(SampledTrajectoryPacketV2) == 14328);
static_assert(sizeof(StatePacketV2) == 416);
static_assert(alignof(CubicBSplineCommandV2) == 8);
static_assert(offsetof(CubicBSplineCommandV2, sequence) == 8);
static_assert(offsetof(CubicBSplineCommandV2, num_control_points) == 40);
static_assert(offsetof(CubicBSplineCommandV2, knot_dt_s) == 48);
static_assert(offsetof(CubicBSplineCommandV2, control_points) == 72);
static_assert(offsetof(SampledTrajectoryCommandV2, sequence) == 8);
static_assert(offsetof(SampledTrajectoryCommandV2, num_samples) == 40);
static_assert(offsetof(SampledTrajectoryCommandV2, speed_scale) == 48);
static_assert(offsetof(SampledTrajectoryCommandV2, segment_dt_s) == 64);
static_assert(offsetof(SampledTrajectoryCommandV2, position) == 704);
static_assert(offsetof(SampledTrajectoryCommandV2, velocity) == 5240);
static_assert(offsetof(SampledTrajectoryCommandV2, acceleration) == 9776);
static_assert(offsetof(JointStateV2, sequence) == 8);
static_assert(offsetof(JointStateV2, position) == 40);
static_assert(offsetof(JointStateV2, command_position) == 208);
static_assert(offsetof(JointStateV2, command_effort) == 320);
static_assert(offsetof(JointStateV2, controller_state) == 376);
static_assert(offsetof(JointStateV2, command_age_ns) == 392);

}  // namespace yam::ipc
