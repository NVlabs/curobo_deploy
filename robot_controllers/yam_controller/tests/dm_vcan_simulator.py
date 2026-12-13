#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small DM-motor simulator for the YAM SocketCAN integration test."""

from __future__ import annotations

import argparse
import signal
import socket
import struct

CAN_FRAME = struct.Struct("=IB3x8s")
CAN_FILTER = struct.Struct("=II")
MOTOR_ENABLE = b"\xff\xff\xff\xff\xff\xff\xff\xfc"
MOTOR_DISABLE = b"\xff\xff\xff\xff\xff\xff\xff\xfd"
MOTOR_CLEAR_ERROR = b"\xff\xff\xff\xff\xff\xff\xff\xfb"


def uint_to_float(value: int, minimum: float, maximum: float, bits: int) -> float:
    return value * (maximum - minimum) / ((1 << bits) - 1) + minimum


def float_to_uint(value: float, minimum: float, maximum: float, bits: int) -> int:
    value = min(max(value, minimum), maximum)
    return int((value - minimum) * ((1 << bits) - 1) / (maximum - minimum))


def constants(motor_id: int) -> tuple[float, float, float, float, float, float]:
    if motor_id <= 3:
        return -12.5, 12.5, -5.0, 5.0, -28.0, 28.0
    if motor_id <= 6:
        return -12.5, 12.5, -5.0, 5.0, -10.0, 10.0
    return -12.5, 12.5, -30.0, 30.0, -10.0, 10.0


def unpack_command(motor_id: int, data: bytes) -> tuple[float, float, float]:
    p_min, p_max, v_min, v_max, t_min, t_max = constants(motor_id)
    position_raw = (data[0] << 8) | data[1]
    velocity_raw = (data[2] << 4) | (data[3] >> 4)
    torque_raw = ((data[6] & 0x0F) << 8) | data[7]
    return (
        uint_to_float(position_raw, p_min, p_max, 16),
        uint_to_float(velocity_raw, v_min, v_max, 12),
        uint_to_float(torque_raw, t_min, t_max, 12),
    )


def pack_feedback(
    motor_id: int,
    position: float,
    velocity: float,
    torque: float,
    error: int,
) -> bytes:
    p_min, p_max, v_min, v_max, t_min, t_max = constants(motor_id)
    p = float_to_uint(position, p_min, p_max, 16)
    v = float_to_uint(velocity, v_min, v_max, 12)
    t = float_to_uint(torque, t_min, t_max, 12)
    status = ((error & 0x0F) << 4) | (motor_id & 0x0F)
    return bytes(
        [
            status,
            p >> 8,
            p & 0xFF,
            v >> 4,
            ((v & 0x0F) << 4) | (t >> 8),
            t & 0xFF,
            30,
            30,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="vcan0")
    parser.add_argument("--drop-motor", type=int, default=0)
    parser.add_argument("--fault-motor", type=int, default=0)
    parser.add_argument("--drop-control-motor", type=int, default=0)
    parser.add_argument("--drop-control-count", type=int, default=0)
    args = parser.parse_args()

    running = True

    def stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    filters = b"".join(CAN_FILTER.pack(motor_id, 0x7FF) for motor_id in range(1, 8))
    bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
    bus.settimeout(0.1)
    bus.bind((args.interface,))
    print("READY", flush=True)

    positions = [0.0] * 7
    positions[6] = -2.25  # -0.02 m in the controller's gripper coordinates.
    enabled = [False] * 7
    dropped_control_replies = [0] * 7
    while running:
        try:
            packet = bus.recv(CAN_FRAME.size)
        except TimeoutError:
            continue
        can_id, length, data = CAN_FRAME.unpack(packet)
        motor_id = can_id & 0x7FF
        if motor_id < 1 or motor_id > 7 or length != 8:
            continue
        index = motor_id - 1
        if data == MOTOR_ENABLE:
            enabled[index] = True
        elif data == MOTOR_DISABLE:
            enabled[index] = False
        elif data == MOTOR_CLEAR_ERROR:
            pass
        elif enabled[index]:
            position, velocity, _torque = unpack_command(motor_id, data)
            positions[index] = position
            if (
                motor_id == args.drop_control_motor
                and dropped_control_replies[index] < args.drop_control_count
            ):
                dropped_control_replies[index] += 1
                continue
        else:
            continue

        if motor_id == args.drop_motor:
            continue
        error = 2 if motor_id == args.fault_motor else (1 if enabled[index] else 0)
        feedback = pack_feedback(motor_id, positions[index], 0.0, 0.0, error)
        bus.send(CAN_FRAME.pack(motor_id + 16, 8, feedback))


if __name__ == "__main__":
    main()
