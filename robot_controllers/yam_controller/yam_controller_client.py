# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library client for the YAM controller Unix socket."""

from __future__ import annotations

import math
import select
import socket
import struct
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

MAGIC = 0x314D4159
ABI_VERSION = 2
DOF = 7
MAX_CONTROL_POINTS = 20
MAX_TRAJECTORY_SAMPLES = 81
COMMAND_MESSAGE = 1
STATE_MESSAGE = 2
SAMPLED_TRAJECTORY_MESSAGE = 3
FAULT_RESET_MESSAGE = 4
RETIMED_SPLINE_MESSAGE = 6  # Type 5 is reserved for Ada payload updates.
MAX_SPATIAL_CONTROLS = 70
TIMING_CONTROLS = 32

_HEADER = struct.Struct("<IIII")
_COMMAND = struct.Struct("<IIQQQQIIddd140d")
_SAMPLED_COMMAND = struct.Struct(
    f"<IIQQQQIIdd{MAX_TRAJECTORY_SAMPLES - 1}d"
    f"{3 * MAX_TRAJECTORY_SAMPLES * DOF}d"
)
_STATE = struct.Struct("<IIQQQQ42dIIIIQ")
_RETIMED_COMMAND = struct.Struct("<IIQQQQIIIIddd420d32d")

assert _HEADER.size == 16
assert _COMMAND.size == 1192
assert _SAMPLED_COMMAND.size == 14312
assert _STATE.size == 400
assert _RETIMED_COMMAND.size == 3696


class ControlMode(IntEnum):
    TRACK_CUBIC = 0
    FREEDRIVE = 1
    STOP = 2


@dataclass(frozen=True)
class JointState:
    sequence: int
    sample_monotonic_ns: int
    accepted_command_sequence: int
    applied_command_sequence: int
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    effort: tuple[float, ...]
    command_position: tuple[float, ...]
    command_velocity: tuple[float, ...]
    command_effort: tuple[float, ...]
    controller_state: int
    active_control_mode: int
    fault_code: int
    command_age_ns: int
    disable_unconfirmed_mask: int = 0


class YamControllerClient:
    def __init__(self, path: str = "/run/yam-controller/control.sock", timeout_s: float = 1.0):
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._socket.settimeout(timeout_s)
        self._socket.connect(path)

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> "YamControllerClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def send_fault_reset(self, *, sequence: int,
                         generated_monotonic_ns: int | None = None) -> None:
        """Explicit soft-stop reset; wait for matching applied sequence + Holding.

        Does not resume motion or reset hardware faults. Use the existing client:
        connecting another client disconnects the viewer from the daemon.
        """
        generated = time.monotonic_ns() if generated_monotonic_ns is None else generated_monotonic_ns
        payload = struct.pack("<QQ", sequence, generated)
        packet = _HEADER.pack(MAGIC, ABI_VERSION, FAULT_RESET_MESSAGE, len(payload)) + payload
        if self._socket.send(packet) != len(packet):
            raise RuntimeError("short controller reset send")

    def send_cubic_bspline(
        self,
        *,
        sequence: int,
        control_points: Sequence[Sequence[float]] = (),
        knot_dt_s: float = 0.0,
        speed_scale: float = 0.0,
        payload_mass_kg: float = 0.0,
        control_mode: int = ControlMode.TRACK_CUBIC,
        generated_monotonic_ns: int | None = None,
        start_monotonic_ns: int | None = None,
        valid_until_monotonic_ns: int | None = None,
    ) -> None:
        now = time.monotonic_ns()
        generated = now if generated_monotonic_ns is None else generated_monotonic_ns
        start = now + 20_000_000 if start_monotonic_ns is None else start_monotonic_ns
        if len(control_points) > MAX_CONTROL_POINTS:
            raise ValueError(f"at most {MAX_CONTROL_POINTS} control points are supported")
        if control_mode not in (
            ControlMode.TRACK_CUBIC,
            ControlMode.FREEDRIVE,
            ControlMode.STOP,
        ):
            raise ValueError(f"unknown control mode {control_mode}")
        if control_mode == ControlMode.TRACK_CUBIC:
            if (len(control_points) < 4 or not math.isfinite(knot_dt_s) or knot_dt_s <= 0.0
                    or not math.isfinite(speed_scale) or not 0.0 < speed_scale <= 1.0):
                raise ValueError("tracking requires at least 4 points and positive timing")
        elif len(control_points) or knot_dt_s != 0.0 or speed_scale != 0.0:
            raise ValueError("freedrive and stop require empty trajectory fields")
        duration_ns = (math.ceil((len(control_points) - 3) * knot_dt_s / speed_scale * 1e9)
                       if control_mode == ControlMode.TRACK_CUBIC else 0)
        valid_until = (start + duration_ns + 5_000_000_000
                       if valid_until_monotonic_ns is None else valid_until_monotonic_ns)
        if valid_until < start + duration_ns or valid_until <= start:
            raise ValueError("command validity must cover the entire scaled trajectory")
        flat: list[float] = []
        for point in control_points:
            if len(point) != DOF:
                raise ValueError("every control point must contain 7 joints including gripper")
            flat.extend(float(value) for value in point)
        if not all(math.isfinite(value) for value in flat):
            raise ValueError("control points must be finite")
        flat.extend([0.0] * (MAX_CONTROL_POINTS * DOF - len(flat)))
        payload = _COMMAND.pack(
            ABI_VERSION,
            DOF,
            sequence,
            generated,
            start,
            valid_until,
            len(control_points),
            control_mode,
            knot_dt_s,
            speed_scale,
            payload_mass_kg,
            *flat,
        )
        packet = _HEADER.pack(MAGIC, ABI_VERSION, COMMAND_MESSAGE, len(payload)) + payload
        if self._socket.send(packet) != len(packet):
            raise RuntimeError("short controller command send")

    def send_retimed_spline(
        self, *, sequence: int, spatial_controls: Sequence[Sequence[float]],
        timing_controls: Sequence[float], gripper_position: float,
        valid_until_monotonic_ns: int, speed_scale: float = 1.0,
        payload_mass_kg: float = 0.0, generated_monotonic_ns: int | None = None,
        start_monotonic_ns: int | None = None,
    ) -> None:
        """Execute complete cardinal cubic q(s) and clamped cubic x(s).

        Requires Holding; speed is constant until completion. The native driver
        derives duration and rejects expiry before the end of the scaled phase.
        """
        count = len(spatial_controls)
        if not 7 <= count <= MAX_SPATIAL_CONTROLS or len(timing_controls) != TIMING_CONTROLS:
            raise ValueError("retimed spline requires 7..70 spatial and 32 timing controls")
        flat = []
        for point in spatial_controls:
            if len(point) != 6:
                raise ValueError("spatial controls must contain the six arm joints")
            flat.extend(float(v) for v in point)
        timing = [float(x) for x in timing_controls]
        if not all(math.isfinite(v) for v in flat) or not all(math.isfinite(x) and x > 0 for x in timing):
            raise ValueError("spatial controls must be finite and timing controls positive")
        if (not math.isfinite(speed_scale) or not 0 < speed_scale <= 1 or
            not math.isfinite(payload_mass_kg) or not 0 <= payload_mass_kg <= 5 or
            not math.isfinite(gripper_position)):
            raise ValueError("invalid speed scale, payload, or gripper hold")
        now = time.monotonic_ns()
        generated = now if generated_monotonic_ns is None else generated_monotonic_ns
        start = now + 50_000_000 if start_monotonic_ns is None else start_monotonic_ns
        if valid_until_monotonic_ns <= start:
            raise ValueError("expiry must follow the spline start")
        flat.extend([0.0] * (MAX_SPATIAL_CONTROLS * 6 - len(flat)))
        payload = _RETIMED_COMMAND.pack(
            ABI_VERSION, 6, sequence, generated, start, valid_until_monotonic_ns,
            1, count, TIMING_CONTROLS, 0, speed_scale, payload_mass_kg, gripper_position,
            *flat, *timing,
        )
        packet = _HEADER.pack(MAGIC, ABI_VERSION, RETIMED_SPLINE_MESSAGE, len(payload)) + payload
        if self._socket.send(packet) != len(packet):
            raise RuntimeError("short retimed spline send")

    def send_sampled_trajectory(
        self,
        *,
        sequence: int,
        position: Sequence[Sequence[float]],
        velocity: Sequence[Sequence[float]],
        acceleration: Sequence[Sequence[float]],
        segment_dt_s: Sequence[float],
        speed_scale: float = 1.0,
        payload_mass_kg: float = 0.0,
        generated_monotonic_ns: int | None = None,
        start_monotonic_ns: int | None = None,
        valid_until_monotonic_ns: int | None = None,
    ) -> None:
        """Send sampled q/qd/qdd states for native quintic reconstruction."""
        sample_count = len(position)
        if not 2 <= sample_count <= MAX_TRAJECTORY_SAMPLES:
            raise ValueError(
                f"sample count must be in [2, {MAX_TRAJECTORY_SAMPLES}]"
            )
        if len(velocity) != sample_count or len(acceleration) != sample_count:
            raise ValueError("position, velocity, and acceleration lengths must match")
        if len(segment_dt_s) != sample_count - 1:
            raise ValueError("segment_dt_s must contain one value between each sample")
        if not math.isfinite(speed_scale) or not 0.0 < speed_scale <= 1.0:
            raise ValueError("speed_scale must be in (0, 1]")
        if not math.isfinite(payload_mass_kg) or not 0.0 <= payload_mass_kg <= 5.0:
            raise ValueError("payload mass must be in [0, 5] kg")

        states: list[list[float]] = []
        for name, values in (
            ("position", position),
            ("velocity", velocity),
            ("acceleration", acceleration),
        ):
            converted: list[float] = []
            for sample in values:
                if len(sample) != DOF:
                    raise ValueError(f"every {name} sample must contain {DOF} joints")
                converted.extend(float(value) for value in sample)
            if not all(math.isfinite(value) for value in converted):
                raise ValueError(f"{name} samples must be finite")
            converted.extend(
                [0.0] * ((MAX_TRAJECTORY_SAMPLES - sample_count) * DOF)
            )
            states.append(converted)
        segment_dt = [float(value) for value in segment_dt_s]
        if not all(math.isfinite(value) and value > 0.0 for value in segment_dt):
            raise ValueError("segment_dt_s values must be finite and positive")
        duration_s = sum(segment_dt) / speed_scale
        segment_dt.extend(
            [0.0] * (MAX_TRAJECTORY_SAMPLES - 1 - len(segment_dt))
        )

        now = time.monotonic_ns()
        generated = now if generated_monotonic_ns is None else generated_monotonic_ns
        start = now + 50_000_000 if start_monotonic_ns is None else start_monotonic_ns
        valid_until = (
            start + math.ceil(duration_s * 1e9) + 5_000_000_000
            if valid_until_monotonic_ns is None
            else valid_until_monotonic_ns
        )
        if valid_until < start + math.ceil(duration_s * 1e9):
            raise ValueError("command validity must cover the entire scaled trajectory")
        payload = _SAMPLED_COMMAND.pack(
            ABI_VERSION,
            DOF,
            sequence,
            generated,
            start,
            valid_until,
            sample_count,
            ControlMode.TRACK_CUBIC,
            speed_scale,
            payload_mass_kg,
            *segment_dt,
            *states[0],
            *states[1],
            *states[2],
        )
        packet = (
            _HEADER.pack(
                MAGIC,
                ABI_VERSION,
                SAMPLED_TRAJECTORY_MESSAGE,
                len(payload),
            )
            + payload
        )
        if self._socket.send(packet) != len(packet):
            raise RuntimeError("short sampled trajectory send")

    def send_sampled_packet(self, packet: bytes) -> None:
        """Send a native-built sampled command on this client's existing socket."""
        if (len(packet) != _HEADER.size + _SAMPLED_COMMAND.size or
                _HEADER.unpack_from(packet) !=
                (MAGIC, ABI_VERSION, SAMPLED_TRAJECTORY_MESSAGE, _SAMPLED_COMMAND.size)):
            raise ValueError("invalid native sampled trajectory packet")
        if self._socket.send(packet) != len(packet):
            raise RuntimeError("short sampled trajectory send")

    def recv_state(self) -> JointState:
        packet = self._socket.recv(_HEADER.size + _STATE.size)
        if not packet:
            raise ConnectionError("controller closed the state connection")
        if len(packet) != _HEADER.size + _STATE.size:
            raise RuntimeError(f"unexpected state packet size {len(packet)}")
        magic, abi, message_type, payload_size = _HEADER.unpack_from(packet)
        if (magic, abi, message_type, payload_size) != (
            MAGIC,
            ABI_VERSION,
            STATE_MESSAGE,
            _STATE.size,
        ):
            raise RuntimeError("invalid state packet header")
        values = _STATE.unpack_from(packet, _HEADER.size)
        if values[0] != ABI_VERSION or values[1] != DOF:
            raise RuntimeError("state ABI or joint count mismatch")
        return JointState(
            sequence=values[2],
            sample_monotonic_ns=values[3],
            accepted_command_sequence=values[4],
            applied_command_sequence=values[5],
            position=tuple(values[6:13]),
            velocity=tuple(values[13:20]),
            effort=tuple(values[20:27]),
            command_position=tuple(values[27:34]),
            command_velocity=tuple(values[34:41]),
            command_effort=tuple(values[41:48]),
            controller_state=values[48],
            active_control_mode=values[49],
            fault_code=values[50],
            disable_unconfirmed_mask=values[51] & 0x7F,
            command_age_ns=values[52],
        )

    def recv_latest_state(self) -> JointState:
        """Read feedback, then drain queued packets before choosing a servo start."""
        latest = self.recv_state()
        for _ in range(255):
            if not select.select([self._socket], [], [], 0.0)[0]:
                break
            latest = self.recv_state()
        return latest
