# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Main-process adapter for the separate native YAM controller daemon."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .motion_client import MotionClient
from .yam_controller_client import (
    ControlMode,
    JointState,
    YamControllerClient,
)


@dataclass(frozen=True)
class RobotState:
    """Controller feedback in application-facing joint order.

    Arm position and velocity are radians and radians/second. The final
    gripper element is meters and meters/second. Effort is raw motor telemetry,
    not a joint-torque measurement.
    """

    q: tuple[float, ...]
    qd: tuple[float, ...]
    qdd: tuple[float, ...]
    effort: tuple[float, ...]
    timestamp_ns: int


class YamControllerProcessClient:
    """One-command/one-state client for the native controller process.

    This adapter intentionally exposes trajectories, freedrive, and stop. It
    does not emulate the old per-cycle joint command API.
    """

    def __init__(
        self,
        socket_path: str | Path = "/run/yam-controller/control.sock",
        timeout_s: float = 1.0,
    ) -> None:
        self._client = YamControllerClient(str(socket_path), timeout_s)
        self._last_state = self._client.recv_state()
        self._sequence = self._last_state.accepted_command_sequence
        self._joint_targets = MotionClient(self._client, enabled=True)

    @property
    def num_joints(self) -> int:
        return 7

    @property
    def joint_names(self) -> list[str]:
        return [f"joint{index}" for index in range(1, 8)]

    @property
    def controller_state(self) -> JointState:
        return self._last_state

    def _next_sequence(self) -> int:
        self._sequence = max(
            self._sequence, self._last_state.accepted_command_sequence
        )
        self._sequence += 1
        return self._sequence

    def send_cubic_bspline(
        self,
        control_points: Sequence[Sequence[float]],
        *,
        knot_dt_s: float,
        speed_scale: float = 1.0,
        payload_mass_kg: float = 0.0,
        start_delay_s: float = 0.020,
        valid_for_s: float = 5.0,
    ) -> int:
        now = time.monotonic_ns()
        sequence = self._next_sequence()
        self._client.send_cubic_bspline(
            sequence=sequence,
            control_points=control_points,
            knot_dt_s=knot_dt_s,
            speed_scale=speed_scale,
            payload_mass_kg=payload_mass_kg,
            generated_monotonic_ns=now,
            start_monotonic_ns=now + int(start_delay_s * 1e9),
            valid_until_monotonic_ns=now + int(valid_for_s * 1e9),
        )
        return sequence

    def send_joint_target(
        self, target_position: Sequence[float], *, duration_s: float = 1.0,
        speed_scale: float = 1.0, payload_mass_kg: float = 0.0,
    ) -> int:
        """Send a smooth local-servo move from the latest commanded state.

        Six arm targets preserve the gripper command; seven also specify the
        gripper. Limits are 0.5 rad per arm joint and 0.04 m for the gripper.
        ``duration_s / speed_scale`` is nominal; the daemon can slow an unsafe
        reference or reject it. Retargeting is allowed after the previous
        command is applied, without waiting for it to finish. No moves queue.
        """
        if not math.isfinite(payload_mass_kg) or not 0 <= payload_mass_kg <= 5:
            raise ValueError("Payload mass must be in [0, 5] kg")
        if len(target_position) not in (6, 7):
            raise ValueError("Expected six arm joints or seven joints including the gripper")
        self._last_state = self._client.recv_latest_state()
        target = list(target_position)
        if len(target) == 6:
            target.append(self._last_state.command_position[6])
        self._joint_targets.payload_mass_kg = payload_mass_kg
        sequence = self._joint_targets.send_target(
            self._last_state, target, speed_scale, duration_s=duration_s,
        )
        self._sequence = sequence
        return sequence

    def send_sampled_trajectory(
        self,
        position: Sequence[Sequence[float]],
        velocity: Sequence[Sequence[float]],
        acceleration: Sequence[Sequence[float]],
        segment_dt_s: Sequence[float],
        *,
        speed_scale: float = 1.0,
        payload_mass_kg: float = 0.0,
    ) -> int:
        """Send one collision-planned q/qd/qdd trajectory from Holding."""
        self._last_state = self._client.recv_latest_state()
        self._joint_targets.payload_mass_kg = payload_mass_kg
        sequence = self._joint_targets.send_sampled_trajectory(
            self._last_state,
            position,
            velocity,
            acceleration,
            segment_dt_s,
            speed_scale,
        )
        self._sequence = sequence
        return sequence

    def set_freedrive(
        self,
        *,
        payload_mass_kg: float = 0.0,
        valid_for_s: float = 1.0,
    ) -> int:
        return self._send_mode(
            ControlMode.FREEDRIVE, payload_mass_kg, valid_for_s
        )

    def stop(
        self,
        *,
        payload_mass_kg: float = 0.0,
        valid_for_s: float = 1.0,
    ) -> int:
        return self._send_mode(ControlMode.STOP, payload_mass_kg, valid_for_s)

    def _send_mode(
        self,
        mode: ControlMode,
        payload_mass_kg: float,
        valid_for_s: float,
    ) -> int:
        now = time.monotonic_ns()
        sequence = self._next_sequence()
        self._client.send_cubic_bspline(
            sequence=sequence,
            payload_mass_kg=payload_mass_kg,
            control_mode=mode,
            generated_monotonic_ns=now,
            start_monotonic_ns=now + 20_000_000,
            valid_until_monotonic_ns=now + int(valid_for_s * 1e9),
        )
        return sequence

    def read_controller_state(self) -> JointState:
        self._last_state = self._client.recv_state()
        return self._last_state

    def read_state(self) -> RobotState:
        state = self.read_controller_state()
        return RobotState(
            q=state.position,
            qd=state.velocity,
            qdd=(0.0,) * 7,
            effort=state.effort,
            timestamp_ns=state.sample_monotonic_ns,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "YamControllerProcessClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
