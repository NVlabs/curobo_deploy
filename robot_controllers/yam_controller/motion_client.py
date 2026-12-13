# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, non-realtime motion client for the separate YAM controller daemon."""

from __future__ import annotations

import math
import socket
import threading
import time
from collections import deque
from typing import Sequence

from .spline_commands import joint_target_points
from .yam_controller_client import ControlMode, JointState, YamControllerClient

JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
SOFT_MIN = (-3.23, -0.10, -0.10, -1.67, -1.67, -2.19, -0.0455)
SOFT_MAX = (3.23, 3.75, 3.23, 1.67, 1.67, 2.19, 0.008)
GRIPPER_OPEN_M = -0.045  # Full operating opening, 0.5 mm inside the soft limit.
GRIPPER_CLOSED_M = 0.0
GRIPPER_DURATION_S = 0.5  # Nominal; native retiming enforces the gripper limits.
STATE_NAMES = ("Starting", "Holding", "Tracking", "Freedrive", "Stopping",
               "Protective stop", "Fault")
MAX_STATE_AGE_NS = 250_000_000
MAX_ARM_STEP_RAD = 0.5
MAX_GRIPPER_STEP_M = SOFT_MAX[6] - SOFT_MIN[6]


class StateReceiver:
    """Drain feedback independently of rendering; never replay a queued command."""

    def __init__(self, client: YamControllerClient):
        self.client = client
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._state: JointState | None = None
        self._error: str | None = None
        self._history = deque(maxlen=2048)
        self._thread = threading.Thread(target=self._run, name="yam-feedback", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._done.is_set():
            try:
                state = self.client.recv_state()
            except socket.timeout:
                continue
            except (OSError, RuntimeError) as error:
                with self._lock:
                    self._error = f"Controller connection lost: {error}"
                return
            with self._lock:
                self._state = state
                self._history.append(state)

    def snapshot(self) -> tuple[JointState | None, str | None]:
        with self._lock:
            return self._state, self._error

    def nearest(self, sample_ns: int, max_skew_ns: int = 20_000_000) -> JointState | None:
        """Actual feedback nearest an image timestamp, without inventing interpolation."""
        with self._lock:
            if self._error or not self._history:
                return None
            state = min(self._history, key=lambda s: abs(s.sample_monotonic_ns - sample_ns))
            return state if abs(state.sample_monotonic_ns - sample_ns) <= max_skew_ns else None

    def close(self) -> None:
        self._done.set()
        self._thread.join(timeout=0.5)  # Client uses a 0.1 s receive timeout.


def fresh_state(state: JointState | None, now_ns: int) -> JointState:
    if state is None:
        raise ValueError("Waiting for controller feedback")
    if not 0 <= now_ns - state.sample_monotonic_ns <= MAX_STATE_AGE_NS:
        raise ValueError("Stale controller feedback; motion blocked")
    if state.fault_code or state.controller_state not in (1, 2, 3, 4):
        raise ValueError(f"Controller not ready: state={state.controller_state}, fault={state.fault_code}")
    if not all(math.isfinite(q) for q in (*state.position, *state.command_position)):
        raise ValueError("Non-finite controller feedback")
    return state


class MotionClient:
    """Explicit bounded cubic targets and preplanned sampled trajectories.

    The UI is single-threaded. Only its receiver runs in the background. Pending
    commands block further targets until applied; then a new target may preempt.
    A missing acknowledgement is not a successful move and is never retried.
    """

    def __init__(self, client: YamControllerClient, *, enabled: bool = False,
                 payload_mass_kg: float = 0.0):
        if not math.isfinite(payload_mass_kg) or not 0 <= payload_mass_kg <= 5.0:
            raise ValueError("Payload mass must be in [0, 5] kg")
        self.client = client
        self.enabled = enabled
        self.payload_mass_kg = payload_mass_kg
        self.sequence = 0
        self.pending: int | None = None
        self.reset_pending = False
        self.sent_ns = 0
        self.deadline_ns = 0
        self.blocked: str | None = None
        self.status = "Ready; slider edits only preview" if enabled else "Read-only; use --enable-motion to send"

    def update(self, state: JointState | None, now_ns: int) -> None:
        if self.reset_pending:
            if (state is not None and 0 <= now_ns - state.sample_monotonic_ns <= MAX_STATE_AGE_NS
                    and state.applied_command_sequence == self.pending
                    and state.controller_state == 1 and state.fault_code == 0):
                self.reset_pending = False
                self.pending = None
                self.blocked = None
                self.status = "Protective stop reset; holding current pose. No motion resumed."
            elif now_ns - self.sent_ns > 1_000_000_000:
                self.reset_pending = False
                self.pending = None
                self.blocked = "Reset not applied; stop must be settled with healthy feedback. Inspect daemon."
            return
        if self.pending is None or state is None or self.blocked:
            return
        if state.fault_code or state.controller_state in (5, 6):
            self.blocked = f"Controller stopped: fault={state.fault_code}; inspect daemon"
        elif state.applied_command_sequence == self.pending and state.controller_state == 1:
            self.status = f"Command {self.pending} completed; holding (not a measured-target guarantee)"
            self.pending = None
        elif now_ns - self.sent_ns > 1_000_000_000 and state.accepted_command_sequence < self.pending:
            self.blocked = "Command not acknowledged; inspect daemon log and restart viewer; no retry sent"
        elif now_ns > self.deadline_ns:
            self.blocked = "Command completion unconfirmed; inspect daemon and restart viewer"
        elif state.applied_command_sequence == self.pending:
            self.status = f"Executing {self.pending}; retargeting available"
        elif state.accepted_command_sequence == self.pending:
            self.status = f"Accepted {self.pending}; waiting for application"

    def _next_sequence(self, state: JointState, now_ns: int) -> int:
        self.sequence = max(self.sequence, state.accepted_command_sequence,
                            state.applied_command_sequence, now_ns) + 1
        return self.sequence

    def reset_fault(self, state: JointState | None, now_ns: int | None = None) -> int:
        """Operator-only recovery, with no automatic command replay."""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if not self.enabled:
            raise ValueError("Read-only; reset requires motion enabled")
        if self.reset_pending:
            raise ValueError("Wait for the reset acknowledgement")
        if state is None or not 0 <= now_ns - state.sample_monotonic_ns <= MAX_STATE_AGE_NS:
            raise ValueError("Reset requires fresh controller feedback")
        if state.controller_state != 5 or not state.fault_code:
            raise ValueError("Reset requires a protective stop; hard faults require restart")
        sequence = self._next_sequence(state, now_ns)
        self.client.send_fault_reset(sequence=sequence, generated_monotonic_ns=now_ns)
        self.pending = sequence
        self.sent_ns = now_ns
        self.reset_pending = True
        self.status = "Reset requested; waiting for Holding acknowledgement"
        return sequence

    def _check(self, state: JointState | None, now_ns: int, *, stop: bool = False) -> JointState:
        if not self.enabled:
            raise ValueError("Read-only; restart with --enable-motion")
        if self.reset_pending:
            raise ValueError("Wait for the reset acknowledgement")
        if self.blocked and not stop:
            raise ValueError(self.blocked)
        state = fresh_state(state, now_ns)
        self.update(state, now_ns)
        if not stop:
            if self.blocked:
                raise ValueError(self.blocked)
            if state.controller_state not in (1, 2):
                raise ValueError("Joint targets require Holding or Tracking")
            if (state.accepted_command_sequence != state.applied_command_sequence
                    or (self.pending is not None and state.applied_command_sequence != self.pending)):
                raise ValueError("Wait for the previous command to be applied before retargeting")
        return state

    def send_target(self, state: JointState | None, target: Sequence[float],
                    speed_scale: float, now_ns: int | None = None, *,
                    duration_s: float = 1.0) -> int:
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        state = self._check(state, now_ns)
        if not math.isfinite(speed_scale) or not 0.1 <= speed_scale <= 1.0:
            raise ValueError("Speed scale must be in [0.1, 1.0]")
        if not math.isfinite(duration_s) or not 0.25 <= duration_s <= 10.0:
            raise ValueError("Nominal move duration must be in [0.25, 10] seconds")
        if len(target) != 7:
            raise ValueError("Target must contain six arm joints and the gripper")
        target = tuple(float(q) for q in target)
        start = state.command_position  # Preserve outgoing reference, not tracking lag.
        for joint, (q, q0, lower, upper) in enumerate(zip(target, start, SOFT_MIN, SOFT_MAX)):
            if not math.isfinite(q) or not lower <= q <= upper:
                raise ValueError(f"J{joint} target outside soft limits [{lower}, {upper}]")
            limit = MAX_ARM_STEP_RAD if joint < 6 else MAX_GRIPPER_STEP_M
            if abs(q - q0) > limit + 1e-12:
                raise ValueError(f"J{joint} move exceeds {limit:g} {'rad' if joint < 6 else 'm'}; use smaller steps")
        sequence = self._next_sequence(state, now_ns)
        scaled_duration_s = duration_s / speed_scale
        self.client.send_cubic_bspline(
            sequence=sequence,
            control_points=joint_target_points(start, target),
            knot_dt_s=duration_s / 4.0, speed_scale=speed_scale,
            payload_mass_kg=self.payload_mass_kg,
            generated_monotonic_ns=now_ns, start_monotonic_ns=now_ns + 50_000_000,
            valid_until_monotonic_ns=now_ns + int((scaled_duration_s + 5.0) * 1e9),
        )
        self._sent(sequence, now_ns, scaled_duration_s + 5.0)
        return sequence

    def send_sampled_trajectory(
        self,
        state: JointState | None,
        position: Sequence[Sequence[float]],
        velocity: Sequence[Sequence[float]],
        acceleration: Sequence[Sequence[float]],
        segment_dt_s: Sequence[float],
        speed_scale: float,
        now_ns: int | None = None,
    ) -> int:
        """Send a preplanned path only from a fresh holding reference."""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        state = self._check(state, now_ns)
        if state.controller_state != 1:
            raise ValueError("Planned trajectories require the controller to be Holding")
        if not math.isfinite(speed_scale) or not 0.1 <= speed_scale <= 1.0:
            raise ValueError("Speed scale must be in [0.1, 1.0]")
        if len(position) < 2 or len(velocity) != len(position) or len(acceleration) != len(position):
            raise ValueError("Planned q/qd/qdd samples must have matching lengths >= 2")
        if len(segment_dt_s) != len(position) - 1:
            raise ValueError("Planned segment timing does not match the samples")
        start = tuple(float(value) for value in position[0])
        if len(start) != 7:
            raise ValueError("Planned samples must contain seven joints")
        for joint, (planned, reference) in enumerate(zip(start, state.command_position)):
            tolerance = 0.003 if joint == 6 else 0.03
            if abs(planned - reference) > tolerance:
                raise ValueError(
                    f"Plan start is stale at J{joint}: error {planned - reference:+.4f}"
                )
        duration_s = sum(float(value) for value in segment_dt_s) / speed_scale
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("Planned duration must be finite and positive")
        sequence = self._next_sequence(state, now_ns)
        self.client.send_sampled_trajectory(
            sequence=sequence,
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            segment_dt_s=segment_dt_s,
            speed_scale=speed_scale,
            payload_mass_kg=self.payload_mass_kg,
            generated_monotonic_ns=now_ns,
            start_monotonic_ns=now_ns + 50_000_000,
            valid_until_monotonic_ns=now_ns + int((duration_s + 5.1) * 1e9),
        )
        self._sent(sequence, now_ns, duration_s + 5.1)
        return sequence

    def send_retimed_spline(self, state, spatial_controls, timing_controls, speed_scale,
                            duration_s, now_ns=None):
        """Send an admitted spline once from acknowledged Holding."""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        state = self._check(state, now_ns)
        if state.controller_state != 1 or self.pending is not None:
            raise ValueError("Retimed phases require acknowledged Holding")
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("Retimed duration must be finite and nonnegative")
        sequence = self._next_sequence(state, now_ns)
        self.client.send_retimed_spline(
            sequence=sequence, spatial_controls=spatial_controls, timing_controls=timing_controls,
            gripper_position=state.command_position[6], speed_scale=speed_scale,
            payload_mass_kg=self.payload_mass_kg, generated_monotonic_ns=now_ns,
            start_monotonic_ns=now_ns+50_000_000,
            valid_until_monotonic_ns=now_ns+int((duration_s+5.1)*1e9),
        )
        self._sent(sequence, now_ns, duration_s+5.1)
        return sequence

    def stop(self, state: JointState | None, now_ns: int | None = None) -> int:
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        state = self._check(state, now_ns, stop=True)
        sequence = self._next_sequence(state, now_ns)
        self.client.send_cubic_bspline(
            sequence=sequence, control_mode=ControlMode.STOP,
            payload_mass_kg=self.payload_mass_kg,
            generated_monotonic_ns=now_ns, start_monotonic_ns=now_ns + 50_000_000,
            valid_until_monotonic_ns=now_ns + 5_000_000_000,
        )
        self.blocked = None
        self._sent(sequence, now_ns, 5.0)
        return sequence

    def _sent(self, sequence: int, now_ns: int, duration_s: float) -> None:
        self.pending = sequence
        self.sent_ns = now_ns
        self.deadline_ns = now_ns + int(duration_s * 1e9)
        self.status = f"Sent {sequence}; waiting for controller acknowledgement"
