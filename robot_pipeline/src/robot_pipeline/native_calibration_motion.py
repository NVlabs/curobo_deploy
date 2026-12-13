# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint previews and explicit execution through the packaged native controller."""

import json

import numpy as np

from .native_calibration import stationary_status
from .planning import PlanningRuntime, prepare_controller_phase


class CalibrationMotion:
    def __init__(self, session, *, runtime=None, phase_factory=None):
        self.session, self.client = session, session.client
        self.runtime = runtime
        self.phase_factory = phase_factory
        self.plan = self.phase = self.reference = self.measured = self.target = None
        self.speed = None
        self.sequence = 0
        self.executing = False

    def invalidate(self):
        self.plan = self.phase = self.reference = self.measured = self.target = None
        self.speed = None

    def matches(self, target, speed):
        return (
            self.plan is not None
            and float(speed) == self.speed
            and np.array_equal(np.asarray(target, dtype=np.float32), self.target)
        )

    def poll(self):
        status = self.client.status()
        if self.executing and not status.pending:
            feedback = status.feedback
            if (
                status.error
                or feedback is None
                or feedback.fault
                or feedback.state != 1
                or feedback.applied != self.sequence
            ):
                raise ValueError(
                    status.error or "Motion completion is unconfirmed; use Stop / Hold"
                )
            self.executing = False
        return status

    def preview(self, target, speed):
        if self.executing:
            raise ValueError("Wait for the current motion to finish")
        self.invalidate()
        target = np.asarray(target, dtype=np.float32)
        if (
            target.shape != (6,)
            or not np.isfinite(target).all()
            or not np.isfinite(speed)
            or not 0.1 <= speed <= 1
        ):
            raise ValueError("Expected six finite joint targets and speed in [0.1,1]")
        stationary_status(self.client)
        if self.runtime is None:
            obstacles = json.loads(
                (self.session.root / "runtime/share/static_obstacles.json").read_text()
            )
            from .transforms import camera_static_obstacles
            obstacles = camera_static_obstacles(obstacles, self.session.manifest["cameras"])
            if obstacles["frame"] != "robot_base":
                raise ValueError(
                    "Calibration obstacles must use robot-base coordinates"
                )
            cuboids = [
                tuple(box["center"] + box["dimensions"]) for box in obstacles["cuboids"]
            ]
            if not cuboids:
                raise ValueError("The static collision scene is missing")
            self.runtime = PlanningRuntime(
                self.session.bundle / self.session.manifest["assets"]["motion"],
                static_cuboids=tuple(cuboids),
            )
        before = stationary_status(self.client).feedback
        reference = np.asarray(before.command_position, dtype=np.float32)
        goal = np.append(target, reference[6]).astype(np.float32)
        self.runtime.set_execution_speed_scale(float(speed))
        self.runtime.set_current_joint_position(reference)
        plan = self.runtime.plan_configuration(goal)
        if not plan.success:
            raise ValueError("No collision-free joint path; adjust the target")
        phases = self.runtime.download_phases(plan)
        if len(phases) != 1:
            raise ValueError("Expected one joint configuration phase")
        after = stationary_status(self.client).feedback
        if not np.allclose(
            after.command_position, reference, atol=2e-6, rtol=0
        ) or np.any(
            np.abs(np.asarray(after.position) - before.position)
            > np.array([0.03] * 6 + [0.003])
        ):
            raise ValueError("Robot reference changed while planning; plan again")
        phase = prepare_controller_phase(
            phases[0], after.command_position, float(speed)
        )
        self.plan, self.phase = plan, phase
        self.target, self.speed = target.copy(), float(speed)
        self.reference, self.measured = (
            reference.copy(),
            np.asarray(after.position).copy(),
        )
        return plan

    def execute(self, target, speed):
        if self.executing or not self.matches(target, speed):
            raise ValueError("Preview the current target and speed before Execute")
        status = stationary_status(self.client)
        feedback = status.feedback
        if not np.allclose(
            feedback.command_position, self.reference, atol=2e-6, rtol=0
        ) or np.any(
            np.abs(np.asarray(feedback.position) - self.measured)
            > np.array([0.03] * 6 + [0.003])
        ):
            self.invalidate()
            raise ValueError("Robot moved since preview; plan again")
        phase = prepare_controller_phase(
            self.phase, feedback.command_position, float(speed)
        )
        factory = self.phase_factory
        if factory is None:
            from ._execution import RetimedMotionPhase

            factory = RetimedMotionPhase
        packet = factory()
        packet.spatial_controls = np.asarray(
            phase.retimed["spatial_controls"], dtype=np.float32
        ).tolist()
        packet.timing_controls = np.asarray(
            phase.retimed["timing_controls"], dtype=np.float32
        ).tolist()
        packet.duration = float(phase.retimed["duration"])
        packet.execution_speed_scale = float(speed)
        packet.payload_mass_kg = float(status.payload_mass_kg)
        # Invalidate even if send fails: uncertain delivery is never retried.
        self.executing = True
        try:
            self.sequence = self.client.send_phase(packet, float(speed))
        finally:
            self.invalidate()
        return self.sequence

    def stop(self):
        self.invalidate()
        self.sequence = self.client.stop()
        self.executing = True

    def close(self):
        if self.executing or self.client.status().pending:
            self.stop()
