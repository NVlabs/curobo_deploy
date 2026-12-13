# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin Python interface to the standalone native cuRobo planner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .paths import ROBOT_RUNTIME
from .runtime import CudaBufferView
from .transforms import validate_transform


def held_planning_position(state: Any, default: np.ndarray) -> np.ndarray:
    """Match the outgoing controller reference; measured tracking lag is not a spline start."""
    if state is None:
        return np.asarray(default, dtype=np.float32)
    measured = np.asarray(state.position)
    reference = np.asarray(state.command_position)
    velocity = np.asarray(state.velocity)
    # Callers require fresh feedback via the controller client. The driver's
    # Holding state is the phase boundary; do not impose viewer settling limits.
    if (state.controller_state != 1 or state.fault_code
            or not np.isfinite(velocity).all() or not np.isfinite(measured).all()
            or not np.isfinite(reference).all()):
        raise ValueError("Planning requires fault-free Holding feedback with finite joint state")
    return np.asarray(reference, dtype=np.float32)


@dataclass(frozen=True)
class PlannedMotion:
    """A collision-checked plan that remains GPU-resident until explicit send."""

    generation: int
    kind: str
    success: bool
    phase_count: int
    trajectory_dt: tuple[float, ...]
    elapsed_ms: float
    trajectory_positions: CudaBufferView
    trajectory_velocities: CudaBufferView
    trajectory_accelerations: CudaBufferView
    details: dict[str, Any]


@dataclass(frozen=True)
class TrajectoryPhase:
    """One phase downloaded for controller preflight and explicit execution."""

    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    segment_dt_s: np.ndarray
    retimed: dict[str, Any]


def validate_retimed_phase(phase: dict[str, Any], speed_scale: float,
                          gripper_position: float, held_position: Any = None) -> float:
    """Admit the optimized spline at its planned execution speed without IPC."""
    from ._controller_contract import validate_retimed_spline
    if not np.isclose(float(phase["execution_speed_scale"]), speed_scale, rtol=1e-6, atol=0):
        raise ValueError("Execution speed changed since time optimization; replan before execution")
    spatial = np.asarray(phase["spatial_controls"], dtype=np.float32)
    timing = np.asarray(phase["timing_controls"], dtype=np.float32)
    if held_position is None:
        held_position = np.append(spatial[0], gripper_position)
    return validate_retimed_spline(spatial, timing, speed_scale, gripper_position,
                                  np.asarray(held_position))


def grasp_phase_speed(speed_scale: float, phase_index: int, phase_count: int,
                      grasp_insertion_scale: float = .8) -> float:
    """Use the shared multiplier for insertion and lift in a three-phase grasp."""
    if not np.isfinite(grasp_insertion_scale) or not 0 < grasp_insertion_scale <= 1:
        raise ValueError("Grasp insertion speed scale must be in (0, 1]")
    return speed_scale * (grasp_insertion_scale if phase_count == 3 and phase_index in (1, 2) else 1.)


def validate_controller_phase(phase: TrajectoryPhase, speed_scale: float,
                              gripper_position: float | None) -> float:
    """Return native spline admission duration without sending commands."""
    grip = float(phase.positions[0, 6]) if gripper_position is None else gripper_position
    return validate_retimed_phase(phase.retimed, speed_scale, grip)


def validate_task_plan(downloaded: dict, speed_scale: float = .25,
                       grasp_insertion_scale: float = .8) -> None:
    """Preflight every executable spline before starting a task."""
    retimed = downloaded.get("retimed_phases")
    if not retimed or len(retimed) != len(downloaded["positions"]):
        raise ValueError("Task plan requires retimed controls for every phase")
    for index, phase in enumerate(retimed):
        speed = grasp_phase_speed(speed_scale, index, len(retimed), grasp_insertion_scale)
        try:
            validate_retimed_phase(phase, speed, float(downloaded["positions"][index, 0, 6]))
        except ValueError as error:
            raise ValueError(f"Phase {index + 1}: {error}") from error


def prepare_controller_phase(phase: TrajectoryPhase, reference: Any,
                             speed_scale: float) -> TrajectoryPhase:
    """Check the optimized arm spline against the controller's held reference."""
    validate_retimed_phase(phase.retimed, speed_scale, float(reference[6]), reference)
    return phase


class PlanningRuntime:
    """Own a fixed table scene and the native CUDA cuRobo motion planner."""

    def __init__(
        self,
        artifact_directory: str | Path = ROBOT_RUNTIME,
        *,
        table_width: float = 2.0,
        table_depth: float = 2.0,
        table_thickness: float = 0.05,
        table_top_z: float = 0.0,
        static_cuboids: tuple = (),
    ) -> None:
        try:
            from ._native_runtime import NativePlanningRuntime
        except ImportError as error:
            raise RuntimeError(
                "robot_pipeline native runtime is not installed; build the package first"
            ) from error
        artifact_path = Path(artifact_directory).expanduser().resolve()
        self._runtime = NativePlanningRuntime(
            str(artifact_path),
            float(table_width),
            float(table_depth),
            float(table_thickness),
            float(table_top_z),
            list(static_cuboids),
        )
        self.config = dict(self._runtime.config)
        self.default_joint_position = np.ascontiguousarray(
            self.config["default_joint_position"], dtype=np.float32
        )
        self.joint_count = int(self.config["joint_count"])
        self.trajectory_steps = int(self.config["trajectory_steps"])
        if self.default_joint_position.shape != (self.joint_count,):
            raise RuntimeError(
                "native planner returned an invalid default configuration"
            )
        self._owners: list[CudaBufferView] = []
        self._plan_owners: list[CudaBufferView] = []
        self.buffers = self._wrap_buffers(dict(self._runtime.cuda_buffers))

    @property
    def cuda_stream(self) -> int:
        return int(self._runtime.cuda_stream)

    def _wrap_buffers(
        self, descriptors: dict[str, Any], *, retain: bool = True
    ) -> dict[str, CudaBufferView]:
        wrapped: dict[str, CudaBufferView] = {}
        for name, descriptor in descriptors.items():
            value = CudaBufferView(dict(descriptor), self.cuda_stream, self._runtime)
            if retain:
                self._owners.append(value)
            wrapped[name] = value
        return wrapped

    def set_execution_speed_scale(self, scale: float, grasp_insertion_scale: float = .8) -> None:
        """Set planning speeds; insertion uses this multiplier of the arm speed."""
        self._runtime.set_execution_speed_scale(scale, grasp_insertion_scale)

    def set_current_joint_position(self, joints: Any) -> CudaBufferView:
        value = self._joint_array(joints, "current_joint_position")
        self._runtime.set_current_joint_position(value)
        return self.buffers["current_joint_position"]

    def plan_configuration(self, goal_joint_position: Any) -> PlannedMotion:
        goal = self._joint_array(goal_joint_position, "goal_joint_position")
        return self._plan(dict(self._runtime.plan_configuration(goal)))

    def plan_pose(self, robot_from_goal: Any) -> PlannedMotion:
        """Plan directly to the tool pose, without grasp approach or lift phases."""
        transform = validate_transform(robot_from_goal, "robot_from_goal")
        return self._plan(dict(self._runtime.plan_pose(transform)))

    def plan_grasp(
        self,
        robot_from_grasp: Any,
        *,
        approach_offset: float = -0.15,
        lift_offset: float = -0.15,
        double_pass_constrained_phases: bool = False,
    ) -> PlannedMotion:
        transform = validate_transform(robot_from_grasp, "robot_from_grasp")
        return self._plan(
            dict(
                self._runtime.plan_grasp(
                    transform,
                    float(approach_offset),
                    float(lift_offset),
                    bool(double_pass_constrained_phases),
                )
            )
        )

    def robot_from_tool(self) -> np.ndarray:
        return validate_transform(
            self._runtime.robot_from_tool(), "native robot_from_tool"
        )

    def preview_joint_position(self, plan: PlannedMotion, sample: int,
                               gripper_position: float) -> CudaBufferView:
        """One GPU preview state with the execution gripper hold; plan remains unchanged."""
        descriptor = self._runtime.preview_joint_position(
            plan.generation, sample, float(gripper_position)
        )
        return CudaBufferView(dict(descriptor), self.cuda_stream, self._runtime)

    def download_phases(self, plan: PlannedMotion) -> tuple[TrajectoryPhase, ...]:
        """Materialize a successful current plan for the CPU controller IPC."""
        if not plan.success:
            raise ValueError("failed plans cannot be sent")
        output = dict(self._runtime.download_plan(int(plan.generation)))
        if int(output["generation"]) != plan.generation:
            raise RuntimeError("native planner returned the wrong plan generation")
        positions = np.ascontiguousarray(output["positions"], dtype=np.float32)
        velocities = np.ascontiguousarray(output["velocities"], dtype=np.float32)
        accelerations = np.ascontiguousarray(
            output["accelerations"], dtype=np.float32
        )
        expected = (plan.phase_count, self.trajectory_steps, self.joint_count)
        if (
            positions.shape != expected
            or velocities.shape != expected
            or accelerations.shape != expected
        ):
            raise RuntimeError("native planner returned invalid trajectory shapes")
        if not all(
            np.isfinite(value).all()
            for value in (positions, velocities, accelerations)
        ):
            raise RuntimeError("native planner returned non-finite trajectory data")
        durations = tuple(float(value) for value in output["trajectory_dt"])
        if len(durations) != plan.phase_count or not all(
            np.isfinite(value) and value > 0.0 for value in durations
        ):
            raise RuntimeError("native planner returned invalid trajectory timing")
        retimed = output.get("retimed_phases")
        if not retimed or len(retimed) != plan.phase_count:
            raise RuntimeError("native planner returned no executable retimed controls")
        return tuple(
            TrajectoryPhase(
                positions=np.ascontiguousarray(positions[index]),
                velocities=np.ascontiguousarray(velocities[index]),
                accelerations=np.ascontiguousarray(accelerations[index]),
                segment_dt_s=np.full(
                    self.trajectory_steps - 1, durations[index], dtype=np.float64
                ),
                retimed=retimed[index],
            )
            for index in range(plan.phase_count)
        )

    def _plan(self, output: dict[str, Any]) -> PlannedMotion:
        buffers = self._wrap_buffers(dict(output.pop("buffers")), retain=False)
        phase_count = int(output["phase_count"])
        shape = (phase_count * self.trajectory_steps, self.joint_count)
        positions = buffers["trajectory_positions"].view(shape)
        velocities = buffers["trajectory_velocities"].view(shape)
        accelerations = buffers["trajectory_accelerations"].view(shape)
        self._plan_owners = list(buffers.values()) + [
            positions,
            velocities,
            accelerations,
        ]
        return PlannedMotion(
            generation=int(output["generation"]),
            kind=str(output["kind"]),
            success=bool(output["success"]),
            phase_count=phase_count,
            trajectory_dt=tuple(float(value) for value in output["trajectory_dt"]),
            elapsed_ms=float(output["elapsed_ms"]),
            trajectory_positions=positions,
            trajectory_velocities=velocities,
            trajectory_accelerations=accelerations,
            details=output,
        )

    def _joint_array(self, joints: Any, label: str) -> np.ndarray:
        value = np.ascontiguousarray(joints, dtype=np.float32)
        if value.shape != (self.joint_count,):
            raise ValueError(f"{label} must have shape ({self.joint_count},)")
        if not np.isfinite(value).all():
            raise ValueError(f"{label} must be finite")
        return value


__all__ = ["PlannedMotion", "PlanningRuntime", "TrajectoryPhase"]
