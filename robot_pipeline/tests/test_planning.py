# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from robot_pipeline.planning import (
    PlanningRuntime,
    held_planning_position,
)


def _descriptor(pointer: int, shape: tuple[int, ...], dtype: str = "float32"):
    return {
        "ptr": pointer,
        "shape": shape,
        "dtype": dtype,
        "nbytes": int(np.prod(shape)) * np.dtype(dtype).itemsize,
        "readonly": True,
    }


class _FakeNativePlanningRuntime:
    cuda_stream = 77

    def __init__(self, artifact, width, depth, thickness, top, static_cuboids=()):
        self.arguments = (artifact, width, depth, thickness, top)
        self.static_cuboids = static_cuboids
        self.config = {
            "joint_count": 7,
            "trajectory_steps": 3,
            "phase_count": 3,
            "default_joint_position": [0.0] * 7,
            "table_width": width,
            "table_depth": depth,
            "table_thickness": thickness,
            "table_top_z": top,
        }
        self.cuda_buffers = {
            "default_joint_position": _descriptor(1000, (7,)),
            "current_joint_position": _descriptor(2000, (7,)),
            "table_box": _descriptor(3000, (1, 10)),
            "table_rgba": _descriptor(4000, (1, 4), "uint8"),
        }
        self.current = None

    def set_current_joint_position(self, joints):
        self.current = np.array(joints, copy=True)
        return self.cuda_buffers

    def plan_configuration(self, goal):
        assert np.asarray(goal).shape == (7,)
        return self._plan("configuration", 1, 1)

    def plan_pose(self, transform):
        np.testing.assert_array_equal(transform, np.eye(4, dtype=np.float32))
        return self._plan("pose", 1, 3)

    def plan_grasp(self, transform, approach, lift, double_pass):
        np.testing.assert_array_equal(transform, np.eye(4, dtype=np.float32))
        assert (approach, lift) == (-0.15, -0.12)
        self.double_pass = double_pass
        result = self._plan("grasp", 3, 2)
        result.update(
            status=0,
            goalset_index=0,
            phase_success=(1, 1, 1),
            used_rrt=(0, 0, 0),
            rrt_iterations=(0, 0, 0),
        )
        return result

    def download_plan(self, generation):
        assert generation == 2
        values = np.arange(3 * 3 * 7, dtype=np.float32).reshape(3, 3, 7)
        return {
            "generation": 2,
            "kind": "grasp",
            "trajectory_dt": (0.1, 0.2, 0.3),
            "positions": values,
            "velocities": values + 1.0,
            "accelerations": values + 2.0,
            "retimed_phases": [_retimed(speed) for speed in (.25, .2, .2)],
        }

    def robot_from_tool(self):
        return np.eye(4, dtype=np.float32)

    @staticmethod
    def _plan(kind, phases, generation):
        shape = (phases, 3, 7)
        elements = int(np.prod(shape))
        return {
            "generation": generation,
            "kind": kind,
            "success": True,
            "phase_count": phases,
            "trajectory_dt": tuple(0.1 * (index + 1) for index in range(phases)),
            "elapsed_ms": 4.5,
            "buffers": {
                "trajectory_positions": _descriptor(5000, shape),
                "trajectory_velocities": _descriptor(5000 + elements * 4, shape),
                "trajectory_accelerations": _descriptor(
                    5000 + elements * 8, shape
                ),
            },
        }


def test_standalone_planner_keeps_preview_on_cuda_until_download(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(
        sys.modules,
        "robot_pipeline._native_runtime",
        SimpleNamespace(NativePlanningRuntime=_FakeNativePlanningRuntime),
    )
    artifacts = tmp_path / "motion"
    runtime = PlanningRuntime(artifacts)
    assert runtime.config["table_width"] == 2.0
    assert runtime.buffers["table_box"].__cuda_array_interface__["shape"] == (
        1,
        10,
    )
    runtime.set_current_joint_position(np.zeros(7))
    plan = runtime.plan_grasp(
        np.eye(4), lift_offset=-0.12, double_pass_constrained_phases=True
    )
    assert plan.success
    assert plan.trajectory_positions.__cuda_array_interface__["shape"] == (9, 7)
    phases = runtime.download_phases(plan)
    assert len(phases) == 3
    np.testing.assert_array_equal(phases[1].segment_dt_s, (0.2, 0.2))
    assert phases[2].positions.shape == (3, 7)


@pytest.mark.parametrize("override", [None, True])
def test_constrained_refinement_defaults_off_with_explicit_opt_in(monkeypatch, tmp_path, override):
    monkeypatch.setitem(sys.modules, "robot_pipeline._native_runtime",
        SimpleNamespace(NativePlanningRuntime=_FakeNativePlanningRuntime))
    runtime = PlanningRuntime(tmp_path)
    kwargs = {} if override is None else dict(double_pass_constrained_phases=override)
    runtime.plan_grasp(np.eye(4), lift_offset=-.12, **kwargs)
    assert runtime._runtime.double_pass is (False if override is None else override)


def test_pose_plan_is_one_phase_and_rejects_invalid_transform(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules, "robot_pipeline._native_runtime",
        SimpleNamespace(NativePlanningRuntime=_FakeNativePlanningRuntime),
    )
    runtime = PlanningRuntime(tmp_path)
    plan = runtime.plan_pose(np.eye(4, dtype=np.float32))
    assert plan.kind == "pose" and plan.success and plan.phase_count == 1
    assert plan.trajectory_positions.__cuda_array_interface__["shape"] == (3, 7)
    with pytest.raises(ValueError):
        runtime.plan_pose(np.zeros((4, 4), dtype=np.float32))


def _retimed(speed=.25):
    return dict(spatial_controls=np.zeros((8, 6), np.float32),
                timing_controls=np.full(32, .04, np.float32),
                execution_speed_scale=speed, duration=5.)


class _FakeMotion:
    def __init__(self):
        self.enabled = True
        self.pending = None
        self.blocked = None
        self.sent = []
        self.targets = []
        self.complete = True

    def send_retimed_spline(self, state, spatial, timing, speed, duration, now_ns):
        sequence = len(self.sent) + 1
        self.sent.append((spatial.copy(), timing.copy(), speed, duration, state.command_position[6]))
        self.pending = sequence
        return sequence

    def update(self, state, now_ns):
        if self.complete:
            self.pending = None

    def send_target(self, state, target, speed, now_ns, *, duration_s):
        self.targets.append(tuple(target))
        self.pending = 100 + len(self.targets)
        return self.pending

    def stop(self, state, now_ns):
        self.pending = 999
        return self.pending


def _state(now_ns, gripper=-0.035, *, fault=0):
    return SimpleNamespace(
        position=(0.0,) * 6 + (gripper,),
        command_position=(0.0,) * 6 + (gripper,),
        velocity=(0.0,) * 7, sample_monotonic_ns=now_ns,
        controller_state=1, fault_code=fault,
    )


def test_planning_uses_held_reference_not_tracking_lag():
    state = _state(1)
    state.position = (0.01,) * 6 + (-0.034,)
    np.testing.assert_allclose(held_planning_position(state, np.zeros(7)), state.command_position)
    state.position = (0.04,) * 6 + (-0.034,)
    state.velocity = (0.06,) * 6 + (0.,)
    np.testing.assert_allclose(held_planning_position(state, np.zeros(7)), state.command_position)


@pytest.mark.parametrize("field,value", [("controller_state", 2), ("fault_code", 1),
    ("position", (float("nan"),)*7), ("velocity", (float("inf"),)*7),
    ("command_position", (float("nan"),)*7)])
def test_planning_still_requires_valid_holding_feedback(field, value):
    state = _state(1)
    setattr(state, field, value)
    with pytest.raises(ValueError, match="fault-free Holding"):
        held_planning_position(state, np.zeros(7))


def test_preview_wrapper_uses_separate_native_buffer():
    calls = []
    runtime = PlanningRuntime.__new__(PlanningRuntime)
    runtime._runtime = SimpleNamespace(
        cuda_stream=77,
        preview_joint_position=lambda *args: calls.append(args) or _descriptor(9000, (1,7)),
    )
    plan = SimpleNamespace(generation=5)
    result = runtime.preview_joint_position(plan, 100, -.035)
    assert calls == [(5, 100, -.035)]
    assert result.__cuda_array_interface__["data"][0] == 9000


def test_download_rejects_failed_plan_without_touching_native():
    runtime = PlanningRuntime.__new__(PlanningRuntime)
    plan = SimpleNamespace(success=False)
    with pytest.raises(ValueError, match="failed plans"):
        runtime.download_phases(plan)
