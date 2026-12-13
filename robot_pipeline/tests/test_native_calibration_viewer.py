# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator controls and motion interlocks; no native IPC, camera or motors."""

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from robot_pipeline.native_calibration_motion import CalibrationMotion
from robot_pipeline.native_calibration_viewer import CalibrationControls, ReplayFeedback

from robot_pipeline import native_calibration_motion as implementation


class Client:
    def __init__(self):
        self.q = np.zeros(7, dtype=np.float32)
        self.reference = self.q.copy()
        self.velocity = self.q.copy()
        self.pending = 0
        self.error = ""
        self.fault = 0
        self.state = 1
        self.stale = False
        self.sent = []

    def status(self):
        return NS(
            error=self.error,
            pending=self.pending,
            payload_mass_kg=0.2,
            feedback=NS(
                sample_ns=0 if self.stale else time.monotonic_ns(),
                position=self.q.copy(),
                command_position=self.reference.copy(),
                velocity=self.velocity.copy(),
                state=self.state,
                fault=self.fault,
                accepted=0,
                applied=0,
            ),
        )

    def send_phase(self, packet, speed):
        self.sent.append((packet, speed))
        self.pending = 42
        return 42

    def stop(self):
        self.sent.append("stop")
        self.pending = 43
        return 43


@pytest.fixture
def rig(monkeypatch):
    client = Client()
    packet = dict(
        spatial_controls=np.zeros((12, 6), dtype=np.float32),
        timing_controls=np.zeros(32, dtype=np.float32),
        duration=1.0,
        execution_speed_scale=0.25,
    )
    phase = NS(retimed=packet)
    plan = NS(success=True)

    class Runtime:
        def set_execution_speed_scale(self, value):
            self.speed = value

        def set_current_joint_position(self, value):
            self.reference = value.copy()

        def plan_configuration(self, value):
            self.goal = value.copy()
            return plan

        def download_phases(self, value):
            assert value is plan
            return [phase]

    runtime = Runtime()
    monkeypatch.setattr(
        implementation, "prepare_controller_phase", lambda phase, *args: phase
    )
    session = NS(
        client=client, observations=[], joints=[], candidate=None, global_fit=False
    )
    motion = CalibrationMotion(session, runtime=runtime, phase_factory=NS)
    return client, session, motion, runtime


def test_preview_is_read_only_and_execute_preserves_gripper_and_payload(rig):
    client, session, motion, runtime = rig
    client.reference[6] = 0.03
    client.q[6] = 0.03
    target = np.full(6, 0.1, dtype=np.float32)
    motion.preview(target, 0.25)
    assert not client.sent
    np.testing.assert_allclose(runtime.goal, np.append(target, np.float32(0.03)))
    motion.execute(target, 0.25)
    packet, speed = client.sent[0]
    assert packet.payload_mass_kg == 0.2 and packet.duration == 1.0 and speed == 0.25
    assert motion.executing and motion.plan is None
    with pytest.raises(ValueError, match="Preview"):
        motion.execute(target, 0.25)
    assert len(client.sent) == 1
    motion.stop()
    assert client.sent[-1] == "stop"


@pytest.mark.parametrize(
    "change",
    ["target", "speed", "reference", "measured", "fault", "stale", "pending", "moving"],
)
def test_execute_rejects_changed_preview_or_unready_controller(rig, change):
    client, session, motion, runtime = rig
    target = np.full(6, 0.1, dtype=np.float32)
    speed = 0.25
    motion.preview(target, speed)
    if change == "target":
        target[0] += 0.01
    elif change == "speed":
        speed = 0.3
    elif change == "reference":
        client.reference[0] += 0.001
    elif change == "measured":
        client.q[0] += 0.04
    elif change == "fault":
        client.fault = 1
    elif change == "stale":
        client.stale = True
    elif change == "pending":
        client.pending = 7
    elif change == "moving":
        client.velocity[0] = 0.03
    with pytest.raises(ValueError):
        motion.execute(target, speed)
    assert not client.sent


def test_uncertain_delivery_invalidates_preview_and_is_never_retried(rig):
    client, session, motion, runtime = rig
    target = np.full(6, 0.1, dtype=np.float32)
    motion.preview(target, 0.25)

    def failed(packet, speed):
        client.sent.append("uncertain")
        raise RuntimeError("Delivery unconfirmed")

    client.send_phase = failed
    with pytest.raises(RuntimeError):
        motion.execute(target, 0.25)
    with pytest.raises(ValueError):
        motion.execute(target, 0.25)
    assert client.sent == ["uncertain"] and motion.executing and motion.plan is None


def test_reference_change_during_planning_cannot_produce_an_executable_preview(rig):
    client, session, motion, runtime = rig
    original = runtime.plan_configuration

    def superseded(goal):
        result = original(goal)
        client.reference[0] += 0.01
        return result

    runtime.plan_configuration = superseded
    with pytest.raises(ValueError, match="changed while planning"):
        motion.preview(np.zeros(6, dtype=np.float32), 0.25)
    assert motion.plan is None and not client.sent


class Viewer:
    def __init__(self):
        self.values = {}
        self.enabled = {}
        self.labels = {}

    def configure_ui_section(self, *args):
        pass

    def add_ui_text(self, key, label, value, **kwargs):
        self.values[key] = value

    add_ui_checkbox = add_ui_text

    def add_ui_button(self, key, label, **kwargs):
        self.values[key] = False
        self.labels[key] = label

    def add_ui_slider_float(self, key, label, lo, hi, step, value, **kwargs):
        assert lo <= value <= hi
        self.values[key] = value

    add_ui_slider_int = add_ui_slider_float

    def ui_float(self, key):
        return self.values[key]

    ui_int = ui_checkbox = ui_float

    def set_ui_float(self, key, value):
        self.values[key] = value

    set_ui_text = set_ui_float

    def set_ui_enabled(self, key, value):
        self.enabled[key] = value


def test_controls_share_segmentation_thresholds_and_guard_apply_and_motion(rig):
    client, session, motion, runtime = rig
    viewer = Viewer()
    ui = CalibrationControls(viewer, client.q, dict(lower=[-2] * 7, upper=[2] * 7))
    viewer.values.update(robot_score=0.3, robot_mask=0.7, robot_dilation=4)
    ui.configure_capture(session)
    assert (session.robot_score, session.mask_threshold, session.mask_dilation) == (
        0.3,
        0.7,
        4,
    )
    ui.refresh(session, motion, False)
    assert viewer.enabled["capture"] and viewer.enabled["plan"]
    assert not viewer.enabled["execute"] and not viewer.enabled["apply"]
    session.candidate = {}
    ui.refresh(session, motion, False)
    assert not viewer.enabled["apply"]
    viewer.values["reviewed"] = True
    ui.refresh(session, motion, False)
    assert viewer.enabled["apply"]
    motion.executing = True
    ui.refresh(session, motion, False)
    assert (
        viewer.enabled["stop"]
        and not viewer.enabled["capture"]
        and not viewer.enabled["plan"]
        and not viewer.enabled["apply"]
    )
    client.stale = True
    ui.refresh(session, motion, False)
    assert viewer.enabled["stop"] and not viewer.enabled["execute"]


def test_replay_never_enables_hardware_or_apply(rig):
    client, session, motion, runtime = rig
    session.candidate = {}
    viewer = Viewer()
    ui = CalibrationControls(
        viewer, client.q, dict(lower=[-2] * 7, upper=[2] * 7), replay=True
    )
    viewer.values["reviewed"] = True
    motion.plan = NS()
    motion.target = np.zeros(6, dtype=np.float32)
    motion.speed = 0.25
    ui.refresh(session, motion, False)
    assert not any(
        viewer.enabled[key] for key in ("capture", "execute", "apply", "stop")
    )
    replay = ReplayFeedback(np.zeros(7, dtype=np.float32))
    assert replay.status().feedback.state == 1 and not hasattr(replay, "send_phase")


def test_robot_mesh_follows_named_fk_for_native_registration(tmp_path):
    from robot_pipeline.native_calibration import RobotSurface
    from test_native_calibration import visual_fixture

    path = tmp_path / "robot.vizrobot"
    visual_fixture(path)
    surface = RobotSurface(path, ["base", "moving", "unused"])
    vertices = surface.mesh_at(
        [[10, 0, 0], [0, 3, 0], [0, 0, 0]], [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    )
    np.testing.assert_allclose(vertices[:3], [[0, 3, 0], [1, 3, 0], [0, 4, 0]])
    np.testing.assert_allclose(vertices[3:], [[10, 0, 2], [11, 0, 2], [10, 1, 2]])
    assert vertices.dtype == np.float32 and surface.faces.dtype == np.int32
