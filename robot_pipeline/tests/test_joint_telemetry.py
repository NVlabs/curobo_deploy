# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

from robot_pipeline.joint_telemetry import JointTelemetryOverlay


class Viewer:
    enabled = True
    def add_ui_checkbox(self, *a, **kw): pass
    def add_ui_text(self, *a, **kw): pass
    def ui_checkbox(self, key): return self.enabled
    def set_ui_checkbox(self, key, value): self.enabled = value
    def set_ui_text(self, key, value): self.error = value
    def robot_joint_names(self): return [f"joint{i}" for i in range(1, 8)]
    def robot_link_names(self): return ["gripper", "tip_left", "link5", "link4", "link3", "link2", "link1"]
    def set_robot_joint_telemetry(self, *args): self.last = args


def test_feedback_order_units_limits_toggle_and_clear(tmp_path):
    viewer = Viewer()
    (tmp_path / "controller_limits.json").write_text(json.dumps(dict(
        joint_names=viewer.robot_joint_names(), max_effort=[20]*3+[5]*4,
        max_velocity=[2]*6+[.5])))
    overlay = JointTelemetryOverlay(viewer, tmp_path)
    state = SimpleNamespace(effort=[-10]*7, command_effort=[-9]*7, velocity=[-.4]*7)
    overlay.update(state)
    links, names, values, units = viewer.last
    assert links == [6, 5, 4, 3, 2, 0, 1]
    assert names == ["J0", "J1", "J2", "J3", "J4", "J5", "Grip"]
    assert values[0] == [-10, -9, -.4, 20, 2]
    assert values[-1] == [-10, -9, -.4, 5, .5]
    assert units == ["rad/s"]*6+["m/s"]
    viewer.enabled = False
    overlay.update(state)
    assert viewer.last == ([], [], [], [])
    viewer.enabled = True
    overlay.update(None)
    assert viewer.last == ([], [], [], [])


def test_missing_limits_disable_only_overlay(tmp_path):
    viewer = Viewer()
    overlay = JointTelemetryOverlay(viewer, tmp_path)
    overlay.update(SimpleNamespace())
    assert not viewer.enabled
    assert viewer.last == ([], [], [], [])
    assert "Unavailable" in viewer.error
