# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small controller feedback adapter; FK, layout and colors stay in Viz C++."""
import json
from pathlib import Path


class JointTelemetryOverlay:
    def __init__(self, viewer, motion_artifacts):
        self.viewer = viewer
        self.layout = None
        self.limits_path = Path(motion_artifacts) / "controller_limits.json"
        viewer.add_ui_checkbox("show_joint_telemetry", "Joint torque / velocity", True, section="Robot")
        viewer.add_ui_text("joint_telemetry_legend", "Joint labels",
                           "Nm: reported / command estimate; velocity: measured", section="Robot")
        viewer.add_ui_text("joint_telemetry_scale", "Color",
                           "White to red: absolute value / controller limit", section="Robot")

    def clear(self):
        self.viewer.set_robot_joint_telemetry([], [], [], [])

    def update(self, state):
        try:
            self._update(state)
        except (OSError, KeyError, ValueError, IndexError) as error:
            # A display/configuration error must not interrupt robot execution.
            self.clear()
            self.viewer.set_ui_checkbox("show_joint_telemetry", False)
            self.viewer.set_ui_text("joint_telemetry_legend", f"Unavailable: {error}")

    def _update(self, state):
        if state is None or not self.viewer.ui_checkbox("show_joint_telemetry"):
            self.clear()
            return
        if self.layout is None:
            # YAM joint child origins are the physical joint anchors. The
            # gripper is prismatic: label its moving tip in m/s, not rad/s.
            joint_links = dict(zip(
                ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"),
                ("link1", "link2", "link3", "link4", "link5", "gripper", "tip_left")))
            names = list(self.viewer.robot_joint_names())
            limits = json.loads(self.limits_path.read_text())
            if names != limits["joint_names"]:
                raise ValueError("joint telemetry limits do not match the robot joint order")
            links = list(self.viewer.robot_link_names())
            self.layout = (names, [links.index(joint_links[name]) for name in names],
                           limits["max_effort"], limits["max_velocity"])
        names, links, torque_limits, velocity_limits = self.layout
        values = [[state.effort[i], state.command_effort[i], state.velocity[i],
                   torque_limits[i], velocity_limits[i]] for i in range(len(names))]
        self.viewer.set_robot_joint_telemetry(
            links, ["Grip" if name == "joint7" else f"J{i}" for i, name in enumerate(names)],
            values, ["m/s" if name == "joint7" else "rad/s" for name in names])
