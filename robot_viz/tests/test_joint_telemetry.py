# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Screen-space telemetry rendering: no controller or robot commands."""
import os
import time

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_joint_bars_are_fixed_color_clear_and_expire():
    import torch

    import robot_viz
    viewer = robot_viz.Viewer(1000, 720, "Joint telemetry test")
    try:
        asset = os.environ.get("VIZ_TEST_ROBOT_ASSET")
        with_robot = robot_viz.has_curobo() and bool(asset)
        link = 0
        if with_robot:
            viewer.load_robot(asset, trajectory_steps=4)
            q = torch.zeros(len(viewer.robot_joint_names()), device="cuda")
            q[1], q[2] = 1., 1.
            link = viewer.robot_link_names().index("gripper")
            viewer.set_robot_joint_state(q)
        viewer.set_camera(0, 0, .3, 1.5, -.8, .4)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())

        def capture(torque, velocity):
            viewer.set_robot_joint_telemetry([link], ["J5"], [[torque, 2., velocity, 5., 2.]], ["rad/s"])
            viewer.render()
            return np.array(viewer.capture_rgba())

        white = capture(0., 0.)
        red = capture(-5., -2.)
        assert np.count_nonzero(white != baseline) > 100
        # Isolate the panel: robot materials may themselves contain red pixels.
        panel = np.any(white != baseline, axis=2)
        red_pixels = panel & (red[:,:,0] > 150) & (red[:,:,1] < 120) & (red[:,:,2] < 120)
        assert red_pixels.sum() > 40
        viewer.clear_world_labels()  # Detection updates must not erase telemetry.
        if with_robot:
            q[0] += .6
            viewer.set_robot_joint_state(q)
        moved = capture(-5., -2.)
        mask = panel & (moved[:,:,0] > 150) & (moved[:,:,1] < 120) & (moved[:,:,2] < 120)
        assert mask.sum() > 40
        np.testing.assert_array_equal(mask, red_pixels)
        # Gripper telemetry is not shown, even when the deployment sends it.
        viewer.set_robot_joint_telemetry(
            [link, link], ["J5", "Grip"],
            [[-5, 2, -2, 5, 2], [5, 5, .1, 5, .1]], ["rad/s", "m/s"])
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), moved)
        # The extra 25% range remains visible beyond the limit marker.
        over = capture(-6.25, -2.5)
        assert np.count_nonzero(over != moved) > 40
        viewer.set_robot_joint_telemetry([], [], [], [])
        viewer.render()
        cleared = np.array(viewer.capture_rgba())
        capture(5., 2.)
        time.sleep(.55)
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), cleared)
        with pytest.raises(ValueError):
            viewer.set_robot_joint_telemetry([link], ["J5"], [[0, 0, 0, 0, 2]], ["rad/s"])
        if with_robot:
            with pytest.raises(ValueError):
                viewer.set_robot_joint_telemetry([999], ["J5"], [[0, 0, 0, 5, 2]], ["rad/s"])
    finally:
        viewer.close()
