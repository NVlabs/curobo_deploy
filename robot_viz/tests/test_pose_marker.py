# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refreshed pose marker must remain draggable across operator UI ticks."""
import os

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_reapplying_marker_preserves_continuous_drag():
    import robot_viz

    viewer = robot_viz.Viewer(640, 480, "Pose marker drag regression")
    pose = np.eye(4, dtype=np.float32)

    def update():
        viewer.set_pose_marker(tuple(pose.flat), size=.16,
                               translation_step=.005, rotation_step_degrees=2.)

    try:
        viewer.set_grid_visible(False)
        viewer.set_camera(0., 0., 0., 1.5, 0., 0.)
        update()
        viewer.render()
        # The +Y translation handle projects right of the origin in this view.
        x = round(320 + 240 / np.tan(np.radians(55 / 2)) * .16 / 1.5)
        viewer.inject_mouse_button(0, True, x, 240)
        update()  # The normal per-frame refresh used to cancel this drag.
        viewer.inject_mouse_move(x + 20, 240)
        edited = viewer.poll_pose_marker()
        assert edited is not None
        first = np.array(edited).reshape(4, 4)
        assert first[1, 3] > .04
        pose[:] = first
        update()
        viewer.inject_mouse_move(x + 40, 240)
        edited = viewer.poll_pose_marker()
        assert edited is not None
        second = np.array(edited).reshape(4, 4)
        assert second[1, 3] > first[1, 3] + .04
        pose[:] = second
        update()
        viewer.inject_mouse_button(0, False, x + 40, 240)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3))
        assert pose[0, 3] == 0 and pose[2, 3] == 0
    finally:
        viewer.close()
