# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native rendering checks, without a camera or robot controller."""
import os

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_selection_box_and_yellow_workspace():
    viewer = robot_viz.Viewer(800, 600, "Task highlight test")
    try:
        viewer.set_grid_visible(False)
        viewer.set_camera(0, 0, .2, 1.8, -.8, .4)
        viewer.set_world_bounds((-.5, -.5, 0), (.5, .5, .6))
        viewer.set_selection_bounds((-.15, -.15, .1), (.15, .15, .4))
        viewer.render()
        rgb = np.asarray(viewer.capture_rgba())[:, :, :3].astype(float)
        green = (rgb[:, :, 1] > 120) & (rgb[:, :, 1] > 2*rgb[:, :, 0]) & (rgb[:, :, 1] > 2*rgb[:, :, 2])
        yellow = (rgb[:, :, 0] > 180) & (rgb[:, :, 1] > 160) & (rgb[:, :, 2] < 80)
        assert green.sum() > 100
        assert yellow.sum() > 100
        viewer.set_world_bounds_visible(False)
        viewer.render()
        rgb = np.asarray(viewer.capture_rgba())[:, :, :3].astype(float)
        assert ((rgb[:, :, 1] > 120) & (rgb[:, :, 1] > 2*rgb[:, :, 0])).sum() > 100
        viewer.clear_selection_bounds()
        viewer.render()
        rgb = np.asarray(viewer.capture_rgba())[:, :, :3].astype(float)
        assert ((rgb[:, :, 1] > 120) & (rgb[:, :, 1] > 2*rgb[:, :, 0])).sum() == 0
        with pytest.raises(ValueError):
            viewer.set_selection_bounds((0, 0, 0), (0, 1, 1))
    finally:
        viewer.close()
