# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in isolated GL/CUDA click test; no perception or robot connection."""
import os

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(os.environ.get("VIZ_TEST_GPU") != "1", reason="requires GPU display")
def test_voxel_click_returns_world_surface_after_camera_change():
    import torch

    viewer = robot_viz.Viewer(1280, 720, "World-space selection test")
    voxels = torch.tensor([[.4, -.3, .7, .1]], device="cuda", dtype=torch.float32)
    try:
        viewer.set_sparse_voxels(voxels)
        for yaw, expected in ((0., [.45, -.3, .7]), (np.pi / 2, [.4, -.25, .7])):
            viewer.set_camera(.4, -.3, .7, 1., yaw, 0.)
            viewer.render()
            viewer.render()
            viewer.inject_mouse_move(640, 360)
            viewer.inject_mouse_button(0, True, 640, 360)
            viewer.inject_mouse_button(0, False, 640, 360)
            viewer.render()
            hit = viewer.poll_selection()
            assert hit is not None and hit.type == robot_viz.SelectionType.VOXEL
            np.testing.assert_allclose(hit.world_position, expected, atol=.002)
        # A click on empty background must never manufacture a world hit.
        viewer.clear_sparse_voxels()
        viewer.render()
        viewer.inject_mouse_button(0, True, 640, 100)
        viewer.inject_mouse_button(0, False, 640, 100)
        viewer.render()
        hit = viewer.poll_selection()
        assert hit is not None and hit.world_position is None
    finally:
        viewer.close()
