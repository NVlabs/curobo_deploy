# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in CUDA/GL overlay test, independent of the robot controller."""
import os

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_SPHERES"), reason="requires CUDA/GL display")
def test_sphere_overlay_draw_clear_and_transform():
    import torch

    import robot_viz
    viewer = robot_viz.Viewer(640, 480, "Sphere overlay test")
    try:
        viewer.set_camera(0, 0, 0, 1.5, -.8, .4)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())
        spheres = torch.tensor([[0., 0., 0., .1], [.2, 0., 0., -1.]], device="cuda")
        world = np.eye(4, dtype=np.float32)
        viewer.set_robot_spheres(spheres, tuple(world.reshape(-1)))
        viewer.render()
        first = np.array(viewer.capture_rgba())
        assert np.count_nonzero(first != baseline) > 100
        rgb = first[:, :, :3].astype(float)
        orange = (rgb[:, :, 0] > 1.8 * rgb[:, :, 1]) & (rgb[:, :, 0] > 5 * rgb[:, :, 2])
        rows, columns = np.nonzero(orange)
        area = (rows.max() - rows.min() + 1) * (columns.max() - columns.min() + 1)
        assert orange.sum() / area > .65  # Filled surface rather than three rings.
        assert np.ptp(rgb[:, :, 0][orange]) > 30  # Smooth surface lighting.
        world[0, 3] = .3
        viewer.set_robot_spheres(spheres, tuple(world.reshape(-1)))
        viewer.render()
        assert np.count_nonzero(np.array(viewer.capture_rgba()) != first) > 100
        viewer.clear_robot_spheres()
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), baseline)
        with pytest.raises(ValueError):
            viewer.set_robot_spheres(spheres[:, :3].contiguous(), tuple(world.reshape(-1)))
    finally:
        viewer.close()


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_SPHERES"), reason="requires CUDA/GL display")
def test_solid_spheres_respect_foreground_and_background_depth():
    import torch

    import robot_viz

    viewer = robot_viz.Viewer(640, 480, "Solid sphere depth test")
    try:
        viewer.set_camera(0, 0, 0, 1.5, 0., 0.)  # Looking along negative X.
        viewer.set_grid_visible(False)
        viewer.render()
        spheres = torch.tensor([[0., 0., 0., .12]], device="cuda")
        viewer.set_robot_spheres(spheres, tuple(np.eye(4, dtype=np.float32).flat))
        viewer.set_point_size(24.)
        colors = torch.tensor([[30, 50, 240, 255]], dtype=torch.uint8, device="cuda")
        for x, foreground in ((.3, True), (-.3, False)):
            points = torch.tensor([[x, 0., 0.]], device="cuda")
            viewer.set_point_cloud(points, colors)
            for _ in range(2):
                viewer.render()
            image = np.asarray(viewer.capture_rgba())
            center = image[image.shape[0] // 2, image.shape[1] // 2, :3].astype(float)
            if foreground:
                assert center[2] > 3 * center[0] and center[2] > 150
            else:
                assert center[0] > 1.8 * center[1] and center[0] > 5 * center[2]
    finally:
        viewer.close()
