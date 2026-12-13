# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native RGB inset colors preserve mask labels and distinguish object tracks."""
import os

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_robot_is_red_and_object_color_decodes_track_id():
    import torch

    import robot_viz

    viewer = robot_viz.Viewer(640, 480, "RGB robot and instance colors")
    rgb = torch.zeros((64, 64, 4), dtype=torch.uint8, device="cuda")
    labels = torch.zeros((64, 64), dtype=torch.uint32, device="cuda")
    labels[:32, :32] = 1  # Robot.
    labels[:32, 32:] = 3  # Object track 1, encoded as track + 2.
    labels[32:, :32] = 4  # Object track 2.
    try:
        viewer.set_image(rgb)
        viewer.set_mask_alpha(1.)
        viewer.set_mask(labels, robot_label=1, label_offset=2)
        viewer.render()
        image = np.asarray(viewer.capture_rgba())[:, :, :3]
        assert np.count_nonzero(np.all(image == [255, 70, 70], axis=2)) > 100
        colors = []
        for track in (1, 2):
            value = (track * 1664525 + 1013904223) & 0xffffffff
            color = np.array([63.75 + .75 * ((value >> (8 * c)) & 255) for c in range(3)])
            colors.append(color)
            assert np.count_nonzero(np.all(np.abs(image.astype(float) - color) <= 1, axis=2)) > 100
        assert np.linalg.norm(colors[0] - colors[1]) > 30
        # Ordinary label 1 remains generic unless explicitly marked as robot.
        viewer.set_mask(labels)
        viewer.render()
        image = np.asarray(viewer.capture_rgba())[:, :, :3]
        assert not np.any(np.all(image == [255, 70, 70], axis=2))
        viewer.clear_mask()
        viewer.set_mask_alpha(.5)
        boxes = torch.tensor([[8., 8., 56., 56.]], device="cuda")
        colors = torch.tensor([[20, 200, 100, 255]], dtype=torch.uint8, device="cuda")
        viewer.set_boxes_2d(boxes, colors)
        viewer.render()
        image = np.asarray(viewer.capture_rgba())[:, :, :3]
        assert np.count_nonzero(np.all(np.abs(image.astype(float) - [10, 100, 50]) <= 1, axis=2)) > 30
        viewer.clear_mask()
        viewer.render()
        image = np.asarray(viewer.capture_rgba())[:, :, :3]
        assert not np.any(np.all(image == [255, 70, 70], axis=2))
    finally:
        viewer.close()
