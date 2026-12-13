# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Window recreation must tolerate FreeGLUT's deferred close callbacks."""
import os

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_reopening_viewer_does_not_receive_previous_window_close():
    def render_window():
        viewer = robot_viz.Viewer(320, 240, "Window lifecycle test")
        try:
            assert viewer.render()
            assert viewer.is_open()
            assert np.asarray(viewer.capture_rgba()).shape == (240, 320, 4)
        finally:
            viewer.close()

    for _ in range(3):
        render_window()
