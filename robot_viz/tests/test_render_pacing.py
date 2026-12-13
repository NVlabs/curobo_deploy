# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rendering/capture must not inherit a powered-off monitor's one-Hz swaps."""
import ctypes
import ctypes.util
import os
import time

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(os.environ.get("VIZ_TEST_GPU") != "1", reason="requires GL/CUDA display")
@pytest.mark.parametrize("present", [True, False])
def test_display_pacing_and_capture_without_presentation(present):
    viewer = robot_viz.Viewer(320, 240, "Render pacing regression")
    try:
        # The Ada regression reproduces with DPMS off and swap interval one.
        glx = ctypes.CDLL(ctypes.util.find_library("GLX"))
        glx.glXGetCurrentDisplay.restype = ctypes.c_void_p
        glx.glXGetCurrentDrawable.restype = ctypes.c_ulong
        glx.glXQueryDrawable.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_uint)]
        interval = ctypes.c_uint()
        glx.glXQueryDrawable(glx.glXGetCurrentDisplay(), glx.glXGetCurrentDrawable(),
                            0x20F1, ctypes.byref(interval))  # GLX_SWAP_INTERVAL_EXT
        assert interval.value == 0
        viewer.add_ui_checkbox("frame_marker", "Frame marker", False)
        for _ in range(2):
            assert viewer.render(present=present)
        before = np.array(viewer.capture_rgba())
        viewer.set_ui_checkbox("frame_marker", True)
        samples = []
        for _ in range(4):
            start = time.monotonic()
            assert viewer.render(present=present)
            samples.append(time.monotonic() - start)
        # Broad allowance for shared GPU/display load, while catching 1s stalls.
        assert sum(samples) / len(samples) < .25, samples
        after = np.array(viewer.capture_rgba())
        assert before.shape == after.shape == (240, 320, 4)
        assert np.count_nonzero(before != after) > 20
    finally:
        viewer.close()
