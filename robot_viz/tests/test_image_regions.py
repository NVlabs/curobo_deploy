# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native GL/CUDA interaction test, also exercises browser input hooks."""
import ctypes
import ctypes.util
import os

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(os.environ.get("VIZ_TEST_GPU") != "1", reason="requires GPU display")
def test_image_region_polygon_hide_cancel_and_tiles():
    cuda = ctypes.CDLL(os.environ.get("CUDART_LIBRARY") or ctypes.util.find_library("cudart"))
    pointer = ctypes.c_void_p()
    assert cuda.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(376 * 1344 * 4)) == 0
    assert cuda.cudaMemset(pointer, 100, ctypes.c_size_t(376 * 1344 * 4)) == 0

    class Image:
        __cuda_array_interface__ = {
            "shape": (376, 1344, 4), "typestr": "|u1", "version": 3,
            "data": (pointer.value, False), "strides": None,
        }

    viewer = robot_viz.Viewer(1280, 720, "Image region interaction test")
    try:
        viewer.set_image(Image())
        for i in range(2):
            viewer.add_image_region(str(i), f"Camera {i}", i, 2, (185, 125, 235, 255))
        viewer.render()
        viewer.render()
        # At 1280x720 the 1344x376 overlay is x=816, y=579, w=448,h=125.
        viewer.begin_image_region("1")
        assert viewer.image_region_editing()
        for x, y in ((1080, 610), (1200, 610), (1200, 680), (1080, 680)):
            viewer.inject_mouse_button(0, True, x, y)
            viewer.inject_mouse_button(0, False, x, y)
        viewer.inject_key(13, True)
        viewer.inject_key(13, False)
        assert not viewer.image_region_editing()
        np.testing.assert_allclose(viewer.image_region("1"),
                                   ((40/224,31/125),(160/224,31/125),(160/224,101/125),(40/224,101/125)), atol=.01)
        assert tuple(map(tuple, viewer.image_region("0"))) == ((0,0),(1,0),(1,1),(0,1))
        assert viewer.poll_selection() is None
        committed = viewer.image_region("1")
        viewer.set_image_regions_visible(False)
        viewer.render()
        assert viewer.image_region("1") == committed
        viewer.begin_image_region("1")
        viewer.inject_mouse_button(0, True, 1100, 620)
        viewer.inject_mouse_move(1180, 650)
        viewer.inject_key(27, True)
        viewer.inject_key(27, False)
        assert not viewer.image_region_editing()
        viewer.inject_mouse_button(0, False, 1180, 650)
        assert viewer.is_open() and viewer.image_region("1") == committed
        viewer.begin_image_region("1")
        viewer.inject_mouse_button(0, True, 900, 640)  # wrong tile
        viewer.inject_mouse_button(0, False, 1000, 680)
        assert viewer.image_region("1") == committed
        viewer.reset_image_region("1")
        assert tuple(map(tuple, viewer.image_region("1"))) == ((0,0),(1,0),(1,1),(0,1))
        with pytest.raises(ValueError):
            viewer.add_image_region("1", "Duplicate", 0, 2, (0, 0, 0, 255))
        with pytest.raises(ValueError):
            viewer.add_image_region("bad", "Bad tile", 2, 2, (0, 0, 0, 255))
        viewer.begin_image_region("1")
        viewer.inject_mouse_button(0, True, 1100, 620)
        viewer.clear_image()
        viewer.inject_mouse_button(0, False, 1200, 680)
        assert viewer.is_open()
    finally:
        viewer.close()
        assert cuda.cudaFree(pointer) == 0
