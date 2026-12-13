# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real GL/NVENC orientation test; no robot or camera is needed."""
import os
import subprocess

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_NVENC"), reason="requires GL/NVENC")
@pytest.mark.parametrize("present", [True, False])
def test_h264_matches_upright_rgba_capture(present):
    decoder = os.environ.get("VIZ_TEST_H264_DECODER")
    if not decoder:
        pytest.skip("set VIZ_TEST_H264_DECODER to the built viz_h264_decode helper")

    import robot_viz

    viewer = robot_viz.Viewer(640, 480, "Video orientation regression")
    try:
        # The controls and image layout make the frame vertically asymmetric.
        for _ in range(3):
            viewer.render(present=present)
        for bitrate in (8_000_000, 6_000_000):
            # A changed bitrate also exercises encoder teardown/recreation.
            for _ in range(2):
                viewer.render(present=present)
                reference = np.asarray(viewer.capture_rgba())[..., :3].astype(np.float32)
                data, _, keyframe = viewer.capture_h264(30, bitrate, True)
                assert keyframe
                result = subprocess.run([decoder, "640", "480"], input=data,
                                        capture_output=True, check=True, timeout=15)
                decoded = np.frombuffer(result.stdout, np.uint8).reshape(480, 640, 3).astype(np.float32)
                upright_error = np.abs(decoded - reference).mean()
                flipped_error = np.abs(decoded[::-1] - reference).mean()
                assert upright_error < 8, (upright_error, flipped_error)
                assert flipped_error > upright_error + 5, (upright_error, flipped_error)
    finally:
        viewer.close()
