# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the same installed viewer with and without native cuRobo support."""

import os
import subprocess
import sys

import numpy as np
import pytest

import robot_viz


def test_build_capability_and_native_dependencies():
    from robot_viz import _viz

    enabled = robot_viz.has_curobo()
    assert isinstance(enabled, bool)
    expected = os.environ.get("VIZ_EXPECT_CUROBO")
    if expected is not None:
        assert enabled == (expected == "1")
    linked = subprocess.check_output([
        sys.executable, "-I", "-c",
        'import ctypes, sys; from pathlib import Path; ctypes.CDLL(sys.argv[1]); print(Path("/proc/self/maps").read_text())',
        _viz.__file__,
    ], text=True)
    assert ("libcurobo_robot_runtime" in linked) == enabled


def test_robot_api_accepts_joints_only():
    for name in ("set_robot_geometry", "set_robot_state", "set_robot_target",
                 "set_robot_trajectory"):
        assert not hasattr(robot_viz.Viewer, name)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires CUDA/GL display")
def test_voxels_render_in_both_builds_and_disabled_robot_calls_are_actionable():
    import torch

    viewer = robot_viz.Viewer(320, 240, "Optional cuRobo regression")
    try:
        viewer.set_camera(0, 0, 0, 1.5, -.8, .4)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())
        voxels = torch.tensor([[0., 0., 0., .3]], device="cuda", dtype=torch.float32)
        viewer.set_sparse_voxels(voxels)
        viewer.render()
        assert np.count_nonzero(np.array(viewer.capture_rgba()) != baseline) > 100
        viewer.clear_sparse_voxels()
        viewer.set_esdf_slice(voxels)
        viewer.render()
        assert np.count_nonzero(np.array(viewer.capture_rgba()) != baseline) > 100

        if not robot_viz.has_curobo():
            # Fail on the missing capability before inspecting a model or array.
            operations = [
                lambda: viewer.load_robot("missing.vizrobot"),
                lambda: viewer.set_robot_joint_state(None),
                lambda: viewer.set_robot_target_joint_state(None),
                lambda: viewer.set_robot_joint_trajectory(None),
                lambda: viewer.robot_joint_names(),
                lambda: viewer.robot_link_names(),
                lambda: viewer.robot_link_transform(0),
                lambda: viewer.set_robot_pose(tuple(np.eye(4, dtype=np.float32).flat)),
                lambda: viewer.set_robot_spheres_visible(True),
                lambda: viewer.set_robot_joint_focus([0., 0., 0.], .1, 0, 1),
                lambda: viewer.play_robot_trajectory([.1], 4),
            ]
            for operation in operations:
                with pytest.raises(RuntimeError, match="VIZ_WITH_CUROBO=ON"):
                    operation()
            # Unsupported robot operations must leave scene rendering usable.
            assert viewer.render()
    finally:
        viewer.close()
