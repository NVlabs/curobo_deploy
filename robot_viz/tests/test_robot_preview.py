# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native playback tests. No controller or mapper is constructed."""
import os
import time

import numpy as np
import pytest

import robot_viz


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_ROBOT_ASSET"), reason="requires robot asset and GPU display")
def test_green_preview_animates_without_replacing_current_robot():
    import torch

    viewer = robot_viz.Viewer(1280, 720, "Isolated robot preview test")
    try:
        viewer.load_robot(os.environ["VIZ_TEST_ROBOT_ASSET"], trajectory_steps=4)
        n = len(viewer.robot_joint_names())
        q = torch.zeros(n, device="cuda", dtype=torch.float32)
        trajectory = q.repeat(4, 1)
        trajectory[:, 0] = torch.tensor([-.6, -.2, .2, .6], device="cuda")
        viewer.set_camera(0, 0, .25, 1.4, -.8, .4)
        viewer.set_robot_joint_state(q)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())
        viewer.set_robot_joint_trajectory(trajectory)
        with pytest.raises(ValueError):
            viewer.play_robot_trajectory([.15], 3)
        with pytest.raises(ValueError):
            viewer.play_robot_trajectory([float("nan")], 4)
        viewer.play_robot_trajectory([.15], 4)
        viewer.render()
        first = np.array(viewer.capture_rgba())
        time.sleep(.2)
        viewer.render()
        second = np.array(viewer.capture_rgba())
        for frame in (first, second):
            rgb = frame[:, :, :3].astype(float)
            green = (rgb[:, :, 1] > 90) & (rgb[:, :, 1] > 2*rgb[:, :, 0]) & (rgb[:, :, 1] > 2*rgb[:, :, 2])
            assert green.sum() > 100
        assert np.count_nonzero(first != second) > 100
        viewer.clear_robot_trajectory()
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), baseline)
    finally:
        viewer.close()


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_ROBOT_ASSET"), reason="requires robot asset and GPU display")
def test_target_robot_updates_independently_of_measured_state_and_trajectory():
    import torch

    viewer = robot_viz.Viewer(1280, 720, "Independent target robot test")
    try:
        viewer.load_robot(os.environ["VIZ_TEST_ROBOT_ASSET"], trajectory_steps=4)
        n = len(viewer.robot_joint_names())
        measured = torch.zeros(n, device="cuda", dtype=torch.float32)
        target = measured.clone()
        viewer.set_camera(0, 0, .25, 1.4, -.8, .4)
        viewer.set_robot_joint_state(measured)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())
        target[1] = .7
        viewer.set_robot_target_joint_state(target)
        viewer.render()
        first = np.array(viewer.capture_rgba())
        target[1] = -.7
        viewer.set_robot_target_joint_state(target)
        viewer.render()
        second = np.array(viewer.capture_rgba())
        assert np.count_nonzero(first != second) > 100
        assert np.count_nonzero(baseline != second) > 100
        rgb = second[:, :, :3].astype(float)
        blue = (rgb[:, :, 2] > 90) & (rgb[:, :, 2] > 1.2 * rgb[:, :, 0])
        assert blue.sum() > 100
        with pytest.raises(ValueError):
            viewer.set_robot_target_joint_state(target[:-1])
        trajectory = measured.repeat(4, 1)
        trajectory[:, 1] = .35
        viewer.set_robot_joint_trajectory(trajectory)
        viewer.play_robot_trajectory([.1], 4)
        viewer.render()
        assert np.count_nonzero(np.array(viewer.capture_rgba()) != second) > 100
        viewer.clear_robot_trajectory()
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), second)
        viewer.clear_robot_target()
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), baseline)
    finally:
        viewer.close()


@pytest.mark.skipif(not os.environ.get("VIZ_TEST_ROBOT_ASSET"), reason="requires robot asset and GPU display")
def test_joint_focus_clips_geometry_without_changing_gpu_robot_pose():
    import torch

    viewer = robot_viz.Viewer(1280, 720, "Joint axis focus test")
    try:
        viewer.load_robot(os.environ["VIZ_TEST_ROBOT_ASSET"], trajectory_steps=1)
        q = torch.zeros(len(viewer.robot_joint_names()), device="cuda", dtype=torch.float32)
        viewer.set_camera(0, 0, .25, 1.4, -.8, .4)
        viewer.render()
        background = np.array(viewer.capture_rgba())
        viewer.set_robot_joint_state(q)
        viewer.render()
        baseline = np.array(viewer.capture_rgba())
        pose = np.asarray(viewer.robot_link_transform(1)).reshape(4, 4)
        np.testing.assert_allclose(pose[3], [0, 0, 0, 1])
        viewer.set_robot_joint_focus(pose[:3, 3].tolist(), .06, 0, 1)
        viewer.render()
        focused = np.array(viewer.capture_rgba())
        assert np.count_nonzero(focused != baseline) > 100
        assert np.count_nonzero(focused != background) > 100
        viewer.set_robot_joint_focus([100., 100., 100.], .05, 0, 1)
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), background)
        with pytest.raises(ValueError):
            viewer.set_robot_joint_focus([0., 0., 0.], 0., 0, 1)
        viewer.clear_robot_joint_focus()
        viewer.render()
        np.testing.assert_array_equal(np.array(viewer.capture_rgba()), baseline)
        np.testing.assert_array_equal(viewer.robot_link_transform(1), pose.ravel())
    finally:
        viewer.close()
