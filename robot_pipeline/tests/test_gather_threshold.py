# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from robot_pipeline._native_runtime import PickPlaceTask


@pytest.mark.parametrize("minimum", [1, 5, 20, 200])
@pytest.mark.parametrize("delta", [-1, 0])
def test_runtime_gather_threshold(minimum, delta):
    task = PickPlaceTask()
    task.select(1, True, 0.)
    while task.state != "attach":
        task.complete(task.token, 1.)
    count = minimum + delta
    assert task.gathered(count, 2., minimum) == (delta == 0)
    assert task.state == "attach"  # Restore dilation and refresh the map first.
    if delta < 0:
        assert f"{count} attachment points < {minimum} required" in task.error


def test_zero_threshold_rejected():
    task = PickPlaceTask()
    task.select(1, True, 0.)
    while task.state != "attach":
        task.complete(task.token, 1.)
    with pytest.raises(ValueError, match="positive"):
        task.gathered(0, 2., 0)
    assert task.state == "attach"


@pytest.mark.parametrize("count", [0, 5])
def test_dilation_restored_after_gather(count):
    task = PickPlaceTask()
    task.select(1, False, 0.)
    while task.state != "confirm":
        assert task.robot_mask_dilation(12) == 12
        task.complete(task.token, 1.)
    assert task.robot_mask_dilation(12) == 12
    task.confirm(2.)
    while task.state != "attach":
        assert task.robot_mask_dilation(12) == 12
        assert task.robot_mask_dilation(9) == 9
        task.complete(task.token, 3.)
    assert task.robot_mask_dilation(12) == 0
    task.gathered(count, 4., 5)
    assert task.robot_mask_dilation(12) == 12
    assert task.robot_mask_dilation(9) == 9  # Slider is not overwritten.


@pytest.mark.parametrize("stop", ["abort", "fail", "timeout"])
@pytest.mark.parametrize("configured", [0, 7, 16])
def test_dilation_restored_on_interruption(stop, configured):
    task = PickPlaceTask()
    task.select(1, True, 0.)
    while task.state != "attach":
        task.complete(task.token, 1.)
    assert task.robot_mask_dilation(configured) == 0
    if stop == "abort":
        task.abort()
    elif stop == "fail":
        task.fail("test failure")
    else:
        task.tick(200.)
    assert task.robot_mask_dilation(configured) == configured


@pytest.mark.parametrize("count", [0, 5])
def test_two_completed_updates_before_and_after_attachment(count):
    task = PickPlaceTask()
    for base in (100, 200):
        task.select(1, True, 0.)
        while task.state != "attach":
            task.complete(task.token, 1.)
        for generation in (base, base, base+1):
            assert not task.mapping_ready(generation)
            assert task.robot_mask_dilation(12) == 0
        assert task.mapping_ready(base+2)
        assert task.gathered(count, 2., 5) == (count >= 5)
        assert task.gather_finished
        assert task.robot_mask_dilation(12) == 12
        assert not task.mapping_ready(base+2)
        assert not task.mapping_ready(base+3)
        assert task.mapping_ready(base+4)
        task.complete(task.token, 3.)
        assert task.state == ("plan_transfer" if count >= 5 else "release")
        assert task.robot_mask_dilation(12) == 12
        task.abort()
        task.reset()
