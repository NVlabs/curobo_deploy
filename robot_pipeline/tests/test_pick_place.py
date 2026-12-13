# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No camera, robot connection, or trajectory commands needed for policy tests."""

import pytest
from robot_pipeline._native_runtime import PickPlaceTask


def finish(task):
    token = task.token
    task.complete(token, 1.)
    return token


def test_complete_cycle_and_identity_lock():
    task = PickPlaceTask()
    task.select(7, False, 0.)
    with pytest.raises(RuntimeError):
        task.select(8, True, 0.)
    assert task.object_id == 7
    assert task.state == "open"
    finish(task)
    assert task.state == "generate"
    finish(task)
    assert task.state == "plan_grasp"
    finish(task)
    assert task.state == "confirm"
    with pytest.raises(RuntimeError):
        finish(task)
    task.confirm(1.)
    sequence = []
    while task.state != "idle":
        sequence.append(task.state)
        finish(task)
    assert sequence == ["approach", "insert", "close", "lift", "attach",
                        "plan_transfer", "transfer", "release", "detach", "plan_home", "home"]
    assert not hasattr(task, "payload")
    task.select(8, True, 2.)
    assert task.state == "open"
    finish(task); finish(task); finish(task)
    assert task.state == "approach"


@pytest.mark.parametrize("count", [0, 1, 4, 5, 6])
def test_empty_grasp_opens_before_home_and_skips_drop(count):
    task = PickPlaceTask()
    task.select(7, True, 0.)
    while task.state != "attach": finish(task)
    token = task.token
    assert task.gathered(count, 1.) == (count >= 1)
    if count >= 1:
        assert task.state == "attach" and task.token == token
        finish(task)
        assert task.state == "plan_transfer"
    else:
        assert f"{count} attachment points < 1 required" in task.error
        assert task.state == "attach" and task.token == token
        assert task.robot_mask_dilation(12) == 12
        finish(task)  # Adapter completes only after the restored-map wait.
        with pytest.raises(RuntimeError, match="stale"):
            task.complete(token, 1.)
        sequence = []
        while task.state != "idle":
            sequence.append(task.state)
            finish(task)
        assert sequence == ["release", "detach", "plan_home", "home"]


@pytest.mark.parametrize("automatic", [False, True])
def test_drop_failure_releases_detaches_and_reselects_in_auto(automatic):
    task = PickPlaceTask()
    task.select(7, automatic, 0.)
    while task.state != "plan_transfer":
        if task.state == "confirm":
            task.confirm(1.)
        else:
            finish(task)
    token = task.token
    task.drop_failed(1.)
    with pytest.raises(RuntimeError, match="stale"):
        task.complete(token, 1.)
    sequence = []
    while task.state != "idle":
        sequence.append(task.state)
        finish(task)
    assert sequence == (["release", "detach"] if automatic else
                        ["release", "detach", "plan_home", "home"])
    task.select(8, automatic, 2.)
    assert task.state == "open"


def test_abort_invalidates_callback_and_allows_reset():
    task = PickPlaceTask()
    task.select(7, True, 0.)
    while task.state != "close":
        finish(task)
    token = task.token
    task.abort()
    with pytest.raises(RuntimeError):
        task.complete(token, 2.)
    task.reset()
    assert task.state == "idle"


def test_confirmation_wait_and_timeout():
    task = PickPlaceTask()
    task.select(1, False, 0.)
    finish(task); finish(task); finish(task)
    assert task.state == "confirm"
    task.tick(1000.)
    assert task.state == "confirm"
    task.confirm(1000.)
    task.tick(1121.)
    assert task.state == "error" and "timed out" in task.error


def test_home_policy_has_no_pause_or_resume():
    task = PickPlaceTask()
    assert not hasattr(task, "pause") and not hasattr(task, "resume")
    task.go_home(0.)
    assert task.state == "plan_home"
    finish(task)
    assert task.state == "home"
    finish(task)
    assert task.state == "idle"
    task.select(7, True, 2.)
    with pytest.raises(RuntimeError, match="abort"):
        task.go_home(3.)
    task.abort(); task.go_home(3.)
    task.abort(); task.reset(); task.select(7, True, 4.)
    while task.state != "close": finish(task)
    task.abort()
    task.go_home(5.)
    assert task.state == "plan_home"


@pytest.mark.parametrize("phase", ["generate", "plan_grasp", "confirm"])
def test_failed_grasp_can_select_another_object(phase):
    task = PickPlaceTask()
    task.select(7, phase != "confirm", 0.)
    while task.state != phase:
        finish(task)
    stale = task.token
    task.discard_grasp("discard preview")
    assert task.state == "idle" and task.object_id == -1
    task.select(8, False, 2.)
    assert task.object_id == 8 and task.state == "open"
    with pytest.raises(RuntimeError, match="stale"):
        task.complete(stale, 3.)


@pytest.mark.parametrize("phase", ["approach", "insert", "close", "attach", "plan_transfer"])
def test_grasp_retry_cannot_unlock_execution_or_payload(phase):
    task = PickPlaceTask()
    task.select(7, True, 0.)
    while task.state != phase:
        finish(task)
    with pytest.raises(RuntimeError, match="pre-motion"):
        task.discard_grasp("failure")
    assert task.state == phase and task.object_id == 7


@pytest.mark.parametrize("automatic", [False, True])
def test_successful_drop_returns_home_only_in_click_mode(automatic):
    task = PickPlaceTask()
    task.select(7, automatic, 0.)
    while task.state != "detach":
        if task.state == "confirm":
            task.confirm(1.)
        else:
            finish(task)
    finish(task)
    assert task.state == ("idle" if automatic else "plan_home")
    if automatic:
        task.select(8, True, 2.)
        assert task.state == "open" and task.object_id == 8


@pytest.mark.parametrize("automatic", [False, True])
def test_failed_pickup_releases_before_retry_and_exhaustion_goes_home(automatic):
    from robot_pipeline._native_runtime import AutoPickLoop
    loop = AutoPickLoop()
    loop.start(0)
    task = PickPlaceTask()
    for attempt in range(6):
        task.select(attempt, automatic, 0.)
        while task.state != "attach":
            if task.state == "confirm":
                task.confirm(1.)
            else:
                finish(task)
        retry = not loop.planning_failed()
        assert not task.gathered(0, 1., 5, retry)
        finish(task)
        assert task.state == "release"
        finish(task)
        assert task.state == "detach"
        finish(task)
        assert task.state == ("idle" if automatic and attempt < 5 else "plan_home")
        if task.state == "plan_home":
            finish(task); finish(task)
        assert task.state == "idle" and loop.running
    assert not loop.planning_failed()  # New budget after returning home.


def test_home_retry_does_not_disable_abort_or_stalled_action_timeout():
    task = PickPlaceTask()
    with pytest.raises(RuntimeError, match='not planning home'):
        task.retry_home(0.)
    task.go_home(0.)
    task.retry_home(100.)
    task.tick(121.)
    assert task.state == 'plan_home'
    token = task.token
    task.abort()
    with pytest.raises(RuntimeError):
        task.retry_home(130.)
    with pytest.raises(RuntimeError, match='stale'):
        task.complete(token, 130.)
    task.reset()
    task.go_home(200.)
    task.retry_home(210.)
    task.tick(331.)
    assert task.state == 'error'


def test_drop_retries_extend_only_planning_and_stop_still_invalidates_work():
    task = PickPlaceTask()
    task.select(7, True, 0.)
    while task.state != "plan_transfer":
        finish(task)
    token = task.token
    for attempt in range(20):
        now = 100. + 100. * attempt
        task.retry_transfer(now)
        task.tick(now + 119.)
        assert task.state == "plan_transfer" and task.token == token
        assert not task.drop_reached
    task.abort()
    with pytest.raises(RuntimeError):
        task.retry_transfer(2200.)
    with pytest.raises(RuntimeError):
        task.complete(token, 2200.)
    task.reset()
    task.select(7, True, 2300.)
    while task.state != "plan_transfer":
        task.complete(task.token, 2300.)
    task.retry_transfer(2301.)
    task.tick(2422.)
    assert task.state == "error"  # A stalled retry still times out.


@pytest.mark.parametrize("gather_success", [False, True])
def test_recovery_release_is_distinct_from_reaching_the_drop(gather_success):
    task = PickPlaceTask()
    task.select(7, True, 0.)
    while task.state != "attach":
        finish(task)
    task.gathered(int(gather_success), 1., 1, True)
    while task.state != "detach":
        finish(task)
    assert task.drop_reached == gather_success
    finish(task)
    assert task.state == "idle"
    task.reset()
    assert not task.drop_reached
