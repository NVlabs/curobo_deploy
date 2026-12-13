# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from robot_pipeline._native_runtime import AutoPickLoop


def test_start_waits_for_new_frames_and_stop_never_selects():
    loop = AutoPickLoop()
    assert loop.next(100, 1, 0.) == -1
    loop.start(100)
    assert loop.next(104, 1, 0.) == -1
    assert loop.next(105, 1, 0.) == 0
    loop.stop()
    assert loop.next(500, 1, 0.) == -1


def test_same_object_can_be_retried_and_detection_count_can_change():
    loop = AutoPickLoop()
    loop.start(0)
    for generation in range(5, 25):
        assert loop.next(generation, 1, float(generation)) == 0
        assert loop.running
    loop.settle(30)
    assert loop.next(34, 5, 34.) == -1
    for generation in range(35, 55):
        assert 0 <= loop.next(generation, 5, float(generation)) < 5
    assert loop.next(55, 1, 55.) == 0


def test_empty_region_waits_two_minutes_and_requires_fresh_observation():
    loop = AutoPickLoop()
    loop.start(0)
    for _ in range(20):
        assert loop.next(5, 0, 0.) == -1
    assert loop.running
    for generation in range(6, 120):
        loop.next(generation, 0, float(generation))
        assert loop.running
    loop.next(119, 0, 120.)
    assert loop.running  # Repeated frame cannot finish the wait.
    loop.next(120, 0, 120.)
    assert not loop.running and loop.status == "Region empty"


def test_new_detection_resets_empty_timer():
    loop = AutoPickLoop()
    loop.start(0)
    for generation in range(5, 14):
        loop.next(generation, 0, float(generation))
    assert loop.next(14, 1, 119.) == 0
    loop.next(15, 0, 120.)
    loop.next(16, 0, 239.)
    assert loop.running
    loop.next(17, 0, 240.)
    assert not loop.running


def test_initial_failure_plus_five_retries_requests_home_and_keeps_auto_running():
    loop = AutoPickLoop()
    assert not loop.planning_failed()
    loop.start(0)
    assert [loop.planning_failed() for _ in range(6)] == [False]*5 + [True]
    assert loop.running and "going home" in loop.status
    assert not loop.planning_failed()  # Retry streak starts over after recovery.


def test_successful_grasp_and_new_start_reset_planning_failures():
    loop = AutoPickLoop()
    loop.start(0)
    for _ in range(4):
        assert not loop.planning_failed()
    loop.planning_succeeded()
    assert [loop.planning_failed() for _ in range(6)] == [False]*5 + [True]
    for _ in range(4):
        assert not loop.planning_failed()
    loop.stop()
    loop.start(20)
    assert not loop.planning_failed()


def test_empty_region_requests_home_once_then_new_objects_resume_auto():
    loop = AutoPickLoop()
    loop.start(100)
    assert loop.next(104, 0, 1.) == -1
    assert not loop.take_empty_home()  # Wait for the settled map.
    assert loop.next(105, 0, 2.) == -1
    assert loop.take_empty_home()
    assert not loop.take_empty_home()
    for generation in range(106, 115):
        assert loop.next(generation, 0, float(generation - 100)) == -1
        assert loop.running and not loop.take_empty_home()
    assert loop.next(115, 1, 16.) == 0
    assert loop.running
    loop.next(116, 0, 17.)
    assert loop.take_empty_home()  # A separate empty interval may park again.


def test_stop_or_expired_empty_wait_discards_home_request():
    loop = AutoPickLoop()
    loop.start(0)
    loop.next(5, 0, 1.)
    loop.stop()
    assert not loop.take_empty_home()
    loop.start(10)
    assert not loop.take_empty_home()
    loop.next(15, 0, 2.)
    loop.next(16, 0, 122.)
    assert not loop.running and not loop.take_empty_home()
