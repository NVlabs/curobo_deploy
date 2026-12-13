# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline admission and exact controller handoff for time-optimized phases."""

import numpy as np
import pytest
from robot_pipeline.planning import validate_retimed_phase, validate_task_plan


def phase(speed=.5):
    controls = np.zeros((8, 6), dtype=np.float32)
    controls[4:, 0] = .05
    return dict(spatial_controls=controls, timing_controls=np.full(32, .04, np.float32),
                duration=5., execution_speed_scale=speed)


def test_admission_rejects_changed_speed_reference_and_nonpositive_timing():
    planned = phase()
    assert validate_retimed_phase(planned, .5, -.045) > 0
    with pytest.raises(ValueError, match="replan"):
        validate_retimed_phase(planned, .8, -.045)
    held = np.array([.001, 0, 0, 0, 0, 0, -.045], np.float32)
    with pytest.raises(ValueError, match="held command reference"):
        validate_retimed_phase(planned, .5, -.045, held)
    planned["timing_controls"][3] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_retimed_phase(planned, .5, -.045)


@pytest.mark.parametrize("insertion", [.25, .8, 1.])
def test_insertion_and_lift_use_selected_speed_multiplier(insertion):
    downloaded = dict(positions=np.zeros((3, 81, 7), np.float32),
                      retimed_phases=[phase(.5), phase(.5 * insertion), phase(.5 * insertion)])
    validate_task_plan(downloaded, .5, insertion)
    downloaded["retimed_phases"][2]["execution_speed_scale"] = .3
    with pytest.raises(ValueError, match="replan"):
        validate_task_plan(downloaded, .5, insertion)


@pytest.mark.parametrize("controls", [None, [], [phase()]])
def test_task_plan_requires_controls_for_every_phase(controls):
    downloaded = dict(positions=np.zeros((3, 81, 7), np.float32), retimed_phases=controls)
    with pytest.raises(ValueError, match="retimed controls"):
        validate_task_plan(downloaded, .5)


@pytest.mark.parametrize("insertion", [0., -.1, 1.1, float("nan"), float("inf")])
def test_invalid_insertion_scale_rejected(insertion):
    from robot_pipeline.planning import grasp_phase_speed
    with pytest.raises(ValueError, match="insertion speed scale"):
        grasp_phase_speed(.5, 1, 3, insertion)
