# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual cuRobo-to-controller no-op regression; never opens robot IPC/CAN."""
import os

import numpy as np
import pytest
from robot_pipeline.planning import PlanningRuntime, validate_controller_phase


@pytest.mark.skipif(not os.environ.get("ROBOT_PIPELINE_MOTION_ARTIFACTS"),
                    reason="requires target-GPU YAM planning artifacts")
@pytest.mark.parametrize("gripper", [-.035, -.012])
def test_zero_distance_plan_is_exact_hold_at_full_speed(gripper):
    runtime = PlanningRuntime(os.environ["ROBOT_PIPELINE_MOTION_ARTIFACTS"])
    start = runtime.default_joint_position.copy()
    start[6] = gripper
    runtime.set_current_joint_position(start)
    plan = runtime.plan_configuration(runtime.default_joint_position)
    assert plan.success
    phase, = runtime.download_phases(plan)
    np.testing.assert_array_equal(phase.positions, np.broadcast_to(start, phase.positions.shape))
    assert not np.any(phase.velocities)
    assert not np.any(phase.accelerations)
    for speed in (.1, .5, 1.):
        validate_controller_phase(phase, speed, gripper)

    # A real move must remain a collision-checked, nonconstant trajectory.
    goal = start.copy()
    goal[0] += .02
    moved = runtime.plan_configuration(goal)
    assert moved.success
    motion, = runtime.download_phases(moved)
    assert np.ptp(motion.positions[:, 0]) > .019
    np.testing.assert_allclose(motion.positions[-1, :6], goal[:6], atol=1.e-4)
    validate_controller_phase(motion, .5, gripper)
