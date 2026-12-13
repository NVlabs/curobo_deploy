# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Python boundary owns copies and defaults to disconnected preview."""
import gc

import pytest

native = pytest.importorskip("robot_pipeline._execution")


def test_preview_and_executor_keep_controller_alive():
    controller = native.ControllerClient("/nonexistent/deployment-preview.sock")
    assert controller.status().feedback is None
    task = native.TaskExecutor(controller)
    del controller
    gc.collect()
    assert task.status().phase == "idle"
    assert not task.status().active
    task.stop()
    assert "Preview cannot send robot commands" in task.status().error


def test_owned_plan_copy_and_native_admission():
    phase = native.RetimedMotionPhase()
    controls = [[0.0] * 6 for _ in range(7)]
    phase.spatial_controls = controls
    phase.timing_controls = [.04] * 32
    phase.kind = native.PhaseKind.Home
    phase.execution_speed_scale = .5
    plan = native.RetimedPlan()
    plan.generation = 1
    plan.phases = [phase]
    controls.clear()
    phase.spatial_controls = []
    assert len(plan.phases[0].spatial_controls) == 7
    plan.preflight()
    assert native.admit_phase(plan.phases[0], .5, [0.] * 6 + [-.045]) == 0
    with pytest.raises(ValueError, match="speed changed"):
        native.admit_phase(plan.phases[0], .6, [0.] * 6 + [-.045])
    plan.generation = 0
    with pytest.raises(ValueError, match="generation"):
        plan.preflight()
