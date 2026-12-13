# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target-GPU check for the six-arm-joint planning artifact."""
import os

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("ROBOT_PIPELINE_ARM_ARTIFACT"),
                    reason="requires exported six-joint artifact on target GPU")
def test_gripper_does_not_affect_arm_planning():
    from robot_pipeline.planning import PlanningRuntime

    planner = PlanningRuntime(os.environ["ROBOT_PIPELINE_ARM_ARTIFACT"])
    start = planner.default_joint_position.copy()
    goal = start.copy()
    goal[0] += .1
    plans = []
    for gripper in (0., -.04):
        start[6] = gripper
        planner.set_current_joint_position(start)
        result = planner.plan_configuration(goal)
        assert result.success
        phase, = planner.download_phases(result)
        np.testing.assert_allclose(phase.positions[:, 6], gripper)
        np.testing.assert_array_equal(phase.velocities[:, 6], 0.)
        np.testing.assert_array_equal(phase.accelerations[:, 6], 0.)
        plans.append(phase.positions[:, :6].copy())
    np.testing.assert_allclose(plans[0], plans[1], atol=1e-5)


@pytest.mark.skipif(not os.environ.get("ROBOT_PIPELINE_ARM_ARTIFACT"),
                    reason="requires exported six-joint artifact on target GPU")
@pytest.mark.parametrize("kind", ["pose", "grasp"])
@pytest.mark.parametrize("speed", [.5, 1.])
def test_refined_motion_passes_controller_admission(kind, speed):
    """Exercise both passes and Cartesian insertion/lift, without robot IPC."""
    from robot_pipeline.planning import (
        PlanningRuntime,
        prepare_controller_phase,
        validate_controller_phase,
    )

    planner = PlanningRuntime(os.environ["ROBOT_PIPELINE_ARM_ARTIFACT"])
    goal = planner.default_joint_position.copy()
    goal[:6] = [.2, .8, .9, .2, .2, .2]
    planner.set_current_joint_position(goal)
    target = planner.robot_from_tool()
    planner.set_execution_speed_scale(speed)
    start = goal.copy()
    start[0] -= .1
    planner.set_current_joint_position(start)
    result = (planner.plan_pose(target) if kind == "pose" else planner.plan_grasp(
        target, approach_offset=-.03, lift_offset=.03,
        double_pass_constrained_phases=True))
    assert result.success, result.details
    phases = planner.download_phases(result)
    assert len(phases) == (1 if kind == "pose" else 3)
    for index, phase in enumerate(phases):
        phase_speed = speed * (.8 if kind == "grasp" and index == 1 else 1.)
        prepared = prepare_controller_phase(phase, phase.positions[0], phase_speed)
        duration = validate_controller_phase(prepared, phase_speed, None)
        assert duration == pytest.approx(phase.retimed["duration"] / phase_speed, rel=1.e-3)
        assert np.isfinite(phase.positions).all()
        assert np.max(np.abs(phase.velocities[:, :6])) <= 2.0 + 1.e-3
        assert np.max(np.abs(phase.accelerations[:, :6])) <= 10. + 1.e-3
    # Independent Python dynamics checks the native optimizer's accepted result.
    from pathlib import Path

    import torch
    from curobo._src.robot.dynamics.dynamics import Dynamics
    from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
    from curobo._src.robot.kinematics.kinematics import Kinematics, KinematicsCfg
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg

    artifact = Path(os.environ["ROBOT_PIPELINE_ARM_ARTIFACT"])
    device = DeviceCfg()
    params = Kinematics(KinematicsCfg.from_robot_yaml_file(
        str(artifact / "robot_config.runtime.yml"), device_cfg=device)).kinematics_config
    params.update_link_mass("attached_object", .1)
    params.update_link_com("attached_object", torch.as_tensor(
        np.fromfile(artifact / "payload_com.f32", dtype=np.float32), device="cuda"))
    params.update_link_inertia("attached_object", torch.zeros(6, device="cuda"))
    dynamics = Dynamics(DynamicsCfg(params, device))
    for phase in phases:
        q, v, a = [torch.as_tensor(x[:, :6].copy(), device="cuda", dtype=torch.float32)
                   for x in (phase.positions, phase.velocities, phase.accelerations)]
        dynamics.setup_batch_size(len(q))
        torque = dynamics.compute_inverse_dynamics(JointState(position=q, velocity=v, acceleration=a))
        peak = torque.abs().amax(dim=0).cpu().numpy()
        assert np.all(peak <= np.array([20, 20, 20, 5, 5, 5]) + 1.e-3), peak
