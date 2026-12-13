#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify time-optimized YAM plans and controller admission without robot IPC."""
import argparse
import json
from pathlib import Path

import numpy as np
from robot_pipeline.planning import (
    PlanningRuntime,
    validate_retimed_phase,
    validate_task_plan,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--previous-artifacts", type=Path, required=True)
    parser.add_argument("--grasp-insertion-speed-scale", type=float, default=.8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime = PlanningRuntime(args.artifacts)
    runtime.set_execution_speed_scale(.5, args.grasp_insertion_speed_scale)
    home = runtime.default_joint_position.copy()
    runtime.set_current_joint_position(home)
    records = []
    retained = None
    for delta in [.1, -.1, .2]:
        goal = home.copy()
        goal[0] += delta
        plan = runtime.plan_configuration(goal)
        assert plan.success, plan.details
        data = runtime._runtime.download_plan(plan.generation)
        assert len(data["retimed_phases"]) == 1
        phase = data["retimed_phases"][0]
        duration = validate_retimed_phase(phase, .5, float(home[6]), home)
        assert len(phase["spatial_controls"]) == 22
        assert len(phase["timing_controls"]) == 32
        assert np.isclose(duration, phase["duration"]/.5, rtol=.001)
        records.append(dict(kind="configuration",delta=delta,planner_ms=plan.elapsed_ms,
            nominal_duration_s=phase["duration"],admitted_duration_s=duration))
        if retained is None:
            retained = phase
            retained_controls = np.array(phase["timing_controls"], copy=True)
        np.testing.assert_array_equal(retained["timing_controls"], retained_controls)
    with np.load(args.previous_artifacts/"smoke_grasp_1.npz") as data:
        goal = data["q"][-1].copy()
    runtime.set_current_joint_position(goal)
    target = runtime.robot_from_tool()
    runtime.set_current_joint_position(home)
    pose = runtime.plan_pose(target)
    assert pose.success, pose.details
    data = runtime._runtime.download_plan(pose.generation)
    phase = data["retimed_phases"][0]
    duration = validate_retimed_phase(phase, .5, float(home[6]), home)
    records.append(dict(kind="pose",planner_ms=pose.elapsed_ms,
        nominal_duration_s=phase["duration"],admitted_duration_s=duration))
    # This saved endpoint supports a 4 cm linear approach/retreat. Longer
    # approaches are rejected by both the existing and time-optimized planner.
    grasp = runtime.plan_grasp(target,approach_offset=-.04,lift_offset=-.04)
    assert grasp.success, grasp.details
    data = runtime._runtime.download_plan(grasp.generation)
    validate_task_plan(data,.5,args.grasp_insertion_speed_scale)
    phases = []
    for index, phase in enumerate(data["retimed_phases"]):
        speed = .5 * (args.grasp_insertion_speed_scale if index == 1 else 1.)
        assert np.isclose(phase["execution_speed_scale"],speed)
        duration = validate_retimed_phase(phase,speed,float(home[6]))
        phases.append(dict(index=index,execution_speed=speed,
            nominal_duration_s=phase["duration"],admitted_duration_s=duration))
    records.append(dict(kind="grasp",planner_ms=grasp.elapsed_ms,
        approach_offset_m=-.04,lift_offset_m=-.04,phases=phases))
    args.output.write_text(json.dumps(dict(passed=True,physical_execution=False,
        artifacts=str(args.artifacts.resolve()),records=records),indent=2)+"\n")
    print(args.output.read_text(),flush=True)


if __name__ == "__main__":
    main()
