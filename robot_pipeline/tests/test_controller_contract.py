# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline controller admission; never connects to a robot."""
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from robot_pipeline._controller_contract import joint_limits, validate_phase
from robot_pipeline.planning import validate_task_plan


@pytest.mark.parametrize("parent,capacity,valid", [("tool",32,True), ("housing",32,False), ("tool",4,False)])
def test_attachment_frame_contract(tmp_path, parent, capacity, valid):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("export_planning", root / "tools/robot/export_planning.py")
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    metadata = {"tool_frames":["tool"], "source":{"attachment":{
        "link_name":"attached_object", "parent_link_name":parent, "sphere_capacity":capacity}}}
    (tmp_path / "robot_kinematics_manifest.json").write_text(json.dumps(metadata))
    if valid:
        export.verify_grasp_geometry(tmp_path)
    else:
        with pytest.raises(ValueError, match="single tool frame"):
            export.verify_grasp_geometry(tmp_path)


def test_compiled_limits_match_controller_client():
    from yam_controller.motion_client import JOINT_NAMES, SOFT_MAX, SOFT_MIN
    limits = joint_limits()
    assert limits["joint_names"] == list(JOINT_NAMES)
    np.testing.assert_allclose(limits["lower"], SOFT_MIN, rtol=0, atol=1e-14)
    np.testing.assert_allclose(limits["upper"], SOFT_MAX, rtol=0, atol=1e-14)
    assert limits["max_acceleration"] == [10.] * 6 + [5.]
    assert limits["max_velocity"][:6] == [2.] * 6
    assert limits["max_effort"] == [20.] * 3 + [5.] * 4


def test_full_range_path_allowed_but_local_jump_rejected():
    q = np.zeros((9, 7), np.float32)
    q[:, 0] = np.linspace(-3., 3., len(q))
    zero = np.zeros_like(q)
    validate_phase(q, zero, zero, np.full(8, 3.), .25, -.035)
    q[1, 0] = -1.39
    with pytest.raises(ValueError, match="knot-to-knot"):
        validate_phase(q, zero, zero, np.full(8, 3.), .25, -.035)


def test_rejects_joint_four_before_confirmation():
    controls = np.zeros((8, 6), np.float32)
    controls[:, 3] = 1.70
    phase = dict(spatial_controls=controls, timing_controls=np.full(32, .04, np.float32),
                 execution_speed_scale=.25)
    with pytest.raises(ValueError, match="Phase 1:.*continuous controller limits"):
        validate_task_plan(dict(positions=np.zeros((1, 3, 7)), retimed_phases=[phase]), .25)


def test_rejects_between_sample_overshoot_and_invalid_inputs():
    q = np.zeros((3, 7), np.float32); q[:, 3] = 1.66
    qd = np.zeros_like(q); qd[1, 3] = 1.
    with pytest.raises(ValueError, match="position exceeds soft limit"):
        validate_phase(q, qd, np.zeros_like(q), [1., 1.], .25, 0.)
    with pytest.raises(ValueError, match="finite and positive"):
        validate_phase(q, np.zeros_like(q), np.zeros_like(q), [0., 1.], .25, 0.)
    q[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_phase(q, np.zeros_like(q), np.zeros_like(q), [1., 1.], .25, 0.)


def test_gripper_hold_does_not_modify_source_and_checks_real_hold():
    q = np.zeros((3, 7), np.float32); q[:, 6] = 100.
    before = q.copy()
    validate_phase(q, np.zeros_like(q), np.zeros_like(q), [1., 1.], .25, -.035)
    np.testing.assert_array_equal(q, before)
    with pytest.raises(ValueError, match="soft limit at joint 7"):
        validate_phase(q, np.zeros_like(q), np.zeros_like(q), [1., 1.], .25, -.06)


@pytest.mark.parametrize("speed", [.5, 1.])
def test_spline_preparation_preserves_controls_and_is_idempotent(speed):
    from robot_pipeline.planning import (
        TrajectoryPhase,
        prepare_controller_phase,
        validate_controller_phase,
    )
    q = np.zeros((3, 7), np.float32)
    q[:, 6] = -.045
    controls = np.zeros((8, 6), np.float32)
    controls[4:, 0] = .05
    optimized = dict(spatial_controls=controls, timing_controls=np.full(32, .04, np.float32),
                     execution_speed_scale=speed)
    phase = TrajectoryPhase(q, np.zeros_like(q), np.zeros_like(q), np.array([.01, .02]), optimized)
    duration = validate_controller_phase(phase, speed, -.045)
    assert duration > 0
    prepared = prepare_controller_phase(phase, q[0], speed)
    assert prepared is phase
    assert prepare_controller_phase(prepared, q[0], speed) is phase
    np.testing.assert_array_equal(phase.retimed["spatial_controls"], controls)


def test_generated_urdf_preserves_geometry_and_soft_limits(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("export_planning", root / "tools/robot/export_planning.py")
    export = importlib.util.module_from_spec(spec); spec.loader.exec_module(export)
    from robot_pipeline.paths import YAM_URDF

    source_urdf = YAM_URDF
    if not source_urdf.is_file():
        pytest.skip("Prepare the external YAM model with tools/download_assets.py")
    original = source_urdf.read_bytes()
    limits = joint_limits()
    source = tmp_path / "input.yml"
    source.write_text(yaml.safe_dump(dict(kinematics=dict(urdf_path=str(source_urdf),
        cspace=dict(joint_names=limits["joint_names"],position_limit_clip=.1,
                    default_joint_position=[0.]*7)))))
    output = tmp_path / "artifact"
    config = yaml.safe_load(export.prepare_config(source, output, limits).read_text())
    assert config["kinematics"]["cspace"]["position_limit_clip"] == 0.
    assert config["kinematics"]["cspace"]["default_joint_position"] == [0., 0., .2, 0., 0., 0.]
    assert config["kinematics"]["cspace"]["joint_names"] == limits["joint_names"][:6]
    assert config["kinematics"]["cspace"]["max_acceleration"] == [10.] * 6
    assert config["kinematics"]["cspace"]["acceleration_scale"] == [1.] * 6
    assert config["kinematics"]["cspace"]["velocity_scale"] == [1.] * 6
    payload_com = np.fromfile(output / "payload_com.f32", dtype=np.float32)
    assert payload_com.shape == (3,)
    assert np.linalg.norm(payload_com) == pytest.approx(.045, abs=1e-6)
    assert config["kinematics"]["lock_joints"] == {"joint7": -.045499}
    assert config["kinematics"]["self_collision_ignore"]["attached_object"] == [
        "tip_left", "tip_right"]
    tree = ET.parse(config["kinematics"]["urdf_path"])
    old = ET.fromstring(original)
    for joint in old.findall("joint"):
        new = tree.find(f"joint[@name='{joint.get('name')}']")
        assert ET.tostring(joint.find("origin")) == ET.tostring(new.find("origin"))
    for name, lo, hi in zip(limits["joint_names"],limits["lower"],limits["upper"]):
        bound = tree.find(f"joint[@name='{name}']/limit")
        assert float(bound.get("lower")) >= lo
        assert float(bound.get("upper")) <= hi
        idx = limits["joint_names"].index(name)
        assert float(bound.get("velocity")) == limits["max_velocity"][idx]
        assert float(bound.get("effort")) == limits["max_effort"][idx]
    assert source_urdf.read_bytes() == original
    assert json.loads((output / "controller_limits.json").read_text()) == limits
    with pytest.raises(FileExistsError):
        export.prepare_config(source, output, limits)
