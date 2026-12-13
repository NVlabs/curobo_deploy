# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion visuals use the deployment viewer exporter and a separate joint config."""

import importlib.util
import sys
from pathlib import Path

import yaml


def test_default_exporter_is_deployment_viewer_and_source_config_is_preserved(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("export_motion_visual", tools / "export_motion_visual.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "robot.yml"
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot/>")
    config = {"kinematics": {
        "cspace": {"joint_names": [f"joint{i}" for i in range(1, 8)]},
        "lock_joints": {"joint7": -.04},
        "urdf_path": "robot.urdf", "asset_root_path": ".",
    }}
    source.write_text(yaml.safe_dump(config))
    before = source.read_bytes()
    output = tmp_path / "visual/yam.vizrobot"
    calls = []
    monkeypatch.setattr(sys, "argv", ["export_motion_visual", "--robot-config", str(source),
                                    "--output", str(output)])
    monkeypatch.setattr(module.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    module.main()

    assert source.read_bytes() == before
    command, options = calls.pop()
    exporter = Path(command[1])
    assert exporter.is_file()
    assert exporter.parts[-4:] == ("curobo_deploy", "robot_viz", "tools", "export_robot.py")
    assert options == {"check": True}
    resolved = yaml.safe_load(Path(command[2]).read_text())["kinematics"]
    assert resolved["lock_joints"] == {}
    assert Path(resolved["urdf_path"]) == urdf
    assert Path(resolved["asset_root_path"]) == tmp_path
