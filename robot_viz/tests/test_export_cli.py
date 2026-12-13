# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export argument validation runs before importing cuRobo or touching a GPU."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXPORTER = Path(__file__).resolve().parents[1] / "tools/export_robot.py"


def test_source_export_cli_help_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, str(EXPORTER), "--help"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0
    assert "--curobo-root" in result.stdout


def test_export_cli_reports_invalid_curobo_root_before_gpu_use(tmp_path):
    result = subprocess.run([sys.executable, str(EXPORTER), str(tmp_path / "robot.yml"),
                            str(tmp_path / "robot.vizrobot"), "--curobo-root", str(tmp_path)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2
    assert "--curobo-root must point to a cuRobo checkout" in result.stderr
    assert not (tmp_path / "robot.vizrobot").exists()


def test_urdf_visual_colors_resolve_named_inline_and_missing_materials(tmp_path):
    from robot_viz.export_robot import _urdf_visual_colors
    source = tmp_path / "robot.urdf"
    source.write_text('''<robot name="test">
      <material name="grey"><color rgba="0.25 0.25 0.25 1"/></material>
      <link name="body">
        <visual><material name="grey"/></visual>
        <visual><material name="grey"><color rgba="1 0.5 0 0.5"/></material></visual>
        <visual/><visual><material name="texture_only"/></visual>
        <visual><material name="inline_black"/></visual>
        <visual><material name="inline_black"><color rgba="0 0 0 1"/></material></visual>
      </link></robot>''')
    colors = _urdf_visual_colors(source)["body"]
    np.testing.assert_array_equal(colors[0], [64, 64, 64, 255])
    np.testing.assert_array_equal(colors[1], [255, 128, 0, 128])
    assert colors[2:4] == [None, None]
    np.testing.assert_array_equal(colors[4], [0, 0, 0, 255])
    np.testing.assert_array_equal(colors[5], [0, 0, 0, 255])


@pytest.mark.parametrize("rgba", ["1 0 0", "nan 0 0 1", "2 0 0 1", "-1 0 0 1"])
def test_urdf_visual_colors_reject_invalid_rgba(tmp_path, rgba):
    from robot_viz.export_robot import _urdf_visual_colors
    source = tmp_path / "robot.urdf"
    source.write_text(f'<robot><link name="body"><visual><material><color rgba="{rgba}"/></material></visual></link></robot>')
    with pytest.raises(ValueError, match="Invalid URDF visual color"):
        _urdf_visual_colors(source)
