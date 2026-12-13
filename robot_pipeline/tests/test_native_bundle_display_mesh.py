# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the display asset format used by native leases; no runtime launch."""
import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest


def test_exported_gripper_geometry_has_exact_binary_contract(tmp_path):
    pytest.importorskip("trimesh")
    path = Path(__file__).parents[1] / "tools/robot/package_native_bundle.py"
    spec = importlib.util.spec_from_file_location("native_package", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, target = tmp_path / "triangle.obj", tmp_path / "mesh.bin"
    source.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    module.export_display_mesh(source, target)
    data = target.read_bytes()
    assert data[:8] == b"RDMSH001" and struct.unpack_from("<II", data, 8) == (3, 1)
    np.testing.assert_array_equal(np.frombuffer(data, "<f4", count=9, offset=16).reshape(3, 3), [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(np.frombuffer(data, "<u4", count=3, offset=52), [0, 1, 2])
    assert len(data) == 64


def test_grasp_volume_export_rejects_invalid_bounds(tmp_path):
    path = Path(__file__).parents[1] / "tools/robot/package_native_bundle.py"
    spec = importlib.util.spec_from_file_location("native_package_volume", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    target = tmp_path / "volume.bin"
    bounds = np.array([[-.1, -.02, .05], [.1, .02, .12]], np.float32)
    module.export_grasp_volume(bounds, target)
    np.testing.assert_array_equal(np.frombuffer(target.read_bytes(), "<f4").reshape(2, 3), bounds)
    for bad in (np.zeros((2, 3)), bounds[::-1], bounds * np.nan):
        with pytest.raises(ValueError, match="finite minimum"):
            module.export_grasp_volume(bad, target)
