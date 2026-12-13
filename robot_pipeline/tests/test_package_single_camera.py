# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject unsupported camera counts before copying or opening deployment assets."""
import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("count", [0, 2, 3])
def test_bundle_packager_requires_exactly_one_camera(tmp_path, count):
    path = Path(__file__).resolve().parents[1] / "tools/robot/package_native_bundle.py"
    spec = importlib.util.spec_from_file_location("package_native_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ValueError, match="exactly one camera"):
        module.package({"cameras": [{}] * count}, tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
