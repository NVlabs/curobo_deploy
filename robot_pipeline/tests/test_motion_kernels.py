# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real CUDA goal padding without engines, cameras, or a controller."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS") != "1",
                    reason="requires native CUDA runtime on target GPU")
def test_grasp_goals_use_fixed_capacity(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    compiler = os.environ.get("CUDAHOSTCXX") or shutil.which("g++")
    assert compiler, "C++ compiler required"
    binary = tmp_path / "motion_kernels_test"
    subprocess.run([
        nvcc, "-ccbin", compiler, "-std=c++17", "-O2", "-arch=native",
        f"-I{root / 'cpp'}", str(root / "tests/motion_kernels_test.cu"),
        str(root / "cpp/motion_kernels.cu"), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
