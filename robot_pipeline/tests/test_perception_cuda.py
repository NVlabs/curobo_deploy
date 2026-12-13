# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real GPU adapter without engines, cameras, or robot artifacts."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from robot_pipeline.paths import SCENEFIELDS_ROOT


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_CUDA") != "1", reason="opt-in CUDA test")
def test_perception_cuda_adapter(tmp_path):
    root = Path(__file__).resolve().parents[1]
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc")
    assert nvcc, "CUDA compiler required"
    binary = tmp_path / "perception_cuda_test"
    subprocess.run([
        nvcc, "-ccbin", os.environ.get("CUDAHOSTCXX", "/usr/bin/g++"),
        "-std=c++17", "-O2", "-arch=native", "--extended-lambda",
        f"-I{root / 'cpp'}", f"-I{SCENEFIELDS_ROOT / 'cpp_runtime/neural/include'}",
        f"-I{SCENEFIELDS_ROOT / 'cpp_runtime/mapper/include'}",
        str(root / "tests/perception_cuda_test.cu"), str(SCENEFIELDS_ROOT / "cpp_runtime/neural/src/postprocess.cu"),
        str(root / "cpp/attachment_kernels.cu"),
        "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
