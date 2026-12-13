# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise voxel attachment and geometric sphere masks without hardware IO."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from robot_pipeline.paths import ARTIFACT_ROOT, SCENEFIELDS_ROOT

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS") != "1",
    reason="requires native CUDA runtime on target GPU",
)


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    library_path = tmp_path_factory.mktemp("attachment_kernels") / "kernels.so"
    subprocess.run([
        os.environ.get("CUDACXX", "/usr/local/cuda/bin/nvcc"),
        "-ccbin", "/usr/bin/g++", "-shared", "-Xcompiler", "-fPIC", "-O2",
        "-arch=native", "-I" + str(SCENEFIELDS_ROOT / "cpp_runtime/mapper/include"),
        str(root / "cpp/attachment_kernels.cu"), "-o", str(library_path),
    ], check=True)
    symbols = subprocess.check_output(["nm", "-D", str(library_path)], text=True)
    return ctypes.CDLL(str(library_path)), symbols


def function(kernels, name, arguments):
    library, symbols = kernels
    symbol, = [line.split()[-1] for line in symbols.splitlines()
               if name in line and " T " in line]
    launch = getattr(library, symbol)
    launch.argtypes = arguments
    launch.restype = None
    return launch


def test_voxel_attachment_seeds_do_not_count_and_robot_is_excluded(kernels):
    import torch
    ptr = ctypes.c_void_p
    seed = function(kernels, "launch_attachment_tip_seeds", [ptr]*11)
    gather = function(kernels, "launch_gather_attachment_neighbors", [
        ptr, ptr, ctypes.c_int, ptr, ptr, ptr, ptr, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ptr, ptr, ptr, ptr, ctypes.c_float, ptr])
    def gpu(value, dtype=torch.float32):
        return torch.tensor(value, dtype=dtype, device="cuda")
    tips = gpu([[0,0,0], [0,0,0]])
    ids = gpu([0,1], torch.int32)
    positions = gpu([[.01,0,.2], [-.01,0,.2]])
    rotations = gpu([[1,0,0,0], [1,0,0,0]])
    tool = gpu([0,0,0]); quat = gpu([1,0,0,0])
    world = gpu(np.eye(4, dtype=np.float32))
    points = torch.zeros((16,3), device="cuda")
    bounds = torch.empty(6, device="cuda"); seeds = torch.empty_like(bounds)
    count = gpu([0], torch.int32)
    # Object, connected environment, disconnected environment, and robot.
    voxels = gpu([[.02,0,.2,.0025], [.045,0,.2,.0025], [.2,0,.2,.0025], [.01,0,.2,.0025]])
    semantics = gpu([[0,0,1,0], [1,0,0,0], [1,0,0,0], [0,1,0,0]], torch.float16)
    selected = torch.zeros(4, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    seed(tips.data_ptr(), ids.data_ptr(), positions.data_ptr(), rotations.data_ptr(),
         tool.data_ptr(), quat.data_ptr(), points.data_ptr(), seeds.data_ptr(),
         bounds.data_ptr(), count.data_ptr(), stream)
    torch.cuda.synchronize()
    assert count.item() == 2  # zero real voxels
    assert torch.isinf(bounds).sum().item() == 0
    assert bounds[0].item() > 1e30  # Seeds did not enter the fit.
    def expand(radius):
        gather(voxels.data_ptr(), semantics.data_ptr(), 4, tool.data_ptr(), quat.data_ptr(),
               world.data_ptr(), seeds.data_ptr(), count.item(), radius, 16,
               points.data_ptr(), bounds.data_ptr(), count.data_ptr(), selected.data_ptr(), .1, stream)
        torch.cuda.synchronize()
    expand(.02)
    assert count.item()-2 == 1
    assert selected.tolist() == [1,0,0,0]
    expand(.03)
    assert count.item()-2 == 2
    assert selected.tolist() == [1,1,0,0]
    np.testing.assert_allclose(bounds.cpu(), [.02,0,.2,.045,0,.2], atol=1e-6)


def test_empty_voxel_attachment_rejects_synthetic_seeds():
    import json

    import torch
    from robot_pipeline._native_runtime import NativeMapperRuntime
    root = ARTIFACT_ROOT
    manifest = json.loads((root / "mapper/single/mapper_aot_manifest.json").read_text())
    if "prepare_semantic_categorical_keep_kernel" not in manifest["kernels"]:
        pytest.skip("Target mapper AOT assets lack current categorical semantic kernels")
    runtime = NativeMapperRuntime(str(root / "mapper/single"), 1000)
    def gpu(value, dtype=torch.float32):
        return torch.tensor(value,dtype=dtype,device="cuda")
    def descriptor(t):
        return dict(ptr=t.data_ptr(),shape=tuple(t.shape), dtype=str(t.dtype).removeprefix("torch."),nbytes=t.numel()*t.element_size())
    buffers = dict(tool_position=gpu([0,0,1]),tool_quaternion=gpu([1,0,0,0]),
        fingertip_points=gpu([[0,0,0],[0,0,0]]),fingertip_links=gpu([0,1],torch.int32),
        link_positions=gpu([[0,0,1],[0,0,1]]),link_quaternions=gpu([[1,0,0,0],[1,0,0,0]]))
    descriptors = {k:descriptor(v) for k,v in buffers.items()}
    seed = torch.zeros((8,3),device="cuda"); pose=torch.eye(4,device="cuda")
    torch.cuda.synchronize()
    runtime.prepare_attachment(seed.data_ptr(),8,1,1,pose.data_ptr(),tuple(np.eye(4,dtype=np.float32).flat))
    result = dict(runtime.attach_geometry([descriptors],1))
    assert result["state"] == "prepared" and result["evidence_source"] == "none"
    assert result["voxel_evaluated"] and result["point_count"] == result["gathered_point_count"] == 0
    assert not hasattr(runtime, "attach_held_mask")


def test_cluster_cell_rotation_uses_world_axes_in_tool_frame(kernels):
    import torch

    ptr = ctypes.c_void_p
    launch = function(kernels, "launch_attachment_voxel_rotation", [ptr] * 4)
    world = torch.tensor([[0,-1,0,.2],[1,0,0,.3],[0,0,1,.4],[0,0,0,1]],
                         dtype=torch.float32, device="cuda")
    quaternion = torch.tensor([.8,.6,0,0], device="cuda")
    robot_from_tool = torch.tensor([[1,0,0],[0,.28,-.96],[0,.96,.28]], device="cuda")
    result = torch.empty((3,3), device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    launch(world.data_ptr(), quaternion.data_ptr(), result.data_ptr(), stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, (world[:3,:3] @ robot_from_tool).T, atol=2e-7, rtol=0)
    launch(world.data_ptr(), None, result.data_ptr(), stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, world[:3,:3].T, atol=0, rtol=0)


def test_depth_sphere_mask_rejects_occluders_and_invalid_depth(kernels):
    import torch

    ptr = ctypes.c_void_p
    launch = function(kernels, "launch_depth_sphere_mask", [
        ptr, ctypes.c_int, ptr, ptr, ctypes.c_int, ptr, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ptr, ptr, ptr,
    ])
    def gpu(value):
        return torch.tensor(value, dtype=torch.float32, device="cuda")

    spheres = gpu([[-.2,0,1,.05]])
    camera = gpu([[1,0,0,.2],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    intrinsics = gpu([1000,1000,3,0])
    depth = gpu([1,.5,1.5,float("nan"),0,1,1])
    enabled = gpu([1])
    mask = torch.empty(7, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream()

    def render():
        launch(spheres.data_ptr(), 1, camera.data_ptr(), intrinsics.data_ptr(), 4,
               depth.data_ptr(), 1, 1, 7, .01, enabled.data_ptr(), mask.data_ptr(),
               stream.cuda_stream)
        stream.synchronize()

    render()
    assert mask.tolist() == [1,0,0,0,0,1,1]
    enabled.zero_()
    render()
    assert mask.tolist() == [0]*7
