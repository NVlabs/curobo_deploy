# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured-FK attachment requires no held-object model or physical hardware."""
import os
import struct

import numpy as np
import pytest


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS") != "1",
                    reason="requires CUDA and target robot geometry")
def test_point_cloud_mode_has_zero_learned_mask_and_current_gpu_fk():
    import torch
    from robot_pipeline._native_runtime import NativeHeldObjectRuntime
    from robot_pipeline.paths import ROBOT_HELD_CROP
    from robot_pipeline.runtime import CudaBufferView

    magic, joints, links, vertices, tool = struct.unpack_from("<8s4I", ROBOT_HELD_CROP.read_bytes())
    assert magic == b"HELDCRP1" and joints == 7
    runtime = NativeHeldObjectRuntime("", str(ROBOT_HELD_CROP), .06)
    stream = torch.cuda.current_stream()
    state = torch.zeros(28, device="cuda")
    positions = torch.zeros((links, 3), device="cuda")
    quaternions = torch.zeros((links, 4), device="cuda")
    quaternions[:, 0] = 1
    rgb = torch.zeros((720, 1280, 3), device="cuda", dtype=torch.uint8)
    def descriptor(tensor):
        return dict(ptr=tensor.data_ptr(), shape=list(tensor.shape),
                    dtype=str(tensor.dtype).split(".")[-1],
                    nbytes=tensor.numel() * tensor.element_size())
    inputs = {key: descriptor(tensor) for key, tensor in (
        ("left_rgb", rgb), ("inference_robot_state", state),
        ("robot_link_positions", positions), ("robot_link_quaternions", quaternions))}
    for xyz in ((.1, .2, .3), (-.2, .4, .5)):
        positions[tool] = torch.tensor(xyz, device="cuda")
        prediction = runtime.infer(inputs, stream.cuda_stream)
        def output(key):
            return torch.as_tensor(CudaBufferView(prediction[key], stream.cuda_stream, runtime), device="cuda")
        assert torch.count_nonzero(output("mask")).item() == 0
        assert torch.count_nonzero(output("score_logit")).item() == 0
        np.testing.assert_allclose(output("tool_position").cpu().numpy().reshape(-1), xyz)
        np.testing.assert_array_equal(output("link_positions").cpu().numpy().reshape(links, 3),
                                      positions.cpu().numpy())
