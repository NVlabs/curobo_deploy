# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured-FK snapshots use no RGB, depth image, prompt, or inference engine."""
import gc
import os
import struct

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_CUDA") != "1", reason="opt-in CUDA test")


@pytest.mark.parametrize("cameras", [1])
def test_geometry_snapshots_are_immutable_and_leases_bound_reuse(tmp_path, cameras):
    import torch
    from robot_pipeline._native_runtime import NativeAttachmentGeometryRuntime
    from robot_pipeline.runtime import CudaBufferView

    path = tmp_path / "geometry.bin"
    path.write_bytes(b"HELDCRP1" + struct.pack("<4I", 7, 1, 1, 0)
                     + np.zeros(3, '<f4').tobytes() + np.zeros(1, '<i4').tobytes()
                     + np.array([-.01, 0, 0, .01, 0, 0], '<f4').tobytes()
                     + np.zeros(2, '<i4').tobytes())
    runtime = NativeAttachmentGeometryRuntime(str(path), cameras)
    positions = torch.tensor([[.1, .2, .3]], device='cuda')
    rotations = torch.tensor([[1., 0., 0., 0.]], device='cuda')

    def descriptor(value):
        return dict(ptr=value.data_ptr(), shape=tuple(value.shape), dtype='float32',
                    nbytes=value.numel()*4)

    inputs = [dict(robot_link_positions=descriptor(positions),
                   robot_link_quaternions=descriptor(rotations)) for _ in range(cameras)]
    streams = [torch.cuda.current_stream().cuda_stream] * cameras
    first = runtime.capture(inputs, streams)
    original = positions.clone()
    positions.add_(1.)
    second = runtime.capture(inputs, streams)
    third = runtime.capture(inputs, streams)
    with pytest.raises(RuntimeError, match="leased"):
        runtime.capture(inputs, streams)
    for snapshot in first:
        assert set(snapshot) == {'fingertip_points', 'fingertip_links', 'link_positions',
                                 'link_quaternions', 'tool_position', 'tool_quaternion'}
        value = torch.as_tensor(CudaBufferView(snapshot['tool_position'], streams[0], snapshot), device='cuda')
        torch.testing.assert_close(value, original[0])
    # Holding just one descriptor must retain the slot after the parent is gone.
    lease = first[0]['tool_position']
    del first, snapshot, value
    gc.collect()
    with pytest.raises(RuntimeError, match="leased"):
        runtime.capture(inputs, streams)
    del lease
    gc.collect()
    assert len(runtime.capture(inputs, streams)) == cameras
    bad = [dict(view) for view in inputs]
    bad[0]['robot_link_positions'] = dict(bad[0]['robot_link_positions'], nbytes=4)
    with pytest.raises(ValueError, match="extent"):
        runtime.capture(bad, streams)
    assert second and third
