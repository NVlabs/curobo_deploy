# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from robot_pipeline import stereo_recording as module


@pytest.mark.parametrize('cameras', [1])
def test_capture_all_views_and_image_state(tmp_path, monkeypatch, cameras):
    monkeypatch.setattr(module, 'STATE_ROOT', tmp_path)
    class Cuda:
        def cudaMemcpyAsync(self, dst, src, size, direction, stream):
            ctypes.memmove(dst, src, size)
            return 0
        def cudaStreamSynchronize(self, stream):
            return 0
    monkeypatch.setattr(module, '_load_cudart', Cuda)
    @dataclass
    class Calibration:
        fx: float = 100.
        fy: float = 101.
        cx: float = 2.
        cy: float = 1.
        baseline_m: float = .12
    views, storage = [], []
    for index in range(cameras):
        arrays = dict(left_rgb_fp16_nchw=np.full((1,3,2,4), .25+index*.25, np.float16),
                      right_rgb_fp16_nchw=np.full((1,3,2,4), .75, np.float16),
                      inference_robot_state=np.arange(28,dtype=np.float32)+index)
        storage.append(arrays)
        views.append({k: dict(shape=v.shape,dtype=str(v.dtype),ptr=v.ctypes.data) for k,v in arrays.items()})
    timing = dict(capture_timestamp_ns=list(range(cameras)), capture_sequence=[7]*cameras)
    calibrations = [Calibration() for _ in views]
    worlds = np.tile(np.eye(4), (cameras,1,1)); worlds[-1,0,3] = .5
    perception = SimpleNamespace(runner=SimpleNamespace(cuda_buffers=dict(inputs=views[0],outputs={})),
        cuda_stream=0,camera_serial='one',calibration=calibrations[0],world_from_camera_cv=worlds[0],last_capture_result=timing)
    owner = SimpleNamespace(perception=perception, motion=SimpleNamespace(world_from_robot=np.eye(4)),
                            viewer=SimpleNamespace(robot_joint_names=lambda: [f'joint_{i}' for i in range(7)]),
                            controller=None, task=SimpleNamespace(state='attach',object_id=4))
    recorder = module.StereoRecorder()
    path = recorder.capture(owner,'held_object',None)
    # Mutating producer buffers must not affect the queued snapshot.
    for arrays in storage:
        for array in arrays.values():
            array[:] = 0
    recorder.close()
    with np.load(path/'stereo.npz',allow_pickle=False) as result:
        assert result['left_rgb'].shape == (cameras,2,4,3)
        assert result['right_rgb'][0,0,0,0] == 191
        assert result['left_rgb_fp16_nchw'][0,0,0,0,0] == .25
        np.testing.assert_array_equal(result['robot_joint_positions'][0],np.arange(7))
        np.testing.assert_array_equal(result['world_from_camera'],worlds)
    assert json.loads((path/'COMPLETE.json').read_text())['event'] == 'held_object'


def test_rgb_conversion():
    source = np.arange(256,dtype=np.uint8).reshape(1,256,1).repeat(3,axis=2)
    half = (source.transpose(2,0,1).astype(np.float32)/255).astype(np.float16)[None]
    np.testing.assert_array_equal(module.rgb8(half),source)
