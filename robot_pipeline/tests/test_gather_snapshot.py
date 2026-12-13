# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from robot_pipeline.gather_snapshot import attached_projection, write_grasp


def test_failed_snapshot_copy_drains_pending_host_writes(monkeypatch):
    from robot_pipeline import gather_snapshot as module

    operations = []

    def copy(*args):
        operations.append("copy")
        return int(len(operations) == 2)

    cuda = SimpleNamespace(cudaMemcpyAsync=copy,
                           cudaStreamSynchronize=lambda stream: operations.append("sync") or 0)
    monkeypatch.setattr(module, "_load_cudart", lambda: cuda)
    descriptor = dict(shape=(2,), dtype="float32", ptr=1234, nbytes=8)
    owner = SimpleNamespace(perception=SimpleNamespace(cuda_stream=7,
        runner=SimpleNamespace(cuda_buffers={"outputs": {"first": descriptor, "second": descriptor}})))
    with pytest.raises(RuntimeError):
        module.capture_grasp(owner, None, 100, 5)
    assert operations == ["copy", "copy", "sync"]


def test_attached_projection_ignores_disabled_and_behind_camera():
    intrinsics = dict(fx=10., fy=10., cx=5., cy=5.)
    mask = attached_projection(np.array([[0, 0, 1, .2]], np.float32),
                               np.eye(4), intrinsics, 11, 11)
    assert mask[5, 5] and not mask[0, 0]
    assert not attached_projection(np.array([[0, 0, -1, .2], [0, 0, 1, -1]], np.float32),
                                   np.eye(4), intrinsics, 11, 11).any()


def test_snapshot_writes_raw_predictions_and_overlays(tmp_path):
    arrays = dict(outputs_left_rgb=np.full((8, 8, 3), 100, np.uint8),
                  outputs_depth_m=np.ones((1, 1, 8, 8), np.float32),
                  inputs_robot_sphere=np.ones((1, 4, 4), np.float32),
                  world_from_camera=np.eye(4), world_from_tool=np.eye(4))
    mapped = dict(attachment_spheres_tool=np.array([[0, 0, 1, .1]], np.float32))
    metadata = json.dumps(dict(calibration=dict(fx=10., fy=10., cx=4., cy=4.), gather_passed=True))
    directory = write_grasp((tmp_path / 'capture', arrays, mapped, metadata, {}))
    assert (directory / 'COMPLETE.json').exists()
    assert (directory / 'attached_projection_overlay.png').exists()
    with np.load(directory / 'frame.npz') as data:
        assert data['attached_projection_post_gather'][4, 4]


def test_writer_returns_before_disk_write_and_flushes_on_close(monkeypatch):
    from robot_pipeline import gather_snapshot as module
    started, release = threading.Event(), threading.Event()
    completed = []
    monkeypatch.setattr(module, 'capture_grasp', lambda *args: 'owned CPU snapshot')
    def write(capture):
        started.set()
        assert release.wait(5)
        completed.append(capture)
    monkeypatch.setattr(module, 'write_grasp', write)
    writer = module.GraspSnapshotWriter()
    try:
        writer.capture(None, None, 100, 5)
        assert started.wait(5)
        assert not completed
    finally:
        release.set()
        writer.close()
    assert completed == ['owned CPU snapshot']
