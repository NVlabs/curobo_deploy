# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host buffer ownership and bounds around asynchronous CUDA transfers."""

import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from robot_pipeline import runtime


class Cuda:
    def __init__(self, fail_at=None):
        self.copies = []
        self.synchronized = []
        self.fail_at = fail_at
        self.on_sync = lambda: None

    def cudaMemcpyAsync(self, *args):
        self.copies.append(args)
        return 1 if len(self.copies) == self.fail_at else 0

    def cudaStreamSynchronize(self, stream):
        self.on_sync()
        self.synchronized.append(stream)
        return 0


def runner(descriptors, cuda):
    result = runtime.PerceptionRuntime.__new__(runtime.PerceptionRuntime)
    result._runtime = SimpleNamespace(
        cuda_buffers={"inputs": descriptors, "outputs": descriptors}, cuda_stream=7
    )
    result._cudart = cuda
    result._cuda_input_staging = {}
    return result


def descriptor(capacity=32):
    return dict(ptr=1234, dtype="float32", shape=(2,), nbytes=capacity)


def test_download_copies_logical_shape_instead_of_allocation_capacity():
    cuda = Cuda()
    output = runner({"x": descriptor()}, cuda).download_cuda_outputs(["x"])
    assert cuda.copies[0][2] == output["x"].nbytes == 8
    assert cuda.synchronized == [7]


def test_upload_copies_logical_shape_instead_of_allocation_capacity():
    cuda = Cuda()
    runner({"x": descriptor()}, cuda).upload_cuda_input("x", np.ones(2, np.float32))
    assert cuda.copies[0][2] == 8


@pytest.mark.parametrize("upload", [False, True])
def test_too_small_cuda_buffers_are_rejected_before_copy(upload):
    cuda = Cuda()
    target = runner({"x": descriptor(capacity=4)}, cuda)
    with pytest.raises(ValueError, match="smaller"):
        if upload:
            target.upload_cuda_input("x", np.ones(2, np.float32))
        else:
            target.download_cuda_outputs(["x"])
    assert not cuda.copies


def test_download_validates_all_names_before_submitting_copies():
    cuda = Cuda()
    with pytest.raises(KeyError):
        runner({"x": descriptor()}, cuda).download_cuda_outputs(["x", "missing"])
    assert not cuda.copies


def test_failed_download_drains_the_stream_while_all_destinations_are_alive(
    monkeypatch,
):
    original = np.empty
    allocated = []

    def allocate(*args, **kwargs):
        value = original(*args, **kwargs)
        allocated.append(weakref.ref(value))
        return value

    monkeypatch.setattr(runtime.np, "empty", allocate)
    cuda = Cuda(fail_at=2)
    cuda.on_sync = lambda: (
        all(value() is not None for value in allocated)
        or pytest.fail("A destination was released before pending CUDA copies drained")
    )
    with pytest.raises(RuntimeError):
        runner(
            {"first": descriptor(), "second": descriptor()}, cuda
        ).download_cuda_outputs()
    assert cuda.synchronized == [7]


def test_repeated_uploads_retain_each_source_until_the_stream_finishes():
    cuda = Cuda()
    target = runner({"x": descriptor()}, cuda)
    first = np.ones(2, np.float32)
    reference = weakref.ref(first)
    target.upload_cuda_input("x", first)
    del first
    target.upload_cuda_input("x", np.zeros(2, np.float32))
    assert reference() is not None
    assert len(target._cuda_input_staging["x"]) == 2
    target.download_cuda_outputs([])  # The same stream is now synchronized.
    assert reference() is None and not target._cuda_input_staging


def test_failed_upload_drains_pending_sources_before_releasing_them():
    cuda = Cuda(fail_at=2)
    target = runner({"x": descriptor()}, cuda)
    first = np.ones(2, np.float32)
    reference = weakref.ref(first)
    target.upload_cuda_input("x", first)
    del first
    cuda.on_sync = lambda: (
        reference() is not None or pytest.fail("Upload source freed too early")
    )
    with pytest.raises(RuntimeError):
        target.upload_cuda_input("x", np.zeros(2, np.float32))
    assert cuda.synchronized == [7]
    assert reference() is None and not target._cuda_input_staging
