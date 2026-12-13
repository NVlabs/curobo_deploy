# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


import pytest
from robot_pipeline.runtime import CudaBufferView


def test_cuda_buffer_view_slices_rows_without_copying():
    owner = object()
    view = CudaBufferView(
        {
            "ptr": 1000,
            "shape": (3, 7),
            "dtype": "float32",
            "nbytes": 3 * 7 * 4,
        },
        77,
        owner,
    )

    row = view.row(2)

    assert row.owner is owner
    assert row.__cuda_array_interface__["shape"] == (7,)
    assert row.__cuda_array_interface__["data"] == (1000 + 2 * 7 * 4, False)
    assert row.__cuda_array_interface__["stream"] == 77
    with pytest.raises(IndexError):
        view.row(3)


def test_cuda_buffer_view_preserves_readonly_and_checks_capacity():
    readonly = CudaBufferView(
        {
            "ptr": 1000,
            "shape": (2,),
            "dtype": "float32",
            "nbytes": 8,
            "readonly": True,
        },
        77,
        object(),
    )
    assert readonly.__cuda_array_interface__["data"] == (1000, True)
    assert readonly.view((1,)).__cuda_array_interface__["data"] == (1000, True)

    with pytest.raises(ValueError, match="smaller than its shape"):
        CudaBufferView(
            {"ptr": 1000, "shape": (2,), "dtype": "float32", "nbytes": 4},
            77,
            object(),
        )


def test_cuda_subview_keeps_prediction_lease_after_parent_is_deleted():
    import gc
    import weakref

    class Lease:
        pass

    lease = Lease()
    reference = weakref.ref(lease)
    descriptor = dict(ptr=1000, shape=(2, 3), dtype="float32", nbytes=24, owner=lease)
    view = CudaBufferView(descriptor, 77, object())
    row = view.row(1)
    del descriptor, view, lease
    gc.collect()
    assert reference() is not None
    del row
    gc.collect()
    assert reference() is None
