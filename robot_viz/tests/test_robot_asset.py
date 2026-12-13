# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate VIZROB2 assets before loading cuRobo or allocating GPU buffers."""

import struct

import pytest

native = pytest.importorskip("_viz_contract_test")


def write_asset(path, *, runtime="robot_curobo", vertex_count=3, triangle=2,
                vertex_link=0, vertex=1.0):
    def string(value):
        encoded = value.encode()
        return struct.pack("<I", len(encoded)) + encoded

    data = (b"VIZROB2\0" + struct.pack("<4I", 2, vertex_count, 1, 1)
            + string(runtime) + string("arm")
            + struct.pack("<9f", 0, 0, 0, vertex, 0, 0, 0, 1, 0)
            + struct.pack("<3I", 0, 1, triangle)
            + struct.pack("<3I", vertex_link, 0, 0) + bytes([255] * 12))
    path.write_bytes(data)


def test_reads_existing_gpu_visual_asset(tmp_path):
    path = tmp_path / "robot.vizrobot"
    write_asset(path)
    assert native.asset(str(path)) == ("robot_curobo", ["arm"], 3, 1)


@pytest.mark.parametrize("runtime", ["../other", "/absolute", ".", "..", "bad\0name", ""])
def test_rejects_invalid_runtime_sibling(tmp_path, runtime):
    path = tmp_path / "robot.vizrobot"
    write_asset(path, runtime=runtime)
    with pytest.raises(RuntimeError):
        native.asset(str(path))


@pytest.mark.parametrize("options", [dict(vertex_count=0), dict(vertex_count=2**32-1),
    dict(triangle=3), dict(vertex_link=1), dict(vertex=float("nan"))])
def test_rejects_invalid_geometry_before_device_use(tmp_path, options):
    path = tmp_path / "robot.vizrobot"
    write_asset(path, **options)
    with pytest.raises(RuntimeError):
        native.asset(str(path))


@pytest.mark.parametrize("corruption", ["truncated", "trailing", "cpu_format"])
def test_rejects_invalid_asset_format(tmp_path, corruption):
    path = tmp_path / "robot.vizrobot"
    write_asset(path)
    data = path.read_bytes()
    data = data[:-1] if corruption == "truncated" else data + b"x" if corruption == "trailing" else b"VIZROB3\0" + data[8:]
    path.write_bytes(data)
    with pytest.raises(RuntimeError):
        native.asset(str(path))
