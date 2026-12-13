# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-view HD720 rectification, camera rays and metric-depth invariance."""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('cv2')
path = Path(__file__).resolve().parents[1] / 'tools/calibration/export_zed_native_maps.py'
spec = importlib.util.spec_from_file_location('zed_map_export', path)
exporter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exporter
spec.loader.exec_module(exporter)


def test_resize_preserves_full_view_rays_and_stereo_depth():
    left = np.array([[700., 0, 639.5, 0], [0, 700., 359.5, 0], [0, 0, 1., 0]])
    right = left.copy(); right[0, 3] = -700 * .063
    a, b = (exporter._resize_projection(p, (1280, 720)) for p in (left, right))
    scale = np.array([1280 / 1280, 720 / 720])
    for point in (np.array([.2, -.1, 1.5, 1.]), np.array([-.9, .5, 2., 1.])):
        before, after, other = left @ point, a @ point, b @ point
        uv = after[:2] / after[2]
        np.testing.assert_allclose(uv, (before[:2] / before[2] + .5) * scale - .5)
        disparity = uv[0] - other[0] / other[2]
        assert a[0, 0] * .063 / disparity == pytest.approx(point[2])
        np.testing.assert_allclose((uv - a[:2, 2]) / np.diag(a[:2, :2]), point[:2] / point[2])
    assert a[0, 0] == pytest.approx(700 * 1280 / 1280)
    assert a[1, 1] == pytest.approx(700 * 720 / 720)
    assert a[0, 2] == pytest.approx(639.5) and a[1, 2] == pytest.approx(359.5)


def test_validity_excludes_other_eye_and_nonfinite_samples():
    x = np.array([0, 1279, 1280, -1, np.nan, 100], dtype=np.float32)
    y = np.array([0, 719, 0, 0, 0, 720], dtype=np.float32)
    np.testing.assert_array_equal(exporter._valid_map(x, y, (1280, 720)),
                                  [True, True, False, False, False, False])


@pytest.mark.parametrize('fisheye', [False, True])
def test_export_records_hd720_source_and_resized_intrinsics(tmp_path, fisheye):
    distortion = 'k1=-0.02\nk2=0.001\nk3=0\n' + ('k4=0\n' if fisheye else 'p1=0\np2=0\n')
    camera = 'fx=700\nfy=700\ncx=639.5\ncy=359.5\n' + distortion
    config = tmp_path / 'SN123.conf'
    config.write_text('[LEFT_CAM_HD]\n' + camera + '[RIGHT_CAM_HD]\n' + camera
                      + '[STEREO]\nRX_HD=0.01\nCV_HD=0\nRZ_HD=0\nBaseline=63\n')
    output = tmp_path / 'map.bin'
    exporter.export_maps(config, output, 'hd720')
    with output.open('rb') as f:
        magic, version, w, h, sw, sh, fx, fy, cx, cy, baseline = struct.unpack('<8sIIIII5d', f.read(68))
        maps = np.fromfile(f, dtype='<f4').reshape(2, h, w, 2)
    metadata = json.loads(output.with_suffix('.json').read_text())
    assert magic == exporter.MAGIC and version == 1
    assert (w, h, sw, sh) == (1280, 720, 1280, 720)
    assert baseline == pytest.approx(.063) and np.isfinite(maps).all()
    before = np.array(metadata['rectified_intrinsics'])
    np.testing.assert_allclose(np.diag([fx, fy]), np.diag(before[:2, :2])[:, None] * np.diag([1280/1280,720/720]))
    np.testing.assert_allclose([cx, cy], (before[:2, 2] + .5) * [1280/1280,720/720] - .5)
    valid = exporter._valid_map(maps[0,...,0],maps[0,...,1],(sw,sh)) & exporter._valid_map(maps[1,...,0],maps[1,...,1],(sw,sh))
    assert metadata['invalid_output_pixels'] == int((~valid).sum())
    assert metadata['capture_fps'] == 60 and metadata['image_transform'] == 'rectify_hd720_full_view'
