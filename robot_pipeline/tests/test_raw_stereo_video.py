# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate stereo data and encoder startup/shutdown without a camera or NVENC."""
import hashlib
import json
import sys
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest
from robot_pipeline.raw_stereo_video import RawStereoVideo, yuyv_planes


def test_lossless_yuyv_expansion():
    source = np.random.default_rng(11).integers(0, 256, (720, 1280, 4), dtype=np.uint8)
    y, u, v = yuyv_planes(source.tobytes(), 2560, 720)
    restored = np.stack((y[:, ::2], u[:, ::2], y[:, 1::2], v[:, ::2]), axis=-1)
    np.testing.assert_array_equal(restored, source)
    np.testing.assert_array_equal(u[:, ::2], u[:, 1::2])
    np.testing.assert_array_equal(v[:, ::2], v[:, 1::2])


def owner_fixture(events, enabled=None):
    def capture(value, fps=None):
        events.append((value, fps) if value else value)
        if value and enabled is not None:
            enabled.set()
    return NS(
        raw_stereo_metadata=lambda: json.dumps(dict(camera_identity="123", stereo_size=[2560, 720])),
        set_raw_stereo_recording=capture,
        take_raw_stereo=lambda: None,
        raw_stereo_dropped=lambda: 2,
    )


def fake_encoder(monkeypatch, open_codec):
    def encoder(*args):
        open_codec()
        return NS(close=lambda: None)
    monkeypatch.setitem(sys.modules, "robot_viz._video", NS(HevcEncoder=encoder))


def test_encoder_failure_never_enables_capture_and_is_reported(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RuntimeError("NVENC unavailable")
    monkeypatch.setitem(sys.modules, "robot_viz._video", NS(HevcEncoder=unavailable))
    events = []
    recorder = RawStereoVideo(owner_fixture(events), tmp_path / "clip", calibration_dir=tmp_path)
    recorder.join()
    assert events == [False]
    assert recorder.error == "NVENC unavailable" and recorder.frames == 0


@pytest.mark.parametrize("stop_during_initialization", [False, True])
@pytest.mark.parametrize("fps", [10, 30, 60])
def test_encoder_ready_before_sampling_and_stop_cannot_reenable_it(
    tmp_path, monkeypatch, stop_during_initialization, fps
):
    entered, proceed, enabled = threading.Event(), threading.Event(), threading.Event()
    events = []
    def open_codec():
        entered.set()
        assert proceed.wait(2)
        events.append("codec_ready")
    fake_encoder(monkeypatch, open_codec)
    calibration = tmp_path / "SN123.conf"
    calibration.write_bytes(b"factory calibration")
    recorder = RawStereoVideo(owner_fixture(events, enabled), tmp_path / "clip", calibration_dir=tmp_path, fps=fps)
    try:
        assert entered.wait(2) and events == []
        if stop_during_initialization:
            recorder.stop()
        proceed.set()
        if not stop_during_initialization:
            assert enabled.wait(2)
            assert events[:2] == ["codec_ready", (True, fps)]
    finally:
        recorder.stop()
        proceed.set()
        recorder.join()
    assert recorder.error is None
    if stop_during_initialization:
        assert all(not isinstance(event, tuple) for event in events)
    meta = json.loads((tmp_path / "clip/session.json").read_text())
    assert meta["eye_size"] == [1280, 720] and meta["fps_limit"] == fps
    assert meta["queue_dropped"] == 2 and meta["frames"] == 0
    assert meta["calibration_files"][0]["sha256"] == hashlib.sha256(calibration.read_bytes()).hexdigest()
