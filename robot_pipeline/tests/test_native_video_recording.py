# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native NVENC + stereo recorder + MP4 round trip, without cameras/CAN.

Demux each fragment independently and compare every compressed access unit to
NVENC output. Pixel-decoder qualification is separate from this container test.
"""
import builtins
import importlib
import json
import os
import re
import struct
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
from robot_pipeline.raw_stereo_video import RawStereoVideo

pytestmark = pytest.mark.skipif(os.environ.get("ROBOT_TEST_NVENC") != "1",
                              reason="set ROBOT_TEST_NVENC=1 with the native _video binding and NVENC GPU")


def atoms(data):
    while data:
        assert len(data) >= 8
        size, kind = struct.unpack_from(">I4s", data)
        assert 8 <= size <= len(data)
        yield kind, data[8:size]
        data = data[size:]


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_native_hevc_recording_preserves_access_units_timestamps_and_yuv444(tmp_path, monkeypatch, fps):
    native = importlib.import_module("robot_viz._video")
    real_encoder = native.HevcEncoder
    encoded = []

    class ObservedEncoder:
        # Observe actual native output, with no mock encoding or codec fallback.
        def __init__(self, *args):
            self.encoder = real_encoder(*args)

        def encode(self, planes, pts):
            result = self.encoder.encode(planes, pts)
            encoded.append((bytes(result[0]), pts, bool(result[1])))
            return result

        def close(self):
            self.encoder.close()

    monkeypatch.setattr(native, "HevcEncoder", ObservedEncoder)
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name.split(".")[0] in ("av", "gi"):
            raise AssertionError("Recording imported a removed dependency: " + name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    width, height = 2560, 720
    packed = np.empty((height, width // 2, 4), np.uint8)
    packed[:] = [60, 90, 70, 170]
    packed[:, width // 4:] = [180, 150, 190, 80]
    timestamps = [0, 100000, 450000, 550000, 650000, 1200000]
    records = deque(dict(yuyv=packed.tobytes(), width=width, height=height, sequence=i,
                         usb_read_monotonic_ns=10**12 + pts * 1000, queue_dropped_total=2)
                    for i, pts in enumerate(timestamps))
    events, drained = [], threading.Event()

    def take():
        if records:
            return records.popleft()
        drained.set()
        return None

    owner = SimpleNamespace(
        raw_stereo_metadata=lambda: json.dumps(dict(camera_identity="synthetic", stereo_size=[width, height])),
        set_raw_stereo_recording=lambda enabled, rate=None: events.append((enabled, rate)),
        take_raw_stereo=take, raw_stereo_dropped=lambda: 2)
    directory = tmp_path / "stereo"
    recorder = RawStereoVideo(owner, directory, calibration_dir=tmp_path, fps=fps)
    try:
        deadline = time.monotonic() + 10
        while not drained.wait(.01) and recorder.error is None and time.monotonic() < deadline:
            pass
    finally:
        recorder.stop()
        recorder._thread.join(timeout=10)
    assert not recorder._thread.is_alive(), "Native recording did not shut down"
    assert recorder.error is None, recorder.error
    assert drained.is_set() and events[0] == (True, fps) and events[-1] == (False, None)
    session = json.loads((directory / "session.json").read_text())
    index = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert session["schema"] == "robot_deploy.raw_stereo/3" and session["fps_limit"] == fps
    assert session["frames"] == len(timestamps) and session["queue_dropped"] == 2
    assert session["stereo_size"] == [width, height] and session["pixel_format"] == "yuv444p"
    assert [record["video_pts_us"] for record in index] == timestamps
    assert len(encoded) == len(timestamps)
    assert [key for _, _, key in encoded] == [True, False, False, True, False, False]

    chunks = list(atoms((directory / "stereo.mp4").read_bytes()))
    moov = next(body for kind, body in chunks if kind == b"moov")
    # Read hvcC's fixed configuration fields, independent of the writer's parser.
    offset = moov.index(b"hvcC")
    config = moov[offset + 4:]
    assert config[0] == 1 and config[16] & 3 == 3  # YUV444
    assert config[17] & 7 == config[18] & 7 == 0  # 8-bit luma/chroma
    packets, pts, durations = [], [], []
    for kind, body in chunks:
        if kind == b"moof":
            traf = next(value for key, value in atoms(body) if key == b"traf")
            for key, value in atoms(traf):
                if key == b"tfdt":
                    pts.append(struct.unpack_from(">Q", value, 4)[0])
                elif key == b"trun":
                    count, _, duration, size, _ = struct.unpack_from(">5I", value, 4)
                    assert count == 1 and size > 0
                    durations.append(duration)
        elif kind == b"mdat":
            units = []
            while body:
                size, = struct.unpack_from(">I", body)
                assert 0 < size <= len(body) - 4
                units.append(body[4:4 + size])
                body = body[4 + size:]
            packets.append(units)
    assert pts == timestamps
    assert durations == [100000, 350000, 100000, 100000, 550000, int(round(1_000_000 / fps))]
    assert len(packets) == len(encoded)
    for muxed, (annex_b, _, _) in zip(packets, encoded):
        units = [nal.rstrip(b"\0") for nal in re.split(b"\x00\x00\x00?\x01", annex_b)[1:]]
        expected = [nal for nal in units if nal and (nal[0] >> 1) & 63 not in (32, 33, 34, 35, 38)]
        assert muxed == expected
