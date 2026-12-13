# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from robot_pipeline.run_video import AutoVideo, RunVideo


def test_lifecycle_and_queue_backpressure(tmp_path, monkeypatch):
    monkeypatch.setattr(RunVideo, "_write", lambda self: self._stop.wait())
    video = AutoVideo()
    calls = []
    viewer = SimpleNamespace(framebuffer_width=640, framebuffer_height=480,
        capture_h264=lambda *args: (calls.append(args) or b"encoded", len(calls), True))
    video.begin(tmp_path / "one")
    first = video.active
    video.begin(tmp_path / "ignored")
    assert video.active is first
    for _ in range(20):
        first._next_ns = 0
        video.capture(viewer)
    assert first.frames == 16 and first.dropped == 4
    assert calls[0] == (30, 8_000_000, True)
    assert all(not call[2] for call in calls[1:])
    video.end("stop")
    first.join()
    video.begin(tmp_path / "two")
    video.capture(viewer)
    assert calls[-1][2]  # Each MP4 starts with its own IDR.
    video.close()


def test_encoding_failure_and_resize_do_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(RunVideo, "_write", lambda self: self._stop.wait())
    viewer = SimpleNamespace(framebuffer_width=640, framebuffer_height=480,
        capture_h264=lambda *args: (b"encoded", 1, True))
    video = RunVideo(tmp_path)
    video.capture(viewer)
    viewer.framebuffer_width = 800
    video._next_ns = 0
    video.capture(viewer)
    video.join()
    assert "resized" in video.error
    assert video.frames == 1
    def fail(*args):
        raise RuntimeError("encoder unavailable")
    viewer.capture_h264 = fail
    video = RunVideo(tmp_path)
    video.capture(viewer)
    video.join()
    assert video.error == "encoder unavailable"
