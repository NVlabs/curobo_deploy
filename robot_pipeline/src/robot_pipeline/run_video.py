# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVENC viewer capture with bounded, asynchronous MP4 packet muxing."""
import json
import queue
import threading
import time

from .mp4 import Mp4Writer


def capture_auto_video(manipulation, viewer):
    from .viewer_settings import save
    save(viewer)
    task = manipulation.task
    log = getattr(task, "research", None)
    video = getattr(log, "video", None)
    if video is None:
        return
    video.capture(viewer)
    active = video.active
    status = (f"VIDEO ERROR: {video.error}" if video.error else
              f"Recording {log.run_id}/viewer.mp4 | {active.frames} frames" if active else
              "Ready: records each Auto Start")
    viewer.set_ui_text("task_video_status", status)


class RunVideo:
    """One Auto Start; only compressed H.264 bytes leave the native encoder."""

    def __init__(self, directory, *, fps=30, bitrate=8_000_000):
        self.directory = directory
        self.fps, self.bitrate = fps, bitrate
        self.started_ns = time.monotonic_ns()
        self.stopped_ns = None
        self.error = None
        self.frames = self.dropped = self.bytes = 0
        self.encode_ms = 0.
        self._next_ns = self.started_ns
        self._size = None
        self._need_keyframe = True
        self._queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._write, name="auto-video", daemon=True)
        self._thread.start()

    def capture(self, viewer):
        now = time.monotonic_ns()
        if self._stop.is_set() or self.error or now < self._next_ns:
            return
        interval = 1_000_000_000 // self.fps
        self._next_ns += ((now-self._next_ns)//interval + 1)*interval
        if self._queue.full():
            self.dropped += 1
            self._need_keyframe = True  # A shared browser encoder may still advance.
            return
        try:
            size = (viewer.framebuffer_width, viewer.framebuffer_height)
            if self._size is not None and size != self._size:
                raise RuntimeError("Viewer resized during recording; ending this video")
            self._size = size
            started = time.perf_counter_ns()
            data, timestamp_us, keyframe = viewer.capture_h264(
                self.fps, self.bitrate, self._need_keyframe)
            self.encode_ms += (time.perf_counter_ns()-started)/1e6
            if not data or (self._need_keyframe and not keyframe):
                raise RuntimeError("NVENC did not provide an initial keyframe")
            self._need_keyframe = False
            self._queue.put_nowait((data, int(timestamp_us), bool(keyframe)))
            self.frames += 1
        except Exception as error:
            self.error = str(error)
            self.stop("capture_error")

    def stop(self, reason):
        if not self._stop.is_set():
            self.reason = reason
            self.stopped_ns = time.monotonic_ns()
            self._stop.set()

    def join(self, timeout=5):
        self._thread.join(timeout)

    def _write(self):
        output = None
        written = 0
        first_us = last_us = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    data, timestamp_us, keyframe = self._queue.get(timeout=.05)
                except queue.Empty:
                    continue
                if output is None:
                    output = Mp4Writer(self.directory / "viewer.mp4", *self._size, fps=self.fps)
                    first_us = timestamp_us
                if last_us is not None and timestamp_us <= last_us:
                    raise RuntimeError("Non-monotonic NVENC timestamps")
                output.write(data, timestamp_us, keyframe)
                written += 1
                self.bytes += len(data)
                last_us = timestamp_us
        except Exception as error:
            self.error = str(error)
            self.stop("writer_error")
            print(f"Auto video failed: {self.directory}: {error}", flush=True)
        finally:
            try:
                if output is not None:
                    output.close()
            except Exception as error:
                self.error = str(error)
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                (self.directory / "video.json").write_text(json.dumps(dict(
                    file="viewer.mp4" if written else None, codec="h264_nvenc",
                    fps_limit=self.fps, bitrate_bps=self.bitrate, size=self._size,
                    started_monotonic_ns=self.started_ns, stopped_monotonic_ns=self.stopped_ns,
                    first_encoder_timestamp_us=first_us, last_encoder_timestamp_us=last_us,
                    reason=getattr(self, "reason", "writer_error"), error=self.error,
                    encoded_frames=self.frames, written_frames=written, dropped_frames=self.dropped,
                    encoded_bytes=self.bytes, encode_total_ms=self.encode_ms,
                    timing="Variable timestamps preserve viewer stalls; no duplicated frames",
                ), indent=2)+"\n")
            except OSError as error:
                self.error = str(error)


class AutoVideo:
    """Lifecycle adapter; never let recording failures stop the robot task."""
    def __init__(self):
        self.active = None
        self.finished = []
        self.error = None

    def begin(self, directory):
        if self.active is not None:
            return
        self.finished = [video for video in self.finished if video._thread.is_alive()]
        self.error = None
        if len(self.finished) >= 2:
            self.error = "Previous recordings still flushing; video skipped"
            return
        try:
            self.active = RunVideo(directory)
        except Exception as error:
            self.error = str(error)

    def capture(self, viewer):
        if self.active is not None:
            self.active.capture(viewer)
            self.error = self.active.error

    def end(self, reason):
        if self.active is not None:
            self.active.stop(reason)
            self.finished.append(self.active)
            self.active = None

    def close(self):
        self.end("viewer_closed")
        deadline = time.monotonic()+5
        for video in self.finished:
            video.join(max(0., deadline-time.monotonic()))
