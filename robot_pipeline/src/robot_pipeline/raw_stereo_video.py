# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sensor-resolution stereo sampling with CQ12 HEVC/NVENC storage."""
import hashlib
import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .mp4 import Mp4Writer

RECORDING_RATES = (10, 30, 60)


def yuyv_planes(data, width, height):
    """Reversible 4:2:2 -> 4:4:4 expansion, with no RGB conversion or filtering."""
    packed = np.frombuffer(data, np.uint8).reshape(height, width // 2, 4)
    y = packed[:, :, (0, 2)].reshape(height, width)
    return y, np.repeat(packed[:, :, 1], 2, axis=1), np.repeat(packed[:, :, 3], 2, axis=1)


class RawStereoVideo:
    """One toggle interval. The worker drains a bounded native camera queue.

    One side-by-side stream keeps the eyes paired even on encoder/write failure.
    Recording errors stay separate from robot operation and are visible in the UI.
    """
    encoder_options = dict(preset="P4", tuning="high_quality", profile="frext",
                           rate_control="vbr", target_quality=12, average_bit_rate=0,
                           frame_interval_p=1, enable_lookahead=False, gop_length=3,
                           chroma_format_idc=3, bit_depth=8)

    def __init__(self, deployment, directory, *, calibration_dir, fps=RECORDING_RATES[0]):
        if fps not in RECORDING_RATES:
            raise ValueError("Stereo recording rate must be 10, 30, or 60 fps")
        self.fps = fps
        self.deployment, self.directory = deployment, directory
        self.calibration_dir = calibration_dir
        self.frames = self.dropped = 0
        self.error = None
        self._stop = threading.Event()
        self._sampling_lock = threading.Lock()
        self.metadata = json.loads(deployment.raw_stereo_metadata())
        self._thread = threading.Thread(target=self._write, name="stereo720-nvenc", daemon=True)
        try:
            self._thread.start()
        except Exception:
            deployment.set_raw_stereo_recording(False)
            raise

    def stop(self):
        with self._sampling_lock:
            self._stop.set()
            self.deployment.set_raw_stereo_recording(False)

    def join(self):
        self._thread.join()

    def _freeze_calibration(self):
        files = []
        rectification = self.metadata.get("rectification")
        if rectification:
            files.append((self.directory / "rectification.bin", Path(rectification)))
        # Keep factory distortion/intrinsics for full-resolution rectification offline.
        serial = self.metadata["camera_identity"]
        factory = self.calibration_dir / f"SN{serial}.conf"
        if factory.exists():
            files.append((self.directory / factory.name, factory))
        self.metadata["calibration_files"] = []
        for target, source in files:
            shutil.copyfile(source, target)
            self.metadata["calibration_files"].append(dict(file=target.name,
                bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        self.metadata["factory_calibration_saved"] = factory.exists()

    def _write(self):
        output = encoder = None
        started = time.monotonic_ns()
        first_ns = last_pts = None
        size = None
        try:
            from robot_viz._video import HevcEncoder
            self.directory.mkdir(parents=True, exist_ok=False)
            self._freeze_calibration()
            size = tuple(self.metadata["stereo_size"])
            if size[0] <= 0 or size[0] % 4 or size[1] <= 0:
                raise ValueError(f"Invalid side-by-side YUYV stereo size: {size}")
            encoder = HevcEncoder(*size, self.fps)
            output = Mp4Writer(self.directory / "stereo.mp4", *size, hevc=True, fps=self.fps)
            # Initialize NVENC before sampling so startup cannot fill the queue.
            with self._sampling_lock:
                if not self._stop.is_set():
                    self.deployment.set_raw_stereo_recording(True, self.fps)
            with (self.directory / "frames.jsonl").open("w") as index:
                while True:
                    record = self.deployment.take_raw_stereo()
                    if record is None:
                        if self._stop.is_set():
                            break
                        self._stop.wait(.01)
                        continue
                    data = record.pop("yuyv")
                    width, height = record["width"], record["height"]
                    if first_ns is None:
                        first_ns = record["usb_read_monotonic_ns"]
                    if size != (width, height):
                        raise ValueError("Camera dimensions changed during recording")
                    pts = round((record["usb_read_monotonic_ns"] - first_ns) / 1_000)
                    if last_pts is not None and pts <= last_pts:
                        raise ValueError("Non-monotonic stereo recording timestamps")
                    planes = b"".join(plane.tobytes() for plane in yuyv_planes(data, width, height))
                    encoded, keyframe = encoder.encode(planes, pts)
                    if not encoded:
                        raise RuntimeError("NVENC zero-delay contract failed: no packet")
                    output.write(encoded, pts, keyframe)
                    record.update(video_frame=self.frames, video_pts_us=pts)
                    index.write(json.dumps(record) + "\n")
                    index.flush()
                    last_pts = pts
                    self.frames += 1
                    self.dropped = record["queue_dropped_total"]
        except Exception as error:
            self.error = str(error)
        finally:
            self.deployment.set_raw_stereo_recording(False)
            self.dropped = self.deployment.raw_stereo_dropped()
            if output is not None:
                try:
                    output.close()
                except Exception as error:
                    self.error = self.error or str(error)
            if encoder is not None:
                try:
                    encoder.close()
                except Exception as error:
                    self.error = self.error or str(error)
            self.metadata.update(schema="robot_deploy.raw_stereo/3", file="stereo.mp4", codec="hevc_nvenc",
                lossless=False, encoder_options=dict(self.encoder_options), bit_rate=0,
                pixel_format="yuv444p", fps_limit=self.fps, stereo_size=size,
                eye_size=[size[0] // 2, size[1]] if size else None,
                layout="left eye then right eye, unrectified",
                input_format="YUYV422; U/V repeated in pairs, no color conversion or filtering",
                frames=self.frames, queue_dropped=self.dropped, error=self.error,
                started_monotonic_ns=started, stopped_monotonic_ns=time.monotonic_ns(),
                timing="Variable PTS from USB read monotonic time; driver timestamps/sequences in frames.jsonl. No duplicated frames. Driver timestamps are not verified exposure times.",
                depth_labels=None)
            try:
                (self.directory / "session.json").write_text(json.dumps(self.metadata, indent=2) + "\n")
            except OSError as error:
                self.error = self.error or str(error)
