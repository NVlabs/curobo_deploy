# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in camera test for UI updates racing native capture; no controller IPC."""
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_CAMERA") != "1", reason="requires a free ZED camera")
def test_ui_updates_do_not_deadlock_capture():
    # A GIL deadlock prevents even Python timeout threads from running. Bound
    # the whole worker with a parent process, which can still terminate it.
    subprocess.run([sys.executable, str(Path(__file__)), "--exercise"], check=True, timeout=30)


def exercise():
    import json
    import threading
    import time

    from robot_pipeline._native_runtime import NativeRuntime

    # Explicit target bundle avoids machine-specific camera discovery/defaults.
    bundle = Path(os.environ["ROBOT_PIPELINE_TEST_CAMERA_BUNDLE"]).resolve()
    manifest = json.loads((bundle / "deployment.json").read_text())
    camera, assets = manifest["cameras"][0], manifest["assets"]
    rectification = str(bundle / camera["rectification"])
    runtime = NativeRuntime(str(bundle / assets["perception"]),
                            str(bundle / assets["robot"]), rectification, True)
    runtime.open_camera(camera["device"], rectification, camera.get("fps", 60))
    done = threading.Event()
    errors, frames = [], []

    def capture():
        try:
            for _ in range(120):
                frames.append(runtime.capture()["capture_sequence"])
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    worker = threading.Thread(target=capture, daemon=True)
    worker.start()
    updates = 0
    try:
        while not done.is_set():
            runtime.set_robot_mask_dilation(updates % 3)
            runtime.set_detection_regions([(updates % 2, 0., 0., 1., 0., 1., 1., 0., 1.)])
            updates += 1
            time.sleep(.001)
        worker.join()
        assert not errors, errors
        assert len(frames) == 120 and updates > 10, (len(frames), updates)
    finally:
        runtime.close_camera()


if __name__ == "__main__":
    exercise()
