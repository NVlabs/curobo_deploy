# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline thread ownership, cancellation and asynchronous I/O qualification."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
run = args.output
run.mkdir(parents=True, exist_ok=True)
os.environ["ROBOT_PIPELINE_STATE_DIR"] = str(run / "viewer_state")
from robot_pipeline._deployment import Deployment, ExecutionMode

assert not Path("/run/user/1001/yam-calibration.sock").exists()


def threads():
    return sorted(p.read_text().strip() for p in Path("/proc/self/task").glob("*/comm"))


def wait(test, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = d.status()
        if state.error:
            raise RuntimeError(state.error)
        if test(state):
            return state
        time.sleep(0.001)
    raise TimeoutError(str(d.status().phase))


report = {"physical_execution": False, "bundle": str(args.bundle)}
d = Deployment(Path(str(args.bundle)), ExecutionMode.Preview)
try:
    s = wait(lambda s: s.ready and s.frame >= 60)
    report["threads"] = threads()
    report["loaded_libraries"] = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(
                x in line
                for x in [
                    "librobot_deploy",
                    "libneural_perception",
                    "libscenefields_mapper",
                    "libgraspgenx",
                ]
            )
        }
    )
    assert not any(
        "/robot_deploy/" in x or "/neural_perception/" in x
        for x in report["loaded_libraries"]
    )
    object_id = next(x.id for x in s.objects if x.class_id == 0)
    attempts = []
    for attempt in range(20):
        start = time.monotonic()
        token = d.prepare_pick(object_id)
        samples = []
        while time.monotonic() - start < 30:
            s = d.status()
            if s.planning_active:
                samples.append(
                    (s.frame, s.scene_generation, s.planning_scene_generation)
                )
            if s.error or s.pending_plan == token:
                break
            time.sleep(0.001)
        attempt_result = {
            "token": int(token),
            "seconds": time.monotonic() - start,
            "samples": samples,
            "error": s.error,
        }
        attempts.append(attempt_result)
        if not s.error:
            assert s.pending_plan == token
            break
        # A recorded scene need not admit every sampled grasp. Preserve each
        # rejection and retry a fresh snapshot; kernel/transport errors still fail.
        if not s.error.startswith("No feasible retimed grasp:"):
            raise RuntimeError(s.error)
    else:
        raise RuntimeError("No feasible recorded pick in 20 fresh-snapshot attempts")
    assert len(samples) > 1 and samples[-1][0] > samples[0][0], samples
    assert samples[-1][1] > samples[0][1], samples
    assert len({x[2] for x in samples}) == 1
    report["plan"] = {
        **attempt_result,
        "attempts": attempts,
        "frame_progress_while_planning": samples[-1][0] - samples[0][0],
    }
    before = s
    s = wait(lambda s: s.frame > before.frame + 30)
    assert s.pending_plan == token and s.scene_generation > before.scene_generation
    report["prepared_frame_progress"] = int(s.frame - before.frame)
    d.clear_plan()
    wait(lambda s: not s.pending_plan and s.phase == "observing")
    token = d.prepare_pick(object_id)
    wait(lambda s: s.planning_active)
    started = time.perf_counter()
    d.stop()
    stop_ms = (time.perf_counter() - started) * 1000
    assert stop_ms < 10, stop_ms
    s = wait(lambda s: not s.planning_active)
    assert not s.pending_plan
    report["stop_ms"] = stop_ms
    target = run / "async_settings.json"
    d.save_settings(target, json.dumps({"test": "async_io"}))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not target.exists():
        time.sleep(0.001)
    assert json.loads(target.read_text()) == {"test": "async_io"}
    d.capture_stereo()
    s = wait(lambda s: bool(s.last_stereo_capture))
    complete = Path(s.last_stereo_capture) / "COMPLETE.json"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not complete.exists():
        time.sleep(0.01)
    metadata = json.loads(complete.read_text())
    assert len(metadata["arrays"]) == 4
    report["stereo"] = s.last_stereo_capture
    report["result"] = "passed"
finally:
    d.stop()
    d = None
    gc.collect()
    report["threads_after_shutdown"] = threads()
    assert not any(x.startswith("native-") for x in report["threads_after_shutdown"])
    report["controller_socket_exists"] = Path(
        "/run/user/1001/yam-calibration.sock"
    ).exists()
    (run / "replay_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
