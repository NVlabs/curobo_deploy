# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation regression: replay and private fake controller, no hardware commands."""

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planning_retry_qualification import (
    DriftingController,
    events,
    stop_and_check,
    wait,
)
from robot_pipeline._deployment import Deployment, ExecutionMode

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bundle", required=True, type=Path)
parser.add_argument("--live-bundle", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
replay, live = args.bundle, args.live_bundle
report = {}
d = Deployment(replay, ExecutionMode.Preview)
try:
    s = wait(d, lambda s: s.ready and s.frame >= 10)
    settings = s.planning
    settings.minimum_attachment_points = 1
    settings.grasp_score = 1.0
    d.set_planning(settings)
    wait(
        d,
        lambda s: (
            s.phase == "observing"
            and s.planning.minimum_attachment_points == 1
            and s.planning.grasp_score == 1.0
        ),
    )
    for i in range(24):
        s = d.status()
        obj = next(o.id for o in s.objects if o.class_id == 0)
        d.prepare_pick(obj)
        time.sleep((i % 4) * 0.001)
        d.stop()
        s = wait(d, lambda s: not s.planning_active and not s.active)
        before = s.frame
        s = wait(d, lambda s, before=before: s.frame >= before + 2)
        settings = s.planning
        settings.minimum_attachment_points = 1
        settings.candidates = 99 if s.planning.candidates == 100 else 100
        d.set_planning(settings)
        s = wait(
            d,
            lambda s, candidates=settings.candidates: (
                s.phase == "observing" and s.planning.candidates == candidates
            ),
        )
        view = s.view
        view.mode = (i % 2) * 5
        d.set_view(view)
        wait(d, lambda s, mode=view.mode: s.view.mode == mode)
    report["replay"] = {
        "cancel_reconfigure_cycles": 24,
        "minimum_attachment_points": s.planning.minimum_attachment_points,
        "record": s.run_record,
    }
finally:
    d = None
    gc.collect()
fixture = out / "fake_bundle"
shutil.copytree(
    live,
    fixture,
    copy_function=os.link,
    ignore=lambda p, n: [x for x in n if x in ("records", "deployment.json")],
)
controller = DriftingController(
    Path("/tmp") / ("cancellation-" + str(os.getpid()) + ".sock"),
    [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -0.045],
)
manifest = json.loads((live / "deployment.json").read_text())
manifest["controller_socket"] = str(controller.path)
(fixture / "deployment.json").write_text(json.dumps(manifest))
d = None
try:
    d = Deployment(fixture, ExecutionMode.Execute)
    s = wait(d, lambda s: s.ready and s.frame >= 15)
    settings = s.planning
    settings.minimum_attachment_points = 1
    settings.grasp_score = 1.0
    d.set_planning(settings)
    wait(
        d,
        lambda s: (
            s.phase == "observing"
            and s.planning.minimum_attachment_points == 1
            and s.planning.grasp_score == 1.0
        ),
    )
    cycles = []
    for i in range(5):
        before = len(
            [e for e in events(s.run_record) if e.get("event") == "planning_attempt"]
        )
        d.start_auto()
        s = wait(
            d,
            lambda s, before=before: (
                len(
                    [
                        e
                        for e in events(s.run_record)
                        if e.get("event") == "planning_attempt"
                    ]
                )
                > before
            ),
        )
        cycles.append(stop_and_check(d))
        s = d.status()
        settings = s.planning
        settings.minimum_attachment_points = 1
        before_frame = s.frame
        d.set_planning(settings)
        s = wait(
            d,
            lambda s, before_frame=before_frame: (
                s.phase == "observing" and s.frame >= before_frame + 2
            ),
        )
    assert not controller.errors, controller.errors
    report["fake_controller"] = {
        "auto_restart_cycles": 5,
        "cycles": cycles,
        "physical_commands": 0,
        "socket": str(controller.path),
        "record": s.run_record,
    }
finally:
    d = None
    gc.collect()
    controller.close()
    controller.path.unlink(missing_ok=True)
report["result"] = "passed"
(out / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
