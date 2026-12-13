# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live-camera settings qualification with a private fake robot controller."""

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

from planning_retry_qualification import DriftingController, stop_and_check, wait


def main():
    from robot_pipeline._deployment import Deployment, ExecutionMode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixture = args.output / "fake_bundle"
    shutil.copytree(
        args.bundle,
        fixture,
        copy_function=os.link,
        ignore=lambda p, names: [
            n for n in names if n in ("records", "deployment.json")
        ],
    )
    fake = DriftingController(
        Path("/tmp") / f"live-controls-{os.getpid()}.sock",
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -0.045],
    )
    manifest = json.loads((args.bundle / "deployment.json").read_text())
    manifest["controller_socket"] = str(fake.path)
    (fixture / "deployment.json").write_text(json.dumps(manifest))
    d = None
    try:
        d = Deployment(fixture, ExecutionMode.Execute)
        s = wait(d, lambda s: s.ready and s.frame >= 15)
        assert s.planning.denoiser == 0 and not hasattr(s, "foundation_stereo")
        assert not hasattr(d, "refresh_depth")
        settings = s.perception
        settings.object_score = 1.0
        d.set_perception(s.detection_regions, settings)
        s = wait(
            d,
            lambda s: (
                s.ready and s.phase == "observing" and s.perception.object_score == 1.0
            ),
        )
        d.start_auto()
        assert d.status().automatic

        def submit(action, acknowledged):
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    action()
                    result = wait(d, acknowledged)
                    assert result.automatic
                    return result
                except RuntimeError as error:
                    if str(error) not in (
                        "Deployment must be idle",
                        "Fresh acknowledged fault-free Holding required",
                    ):
                        raise
                    time.sleep(0.005)
            raise TimeoutError("No settings boundary in Auto")

        plan = s.planning
        plan.minimum_points_in_volume = 3500
        plan.grasp_score = 1.0
        s = submit(
            lambda: d.set_planning(plan),
            lambda s: s.planning.minimum_points_in_volume == 3500,
        )
        settings = s.perception
        settings.robot_dilation = 3
        s = submit(
            lambda: d.set_perception(s.detection_regions, settings),
            lambda s: s.ready and s.perception.robot_dilation == 3,
        )
        speed = s.speeds
        speed.arm = 0.3
        s = submit(
            lambda: d.set_speeds(speed), lambda s: abs(s.speeds.arm - 0.3) < 1.0e-6
        )
        rows = [list(row) for row in s.detection_regions]
        rows[0] = [1.0, 0.0, 0.0, 0.001, 0.0, 0.001, 0.001, 0.0, 0.001]
        s = submit(
            lambda: d.set_perception(rows, settings),
            lambda s: s.ready and s.detection_regions[0][0] == 1.0,
        )
        assert not s.objects
        result = {
            "result": "passed",
            "denoiser": "DDPM20",
            "depth": "nn",
            "auto_settings": [
                "planning",
                "detection_dilation",
                "speeds",
                "drawn_region",
            ],
            "physical_commands": 0,
            "record": s.run_record,
        }
        result.update(stop_and_check(d))
        (args.output / "qualification.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result), flush=True)
    finally:
        d = None
        gc.collect()
        fake.close()
        fake.path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
