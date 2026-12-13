# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-map single-object retries and cancellation with a private fake driver."""
import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

from planning_retry_qualification import DriftingController, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOT_PIPELINE_STATE_DIR"] = str(args.output / "state")
    from robot_pipeline._deployment import Deployment, ExecutionMode

    fixture = args.output / "bundle"
    shutil.copytree(args.bundle, fixture, copy_function=os.link,
                    ignore=lambda path, names: [n for n in names if n in ("records", "deployment.json")])
    manifest = json.loads((args.bundle / "deployment.json").read_text())
    fake = DriftingController(Path("/tmp") / f"single-pick-retry-{os.getpid()}.sock",
                              [0., 0., .2, 0., 0., 0., -.045])
    assert fake.path != Path("/run/user/1001/yam-calibration.sock")
    manifest["controller_socket"] = str(fake.path)
    (fixture / "deployment.json").write_text(json.dumps(manifest, indent=2))
    deployment = None
    report = {}
    try:
        deployment = Deployment(fixture, ExecutionMode.Execute)

        def wait(predicate, *, allow_error=False, timeout=90):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                status = deployment.status()
                if predicate(status):
                    return status
                if status.error and not allow_error:
                    raise RuntimeError(status.error)
                time.sleep(.005)
            raise TimeoutError((status.phase, status.error))

        def failures(status, plan_token):
            return [item for item in events(status.run_record)
                    if item.get("event") == "planning_failure" and item["token"] == plan_token]

        status = wait(lambda s: s.ready and s.frame >= 30)
        perception = status.perception
        perception.object_score = 1.
        deployment.set_perception(status.detection_regions, perception)
        status = wait(lambda s: s.phase == "observing" and s.perception.object_score == 1. and not s.objects)
        empty_token = deployment.prepare_random_pick()
        status = wait(lambda s: len(failures(s, empty_token)) >= 3)
        assert status.single_pick and status.busy
        assert all(item["retry"] and item["object"] == -1 for item in failures(status, empty_token))
        deployment.stop()
        status = wait(lambda s: not s.single_pick and not s.busy)
        report["empty_region_waits_until_cancelled"] = True

        # The physical workspace may have no normal pick candidates. Relax
        # detection only in this private fixture; no trajectory will be admitted.
        perception = status.perception
        perception.object_score = .01
        regions = [list(row) for row in status.detection_regions]
        for row in regions:
            row[0] = 0.
        deployment.set_perception(regions, perception)
        status = wait(lambda s: s.phase == "observing" and s.perception.object_score < .011 and
                      any(o.class_id == 0 for o in s.objects))
        settings = status.planning
        settings.grasp_score = 1.  # Reject grasps without admitting a trajectory.
        deployment.set_planning(settings)
        status = wait(lambda s: s.phase == "observing" and s.planning.grasp_score == 1.)
        first_frame = status.frame
        token = deployment.prepare_random_pick()

        status = wait(lambda s: len(failures(s, token)) >= 8)
        rejected = failures(status, token)
        assert status.single_pick and status.busy and not status.automatic
        assert all(item["retry"] for item in rejected)
        assert len({item["object"] for item in rejected}) == 1
        assert rejected[0]["object"] >= 0
        assert all(next_item["scene"] > previous["after_scene"]
                   for previous, next_item in zip(rejected, rejected[1:]))
        assert not any(item.get("event") == "single_pick_completed" for item in events(status.run_record))
        report.update(retry_failures=len(rejected), target=rejected[0]["object"],
                      fresh_attempt_scenes=[item["scene"] for item in rejected],
                      frames_while_retrying=int(status.frame - first_frame))
        started = time.perf_counter()
        deployment.stop()
        report["stop_ms"] = (time.perf_counter() - started) * 1000
        assert report["stop_ms"] < 100
        status = wait(lambda s: not s.single_pick and not s.planning_active and not s.busy)
        stopped_count = len(failures(status, token))
        stopped_frame = status.frame
        status = wait(lambda s: s.frame >= stopped_frame + 10)
        assert len(failures(status, token)) == stopped_count
        assert not status.single_pick and not status.pending_plan
        report["stop_cancels_retries"] = True

        # A later explicit click may start another operation; feedback loss must
        # end it instead of spinning or replaying commands.
        second_token = deployment.prepare_random_pick()
        status = wait(lambda s: len(failures(s, second_token)) >= 2)
        fake.quit.set()
        status = wait(lambda s: not s.single_pick and bool(s.error), allow_error=True)
        assert not status.automatic
        report["feedback_loss_ends_single_pick"] = True
        report["feedback_loss_error"] = status.error
        report["run_record"] = status.run_record
        report["controller_socket"] = str(fake.path)
        report["physical_motion_commands"] = 0
        report["passed"] = True
        # This fake driver accepts only canonical Hold packets.
        assert all(kind == fake.abi.COMMAND_MESSAGE for kind in fake.commands)
        (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        if deployment is not None:
            try:
                deployment.stop()
            except RuntimeError:
                pass
        deployment = None
        gc.collect()
        fake.close()
        fake.path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
