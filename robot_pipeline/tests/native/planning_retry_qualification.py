# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify fresh-ESDF retries, cancellation, and failed asynchronous admission.

The replay case never connects to a controller. The optional live-camera case
uses a private fake controller socket; it cannot command the physical driver.
"""

import argparse
import gc
import json
import math
import os
import select
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"


def events(path):
    result = []
    for line in Path(path).read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # The I/O worker may be appending the final line.
    return result


def wait(d, predicate, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = d.status()
        if s.error:
            raise RuntimeError(s.error)
        if predicate(s):
            return s
        time.sleep(0.002)
    raise TimeoutError(d.status().phase)


def check_generations(items):
    floor = 0
    attempts = []
    for item in items:
        if item.get("event") == "planning_failure":
            floor = max(floor, item["after_scene"])
        elif item.get("event") == "planning_attempt":
            assert item["scene"] > max(floor, item["after_scene"]), item
            attempts.append(item["scene"])
    assert len(attempts) >= 3, attempts
    return attempts


def stop_and_check(d):
    started = time.perf_counter()
    d.stop()
    stop_ms = (time.perf_counter() - started) * 1000
    assert stop_ms < 100, stop_ms
    s = wait(
        d, lambda s: not s.planning_active and not s.automatic and not s.pending_plan
    )
    before = s.frame
    s = wait(d, lambda s: s.frame >= before + 15)
    assert not s.planning_active and not s.pending_plan and not s.automatic
    return {"stop_ms": stop_ms, "frames_after_stop": int(s.frame - before)}


def replay_case(bundle, output):
    from robot_pipeline._deployment import Deployment, ExecutionMode

    d = Deployment(bundle, ExecutionMode.Preview)
    try:
        s = wait(d, lambda s: s.ready and s.frame >= 30)
        settings = s.planning
        settings.grasp_score = 1.0  # Valid settings that reject this recorded scene.
        d.set_planning(settings)
        s = wait(d, lambda s: s.phase == "observing" and s.planning.grasp_score == 1.0)
        target = next(o.id for o in s.objects if o.class_id == 0)
        initial_frame = s.frame
        token = d.prepare_pick(target)
        wait(
            d,
            lambda s: (
                len(
                    [
                        x
                        for x in events(s.run_record)
                        if x.get("event") == "planning_failure" and x["token"] == token
                    ]
                )
                >= 3
            ),
        )
        result = stop_and_check(d)
        s = d.status()
        items = events(s.run_record)
        failures = [x for x in items if x.get("event") == "planning_failure"]
        assert all(x["retry"] for x in failures), failures
        assert all(x["token"] == token for x in failures), failures
        result.update(
            attempt_scenes=check_generations(items),
            failures=failures,
            frames_while_retrying=int(s.frame - initial_frame),
            run_record=s.run_record,
            mode="disconnected replay preview",
            physical_commands=0,
        )
        settings.grasp_score = -1.0
        d.set_planning(settings)
        s = wait(d, lambda s: s.phase == "observing" and s.planning.grasp_score == -1.0)
        target = next(o.id for o in s.objects if o.class_id == 0)
        token = d.prepare_pick(target)
        wait(d, lambda s: s.pending_plan == token)

        def selected_visible(s):
            view = d.acquire_view().buffers()["visual"]
            return tuple(view.get("grasp_transforms", {}).get("shape", ())) == (1, 4, 4)

        wait(d, selected_visible)
        displays = [
            x
            for x in events(d.status().run_record)
            if x.get("event") == "grasp_display" and x["token"] == token
        ]
        assert any(x["stage"] == "candidates" for x in displays), displays
        assert any(x["stage"] == "selected" and x["count"] == 1 for x in displays), (
            displays
        )
        result["successful_grasp_display"] = displays
        stop_and_check(d)
        (output / "replay_retry.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        d = None
        gc.collect()


class DriftingController:
    """A fake Holding reference that changes during planning to force rejection."""

    def __init__(self, path, joints):
        sys.path.insert(
            0,
            str(
                Path(__file__).resolve().parents[3] / "robot_controllers/yam_controller"
            ),
        )
        import yam_controller_client as abi

        self.abi, self.path, self.joints = abi, path, list(joints)
        self.commands, self.errors = [], []
        self.quit = threading.Event()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.listener.bind(str(path))
        self.listener.listen(1)
        self.listener.settimeout(60)
        self.thread = threading.Thread(target=self.run, name="test-controller")
        self.thread.start()

    def run(self):
        abi = self.abi
        try:
            with self.listener.accept()[0] as peer:
                peer.setblocking(False)
                sequence = 0
                accepted = applied = 1
                origin = time.monotonic()
                while not self.quit.is_set():
                    if select.select([peer], [], [], 0.004)[0]:
                        packet = peer.recv(65536)
                        if not packet:
                            return
                        kind = abi._HEADER.unpack_from(packet)[2]
                        self.commands.append(kind)
                        if kind != abi.COMMAND_MESSAGE:
                            raise AssertionError("Unexpected fake trajectory command")
                        command = abi._COMMAND.unpack_from(packet, abi._HEADER.size)
                        assert command[6] == 0 and command[7] == abi.ControlMode.STOP, (
                            command[:11]
                        )
                        accepted = applied = command[2]
                    held = self.joints.copy()
                    held[0] += 0.02 * math.sin(13 * (time.monotonic() - origin))
                    sequence += 1
                    payload = abi._STATE.pack(
                        abi.ABI_VERSION,
                        abi.DOF,
                        sequence,
                        time.monotonic_ns(),
                        accepted,
                        applied,
                        *self.joints,
                        *([0.0] * 14),
                        *held,
                        *([0.0] * 14),
                        1,
                        0,
                        0,
                        0,
                        0,
                    )
                    peer.send(
                        abi._HEADER.pack(
                            abi.MAGIC, abi.ABI_VERSION, abi.STATE_MESSAGE, len(payload)
                        )
                        + payload
                    )
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as error:  # noqa: BLE001 - propagate fake-controller thread failures
            self.errors.append(repr(error))

    def close(self):
        self.quit.set()
        self.thread.join(timeout=5)
        self.listener.close()
        assert not self.thread.is_alive()
        assert not self.errors, self.errors


def admission_case(live_bundle, output):
    from robot_pipeline._deployment import Deployment, ExecutionMode

    fixture = output / "fake_controller_bundle"
    # Hard links keep the qualified asset bytes intact without copying engines.
    shutil.copytree(
        live_bundle,
        fixture,
        copy_function=os.link,
        ignore=lambda path, names: [
            n for n in names if n in ("records", "deployment.json")
        ],
    )
    manifest = json.loads((live_bundle / "deployment.json").read_text())
    controller = DriftingController(
        Path("/tmp") / f"planning-retry-{os.getpid()}.sock",
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -0.045],
    )
    manifest["controller_socket"] = str(controller.path)
    (fixture / "deployment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    d = None
    try:
        d = Deployment(fixture, ExecutionMode.Execute)
        s = wait(d, lambda s: s.ready and s.frame >= 30)
        settings = s.planning
        settings.grasp_score = -1.0
        d.set_planning(settings)
        wait(d, lambda s: s.phase == "observing" and s.planning.grasp_score == -1.0)
        # A manual Execute rejection must reach the same perception-owner
        # recovery path, with the target/token retained for the new preview.
        token = d.prepare_home()
        s = wait(d, lambda s: s.pending_plan == token)
        d.execute(token)
        wait(
            d,
            lambda s: any(
                x.get("event") == "planning_failure" and x["token"] == token
                for x in events(s.run_record)
            ),
        )
        wait(d, lambda s: s.pending_plan == token)
        manual = events(d.status().run_record)
        assert any(
            x.get("event") == "planning_attempt"
            and x["token"] == token
            and x["after_scene"] > 0
            for x in manual
        ), manual
        stop_and_check(d)
        d.start_auto()

        def admitted_failure(s):
            failures = [
                x for x in events(s.run_record) if x.get("event") == "planning_failure"
            ]
            return (
                sum(
                    "held command reference" in x["reason"]
                    or "Scene object" in x["reason"]
                    or "reference changed" in x["reason"]
                    for x in failures
                )
                >= 2
            )

        wait(d, admitted_failure, timeout=120)
        result = stop_and_check(d)
        s = d.status()
        items = events(s.run_record)
        display = [x for x in items if x.get("event") == "grasp_display"]
        seen = {}
        for item in display:
            key = (item["epoch"], item["token"])
            stages = seen.setdefault(key, [])
            if item["stage"] == "selected":
                assert "candidates" in stages and item["count"] == 1, (stages, item)
            elif item["stage"] == "cleared":
                assert item["count"] == 0
            stages.append(item["stage"])
        assert any(x["stage"] == "candidates" for x in display), display
        assert "grasp_transforms" not in d.acquire_view().buffers()["visual"]
        result.update(
            attempt_scenes=check_generations(items),
            failures=[x for x in items if x.get("event") == "planning_failure"],
            grasp_display_events=display,
            manual_execute_retry_verified=True,
            mode="live camera with private fake controller",
            run_record=s.run_record,
            fake_socket=str(controller.path),
            physical_commands=0,
        )
        (output / "admission_retry.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return result
    finally:
        d = None
        gc.collect()
        controller.close()
        controller.path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, type=Path, help="Recorded replay bundle"
    )
    parser.add_argument(
        "--live-bundle", type=Path, help="Optional live-camera admission test"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOT_PIPELINE_STATE_DIR"] = str(args.output / "viewer_state")
    report = {"replay": replay_case(args.bundle, args.output)}
    if args.live_bundle:
        report["admission"] = admission_case(args.live_bundle, args.output)
    report["result"] = "passed"
    (args.output / "retry_qualification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                if key == "result"
                else {
                    "attempt_scenes": value["attempt_scenes"],
                    "failures": len(value["failures"]),
                    "stop_ms": value["stop_ms"],
                    "frames_after_stop": value["frames_after_stop"],
                }
                for key, value in report.items()
            },
            indent=2,
        ),
        flush=True,
    )
