#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    executable = Path(sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    from yam_controller import YamControllerProcessClient

    with tempfile.TemporaryDirectory(prefix="yam-process-client-") as directory:
        socket_path = Path(directory) / "control.sock"
        process = subprocess.Popen(
            [str(executable), "--fake", "--socket", str(socket_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 3.0
            while not socket_path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            with YamControllerProcessClient(socket_path, 2.0) as robot:
                assert robot.controller_state is not None
                points = [
                    [0.005 * point, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01]
                    for point in range(5)
                ]
                sequence = robot.send_cubic_bspline(points, knot_dt_s=0.25)
                for _ in range(100):
                    state = robot.read_controller_state()
                    if state.applied_command_sequence == sequence:
                        break
                assert state.accepted_command_sequence == sequence
                assert state.applied_command_sequence == sequence
                assert state.fault_code == 0

                def wait_applied(expected, holding=False):
                    deadline = time.monotonic() + 6.0
                    while time.monotonic() < deadline:
                        latest = robot.read_controller_state()
                        assert latest.fault_code == 0, latest
                        if (latest.applied_command_sequence == expected
                                and (not holding or latest.controller_state == 1)):
                            return latest
                    raise AssertionError(f"command {expected} did not apply/complete")

                # Local servo target, then retarget while still moving. Six
                # targets preserve the existing gripper command (-0.01 m).
                wait_applied(sequence, holding=True)
                target = [0.02] * 6
                sequence = robot.send_joint_target(target, duration_s=1.0)
                moving = wait_applied(sequence)
                assert moving.controller_state == 2
                target = [0.005] * 6
                sequence = robot.send_joint_target(target, duration_s=1.0)
                final = wait_applied(sequence, holding=True)
                for actual, expected in zip(final.command_position[:6], target):
                    assert abs(actual - expected) < 1e-9
                assert abs(final.command_position[6] + 0.01) < 1e-9
        finally:
            process.terminate()
            process.wait(timeout=3.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
