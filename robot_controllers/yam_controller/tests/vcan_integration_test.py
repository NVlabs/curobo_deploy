#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SKIP = 77


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=3.0)


def start_simulator(
    simulator_script: Path,
    interface: str,
    *options: str,
) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        [
            sys.executable,
            str(simulator_script),
            "--interface",
            interface,
            *options,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    ready = process.stdout.readline()
    if ready != b"READY\n":
        assert process.stderr is not None
        raise RuntimeError(
            "vcan simulator failed to start: "
            + process.stderr.read().decode(errors="replace")
        )
    return process


def expect_arm_failure(
    daemon: Path,
    simulator_script: Path,
    interface: str,
    simulator_option: str,
) -> None:
    simulator = start_simulator(
        simulator_script,
        interface,
        simulator_option,
        "3",
    )
    with tempfile.TemporaryDirectory(prefix="yam-vcan-fault-") as directory:
        controller = subprocess.Popen(
            [
                str(daemon),
                "--can",
                interface,
                "--arm",
                "--no-gripper-calibration",
                "--socket",
                str(Path(directory) / "control.sock"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            return_code = controller.wait(timeout=3.0)
            # Failed arming returns 7 when the injected nonresponsive/faulty
            # motor also cannot acknowledge disable; 6 means cleanup confirmed.
            assert return_code in (6, 7), controller.stderr.read().decode(errors="replace")
        finally:
            stop(controller)
            stop(simulator)


def main() -> int:
    daemon = Path(sys.argv[1])
    diagnostic_executable = Path(sys.argv[2])
    simulator_script = Path(sys.argv[3])
    client_path = sys.argv[4]
    interface = sys.argv[5]
    try:
        socket.if_nametoindex(interface)
    except OSError:
        print(f"SKIP: SocketCAN interface {interface} does not exist")
        return SKIP

    sys.path.insert(0, client_path)
    from yam_controller import YamControllerClient

    expect_arm_failure(daemon, simulator_script, interface, "--fault-motor")
    expect_arm_failure(daemon, simulator_script, interface, "--drop-motor")

    # Drop several motor-3 control replies. The backend must command every motor,
    # spend remaining cycle time retrying motor 3, use its still-fresh cached
    # sample if necessary, and recover without faulting the controller.
    simulator = start_simulator(
        simulator_script,
        interface,
        "--drop-control-motor",
        "3",
        "--drop-control-count",
        "5",
    )
    with tempfile.TemporaryDirectory(prefix="yam-vcan-") as directory:
        socket_path = Path(directory) / "control.sock"
        diagnostic = subprocess.Popen(
            [
                str(diagnostic_executable),
                "--can",
                interface,
                "--duration",
                "1.0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        controller = subprocess.Popen(
            [
                str(daemon),
                "--can",
                interface,
                "--arm",
                "--no-gripper-calibration",
                "--socket",
                str(socket_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 5.0
            while not socket_path.exists() and time.monotonic() < deadline:
                if controller.poll() is not None:
                    stderr = controller.stderr.read().decode(errors="replace")
                    raise RuntimeError(f"controller exited during vcan startup: {stderr}")
                time.sleep(0.01)
            with YamControllerClient(str(socket_path), 2.0) as client:
                state = client.recv_state()
                assert state.fault_code == 0
                points = [
                    [0.005 * point, 0.0, 0.0, 0.0, 0.0, 0.0, -0.02]
                    for point in range(5)
                ]
                client.send_cubic_bspline(
                    sequence=1,
                    control_points=points,
                    knot_dt_s=0.25,
                    speed_scale=1.0,
                )
                for _ in range(100):
                    state = client.recv_state()
                    if state.applied_command_sequence == 1:
                        break
                assert state.applied_command_sequence == 1
                assert state.accepted_command_sequence == 1
                assert state.fault_code == 0
            diagnostic_output, diagnostic_error = diagnostic.communicate(timeout=3.0)
            assert diagnostic.returncode == 0, diagnostic_error.decode(errors="replace")
            assert len(diagnostic_output.splitlines()) > 1
        finally:
            stop(controller)
            stop(diagnostic)
            stop(simulator)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
