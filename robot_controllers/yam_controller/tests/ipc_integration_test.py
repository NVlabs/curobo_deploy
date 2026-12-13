#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main() -> None:
    executable = Path(sys.argv[1])
    sys.path.insert(0, sys.argv[2])
    from yam_controller import ControlMode, YamControllerClient
    from yam_controller.yam_controller_client import (
        _HEADER,
        _STATE,
        ABI_VERSION,
        MAGIC,
        STATE_MESSAGE,
    )

    # Existing ABI v2 reserved word now carries the disable-status mask.
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    decoder = YamControllerClient.__new__(YamControllerClient)
    decoder._socket = receiver
    try:
        payload = _STATE.pack(ABI_VERSION, 7, 1, 2, 3, 4, *([0.0] * 42), 6, 2, 13, 0x24, 0)
        sender.send(_HEADER.pack(MAGIC, ABI_VERSION, STATE_MESSAGE, len(payload)) + payload)
        assert decoder.recv_state().disable_unconfirmed_mask == 0x24
        sender.send(b"short")
        try:
            decoder.recv_state()
        except RuntimeError as error:
            assert "unexpected state packet size 5" in str(error)
        else:
            raise AssertionError("truncated packet was accepted")
        sender.close()
        try:
            decoder.recv_state()
        except ConnectionError as error:
            assert "controller closed" in str(error)
        else:
            raise AssertionError("closed socket was not reported as a disconnect")
    finally:
        sender.close()
        decoder.close()

    with tempfile.TemporaryDirectory(prefix="yam-ipc-") as directory:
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
            with YamControllerClient(str(socket_path), 2.0) as client:
                state = client.recv_state()
                assert state.fault_code == 0
                points = [
                    [0.01 * point, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01]
                    for point in range(5)
                ]
                client.send_cubic_bspline(
                    sequence=1,
                    control_points=points,
                    knot_dt_s=0.25,
                    speed_scale=1.0,
                    payload_mass_kg=0.4,
                    start_monotonic_ns=state.sample_monotonic_ns + 50_000_000,
                )
                for _ in range(100):
                    state = client.recv_state()
                    if state.applied_command_sequence == 1:
                        break
                assert state.applied_command_sequence == 1
                assert state.accepted_command_sequence == 1
                assert state.controller_state == 2
                assert state.fault_code == 0
                assert len(state.command_effort) == 7
                for _ in range(500):
                    state = client.recv_state()
                    if state.applied_command_sequence == 1 and state.controller_state == 1:
                        break
                assert state.controller_state == 1
                start = list(state.command_position)
                goal = start.copy()
                goal[0] += 0.002
                now = time.monotonic_ns()
                client.send_sampled_trajectory(
                    sequence=2,
                    position=(start, goal),
                    velocity=([0.0] * 7, [0.0] * 7),
                    acceleration=([0.0] * 7, [0.0] * 7),
                    segment_dt_s=(0.5,),
                    speed_scale=1.0,
                    generated_monotonic_ns=now,
                    start_monotonic_ns=now + 50_000_000,
                    valid_until_monotonic_ns=now + 2_000_000_000,
                )
                for _ in range(500):
                    state = client.recv_state()
                    if state.applied_command_sequence == 2 and state.controller_state == 1:
                        break
                assert state.applied_command_sequence == 2
                assert state.accepted_command_sequence == 2
                assert state.controller_state == 1
                assert abs(state.command_position[0] - goal[0]) < 1e-9
                now = time.monotonic_ns()
                client.send_cubic_bspline(
                    sequence=3,
                    control_mode=ControlMode.FREEDRIVE,
                    generated_monotonic_ns=now,
                    start_monotonic_ns=state.sample_monotonic_ns + 50_000_000,
                    valid_until_monotonic_ns=now + 1_000_000_000,
                )
                for _ in range(100):
                    state = client.recv_state()
                    if state.applied_command_sequence == 3:
                        break
                assert state.applied_command_sequence == 3
                assert state.accepted_command_sequence == 3
                assert state.controller_state == 3
                assert state.fault_code == 0

                # Let freedrive expire into a soft stop, then explicitly reset.
                for _ in range(700):
                    state = client.recv_state()
                    if state.controller_state == 5:
                        break
                assert state.controller_state == 5
                assert state.fault_code == 2
                # Reset is one-shot. Wait for the fake plant to settle as well
                # as the brake to finish, rather than assuming a fixed delay.
                brake_finished_at = state.sample_monotonic_ns + 800_000_000
                deadline = time.monotonic() + 5.0
                window = []
                while time.monotonic() < deadline:
                    state = client.recv_state()
                    window.append(state)
                    while (len(window) > 1 and
                           window[1].sample_monotonic_ns < state.sample_monotonic_ns - 200_000_000):
                        window.pop(0)
                    if (state.sample_monotonic_ns >= brake_finished_at and
                        state.sample_monotonic_ns - window[0].sample_monotonic_ns >= 200_000_000 and
                        all(max(s.position[j] for s in window) - min(s.position[j] for s in window)
                            < (0.0001 if j < 6 else 0.00001) for j in range(7))):
                        break
                else:
                    raise AssertionError("fake plant did not settle before fault reset")
                client.send_fault_reset(sequence=4)
                for _ in range(200):
                    state = client.recv_state()
                    if state.applied_command_sequence == 4:
                        break
                assert state.applied_command_sequence == 4
                assert state.controller_state == 1 and state.fault_code == 0

                # Complete spatial controls and physical timing law cross the
                # socket without conversion to a sampled/quintic trajectory.
                start = list(state.command_position[:6])
                goal = start.copy()
                goal[0] += 0.001
                now = time.monotonic_ns()
                client.send_retimed_spline(
                    sequence=5, spatial_controls=[start]*4+[goal]*4,
                    timing_controls=[1.0]*32, gripper_position=state.command_position[6],
                    generated_monotonic_ns=now, start_monotonic_ns=now+50_000_000,
                    valid_until_monotonic_ns=now+3_000_000_000,
                )
                for _ in range(500):
                    state = client.recv_state()
                    if state.applied_command_sequence == 5 and state.controller_state == 1:
                        break
                assert state.applied_command_sequence == 5 and state.fault_code == 0
                assert state.controller_state == 1
                assert abs(state.command_position[0]-goal[0]) < 1e-9

            # Queue old-client HUP and new-client acceptance together. A poll
            # result belongs to the old fd, never its accepted replacement.
            old = YamControllerClient(str(socket_path), 2.0)
            try:
                old.recv_state()
                for _ in range(10):
                    process.send_signal(signal.SIGSTOP)
                    _, status = os.waitpid(process.pid, os.WUNTRACED)
                    assert os.WIFSTOPPED(status)
                    try:
                        old.close()
                        old = YamControllerClient(str(socket_path), 2.0)
                    finally:
                        process.send_signal(signal.SIGCONT)
                    old.recv_state()
                assert process.poll() is None
            finally:
                old.close()
        finally:
            process.terminate()
            process.wait(timeout=3.0)


if __name__ == "__main__":
    main()
