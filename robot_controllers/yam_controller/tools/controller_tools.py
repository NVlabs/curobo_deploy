# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared process lifecycle and bounded repositioning for controller tools."""

from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path
from typing import Sequence

DOF = 7
ARM_DOF = 6
HOLDING = 1
TRACKING = 2
SOFT_MIN = (-3.23, -0.10, -0.10, -1.67, -1.67, -2.19)
SOFT_MAX = (3.23, 3.75, 3.23, 1.67, 1.67, 2.19)


def stop_controller(process: subprocess.Popen[bytes]) -> int:
    """Require a clean daemon exit; process death alone does not confirm disable."""
    return_code = process.poll()
    forced_kill = False
    if return_code is None:
        process.send_signal(signal.SIGINT)
        try:
            return_code = process.wait(timeout=3.0)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.terminate()
            try:
                return_code = process.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                forced_kill = True
                process.kill()
                return_code = process.wait(timeout=2.0)
    if forced_kill:
        raise RuntimeError(
            f"controller required SIGKILL (exit code {return_code}); motor disable unconfirmed"
        )
    if return_code == 7:
        raise RuntimeError("motor disable unconfirmed (controller exit code 7)")
    if return_code != 0:
        raise RuntimeError(f"controller did not shut down cleanly (exit code {return_code})")
    return return_code


def wait_for_socket(
    process: subprocess.Popen[bytes], socket_path: Path, timeout_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = process.poll()
        if result is not None:
            raise RuntimeError(f"controller exited during startup with code {result}")
        if socket_path.exists():
            return
        time.sleep(0.02)
    raise RuntimeError("timed out waiting for the controller socket")


def max_arm_position_error(measured: Sequence[float], target: Sequence[float]) -> float:
    return max(abs(a - b) for a, b in zip(measured[:ARM_DOF], target[:ARM_DOF], strict=True))


def corrected_reposition_target(
    target: Sequence[float], measured: Sequence[float],
    commanded: Sequence[float], tolerance: float,
) -> list[float]:
    """Bounded position bias to overcome static error during reposition only."""
    corrected = list(commanded)
    for joint in range(ARM_DOF):
        error = target[joint] - measured[joint]
        if abs(error) <= tolerance:
            continue
        corrected[joint] += min(max(error, -0.03), 0.03)
        if (abs(corrected[joint] - target[joint]) > 0.06 + 1.e-9
                or not SOFT_MIN[joint] <= corrected[joint] <= SOFT_MAX[joint]):
            raise RuntimeError(f"J{joint} reposition correction exceeds its 0.06 rad/soft-limit bound")
    return corrected
