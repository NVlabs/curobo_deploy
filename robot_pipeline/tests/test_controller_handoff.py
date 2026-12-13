# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real wire serialization and the native controller without hardware."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from yam_controller.yam_controller_client import YamControllerClient


@pytest.fixture(scope="module")
def controller_probe(tmp_path_factory):
    root = Path(__file__).resolve().parents[2] / "robot_controllers"
    compiler = shutil.which("g++")
    if compiler is None or not (root / "yam_controller/src/trajectory.cpp").exists():
        pytest.skip("controller source and C++ compiler are required")
    output = tmp_path_factory.mktemp("controller_handoff") / "probe"
    subprocess.run([
        compiler, "-std=c++20", "-O2",
        f"-I{root / 'yam_controller/include'}",
        f"-I{root / 'robot_control/include'}",
        str(Path(__file__).with_name("controller_handoff_probe.cpp")),
        str(root / "yam_controller/src/trajectory.cpp"),
        str(root / "yam_controller/src/config.cpp"), "-o", str(output),
    ], check=True, capture_output=True)
    return output


@pytest.mark.parametrize("speed", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("reference_offset", [0.0, 0.01])
def test_wire_q_qd_qdd_timing_and_reference_handoff(controller_probe, tmp_path,
                                                   speed, reference_offset):
    packets = []

    class Capture:
        def send(self, packet):
            packets.append(packet)
            return len(packet)

    # Never connects to a socket: use the production serializer with a capture sink.
    client = YamControllerClient.__new__(YamControllerClient)
    client._socket = Capture()
    t = np.linspace(0, 1, 81)
    q = np.full((81, 7), 0.2)
    q[:, 6] = -0.035
    v, a = np.zeros_like(q), np.zeros_like(q)
    q[:, 0] += 0.05 * (10*t**3 - 15*t**4 + 6*t**5)
    v[:, 0] = 0.05 * (30*t**2 - 60*t**3 + 30*t**4)
    a[:, 0] = 0.05 * (60*t - 180*t**2 + 120*t**3)
    client.send_sampled_trajectory(
        sequence=1, position=q, velocity=v, acceleration=a,
        segment_dt_s=np.diff(t), speed_scale=speed,
    )
    packet = tmp_path / "command.packet"
    packet.write_bytes(packets[0])
    reference = q[0].copy()
    reference[0] += reference_offset
    source = tmp_path / "reference.txt"
    source.write_text(" ".join(map(str, reference)))
    result = subprocess.run([str(controller_probe), str(packet), str(source)],
                            capture_output=True, text=True)
    if reference_offset:
        assert result.returncode != 0 and "REJECT" in result.stdout
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "PASS samples=81" in result.stdout
