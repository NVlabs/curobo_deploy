# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller maintenance tools against fake sysfs and netlink, never hardware."""
import importlib.util
import socket
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "robot_controllers/yam_controller"


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


isolation = module("isolation", "deploy/verify_cpu_isolation.py")
vcan = module("virtual_can", "scripts/setup_vcan.py")


def test_cpu_ranges_and_isolation_checks(tmp_path):
    assert isolation.cpu_set("0-2,7,10-11\n") == {0, 1, 2, 7, 10, 11}
    sys_cpu, proc = tmp_path / "cpu", tmp_path / "proc"
    sys_cpu.mkdir(); proc.mkdir()
    (sys_cpu / "isolated").write_text("1,19\n")
    (sys_cpu / "nohz_full").write_text("1,19\n")
    sibling = sys_cpu / "cpu1/topology"
    sibling.mkdir(parents=True)
    (sibling / "thread_siblings_list").write_text("1,19\n")
    isolation.verify(1, 19, sys_cpu, proc)
    (sys_cpu / "nohz_full").write_text("1\n")
    with pytest.raises(ValueError, match="nohz_full"):
        isolation.verify(1, 19, sys_cpu, proc)


def test_vcan_never_reconfigures_physical_interfaces(monkeypatch):
    monkeypatch.setattr(socket, "if_nametoindex", lambda name: 10)
    calls = []
    def request(kind, *args, **kwargs):
        calls.append(kind)
        assert kind == 18  # Read-only RTM_GETLINK.
        return bytes(16) + vcan.attr(18, vcan.attr(1, b"can\0"))
    monkeypatch.setattr(vcan, "request", request)
    with pytest.raises(ValueError, match="non-vcan"):
        vcan.setup("can0")
    assert calls == [18]


def test_vcan_creation_has_exclusive_kind_and_interface_checks(monkeypatch):
    indices = iter([None, 17])
    def index(name):
        result = next(indices)
        if result is None:
            raise OSError("not found")
        return result
    monkeypatch.setattr(socket, "if_nametoindex", index)
    calls = []
    def request(kind, *args, **kwargs):
        calls.append((kind, args, kwargs))
        if kind == 18:
            return struct.pack("=BBHiII", 0, 0, 280, 17, 0, 0) + vcan.attr(18, vcan.attr(1, b"vcan\0"))
    monkeypatch.setattr(vcan, "request", request)
    vcan.setup("vcan-test")
    assert calls[0][2]["create"]
    assert vcan.attrs(calls[0][2]["extra"])[3] == b"vcan-test\0"
    assert calls[-1] == (16, (17,), dict(flags=1, change=1))
