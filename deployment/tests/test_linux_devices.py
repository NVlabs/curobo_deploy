# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linux UAPI encoding and error handling without configuring any interfaces."""
import errno
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curobo_launcher.can_netlink import CanLink, attribute, attributes


def test_nested_link_response_and_bitrate_request(monkeypatch):
    replies, requests = [], []
    def packed(body, message, sequence):
        return struct.pack("=IHHII", len(body)+16, message, 0, sequence, 0) + body

    class Client:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def settimeout(self, timeout):
            assert timeout <= 10
        def bind(self, value):
            pass
        def sendto(self, data, address):
            assert address == (0, 0)
            requests.append(data)
            _, kind, _, sequence, _ = struct.unpack_from("=IHHII", data)
            if kind == 18:
                can = attribute(4, struct.pack("=I", 0)) + attribute(1, struct.pack("=8I", 1000000, *([0]*7)))
                info = attribute(1, b"can\0") + attribute(2 | 0x8000, can)
                body = struct.pack("=BBHiII", 0, 0, 280, 7, 1, 0) + attribute(18 | 0x8000, info)
                replies.append(packed(body, 16, sequence))
            else:
                replies.append(packed(struct.pack("=i", 0), 2, sequence))
        def recvfrom(self, size):
            return replies.pop(0), (0, 0)

    monkeypatch.setattr(socket, "if_nametoindex", lambda name: 7)
    monkeypatch.setattr(socket, "socket", lambda *args: Client())
    link = CanLink("fixture-can")
    details = link.details()
    assert details["flags"] == ["UP"]
    assert details["linkinfo"]["info_data"]["state"] == "ERROR-ACTIVE"
    link.set_up(False)
    link.set_bitrate(500000)
    link.set_up(True)
    info = attributes(attributes(requests[2][32:])[18])
    assert info[1] == b"can\0"
    timing = attributes(info[2])[1]
    assert struct.unpack("=8I", timing) == (500000, 0, 0, 0, 0, 0, 0, 0)
    assert struct.unpack_from("=II", requests[1], 24) == (0, 1)
    assert struct.unpack_from("=II", requests[3], 24) == (1, 1)


@pytest.mark.parametrize("data", [b"x", b"\x03\x00\x01\x00", b"\xff\x00\x01\x00"])
def test_malformed_netlink_attributes_fail(data):
    with pytest.raises(ValueError):
        attributes(data)


def test_kernel_errors_are_reported(monkeypatch):
    # An invalid index issues only RTM_GETLINK (read-only), never RTM_NEWLINK.
    monkeypatch.setattr(socket, "if_nametoindex", lambda name: 0x7fffffff)
    with pytest.raises(OSError) as error:
        CanLink("absent").details()
    assert error.value.errno in (errno.ENODEV, errno.EINVAL)


def test_child_affinity_preserves_parent_affinity():
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    helper = Path(__file__).resolve().parents[1] / "curobo_launcher/affinity.py"
    result = subprocess.run([sys.executable, "-I", str(helper), str(cpu), sys.executable, "-c",
                             "import os; print(sorted(os.sched_getaffinity(0)))"],
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == str([cpu])
    assert os.sched_getaffinity(0) == allowed
