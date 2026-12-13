#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create/bring up a virtual CAN test interface using Linux rtnetlink.

Run explicitly with administrator privileges, after provisioning kernel vcan
support. Existing physical CAN devices are rejected. No motor frames are sent.
"""
import argparse
import os
import re
import socket
import struct


def attr(kind, data):
    size = 4 + len(data)
    return struct.pack("=HH", size, kind) + data + bytes((-size) % 4)


def attrs(data):
    result = {}
    while data:
        if len(data) < 4:
            raise ValueError("Truncated netlink attributes")
        size, kind = struct.unpack_from("=HH", data)
        if size < 4 or size > len(data):
            raise ValueError("Invalid netlink attribute")
        result[kind & 0x3fff] = data[4:size]
        data = data[(size + 3) & ~3:]
    return result


def request(kind, index=0, flags=0, change=0, extra=b"", create=False):
    body = struct.pack("=BBHiII", 0, 0, 0, index, flags, change) + extra
    sequence = int.from_bytes(os.urandom(4), "little")
    header = struct.pack("=IHHII", len(body) + 16, kind, 5 | (0x600 if create else 0), sequence, 0)
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as client:
        client.settimeout(10)
        client.bind((0, 0))
        client.sendto(header + body, (0, 0))
        while True:
            data, sender = client.recvfrom(65536)
            if sender[0]:
                continue
            while data:
                if len(data) < 16:
                    raise ValueError("Truncated netlink message")
                size, message, _, seq, _ = struct.unpack_from("=IHHII", data)
                if size < 16 or size > len(data):
                    raise ValueError("Invalid netlink message")
                payload, data = data[16:size], data[(size + 3) & ~3:]
                if seq != sequence:
                    continue
                if message == 2:
                    error, = struct.unpack_from("=i", payload)
                    if error:
                        raise OSError(-error, os.strerror(-error))
                    return None
                if kind == 18 and message == 16:
                    return payload


def setup(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}", name):
        raise ValueError("Invalid interface name")
    try:
        index = socket.if_nametoindex(name)
    except OSError:
        request(16, extra=attr(3, name.encode() + b"\0") + attr(18 | 0x8000, attr(1, b"vcan\0")), create=True)
        index = socket.if_nametoindex(name)
    link = request(18, index)
    info = attrs(attrs(link[16:]).get(18, b""))
    if info.get(1, b"").rstrip(b"\0") != b"vcan":
        raise ValueError("Refusing to change an existing non-vcan interface")
    request(16, index, flags=1, change=1)
    print(f"{name}: virtual CAN UP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", nargs="?", default="vcan0")
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error("Administrator privileges are required")
    try:
        setup(args.interface)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}; ensure kernel vcan support is provisioned\n")


if __name__ == "__main__":
    main()
