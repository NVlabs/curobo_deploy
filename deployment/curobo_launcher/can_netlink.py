# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small Linux rtnetlink client for physical CAN status and bitrate setup.

Uses the Linux UAPI directly; no iproute2 command or copied utility source.
"""
import os
import socket
import struct


def attribute(kind, data):
    size = len(data) + 4
    return struct.pack("=HH", size, kind) + data + bytes((-size) % 4)


def attributes(data):
    result = {}
    while data:
        if len(data) < 4:
            raise ValueError("Truncated netlink attribute")
        size, kind = struct.unpack_from("=HH", data)
        if size < 4 or size > len(data):
            raise ValueError("Invalid netlink attribute length")
        result[kind & 0x3fff] = data[4:size]
        data = data[(size + 3) & ~3:]
    return result


class CanLink:
    def __init__(self, name):
        self.index = socket.if_nametoindex(name)

    def _request(self, kind, flags=0, change=0, extra=b""):
        # RTM_GETLINK / RTM_NEWLINK, NLM_F_REQUEST | NLM_F_ACK.
        body = struct.pack("=BBHiII", socket.AF_UNSPEC, 0, 0, self.index, flags, change) + extra
        sequence = int.from_bytes(os.urandom(4), "little")
        packet = struct.pack("=IHHII", len(body) + 16, kind, 5, sequence, 0) + body
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as client:
            client.settimeout(10)
            client.bind((0, 0))
            client.sendto(packet, (0, 0))
            reply = None
            while True:
                data, sender = client.recvfrom(65536)
                if sender[0] != 0:
                    continue
                while data:
                    if len(data) < 16:
                        raise ValueError("Truncated netlink response")
                    size, message, _, seq, _ = struct.unpack_from("=IHHII", data)
                    if size < 16 or size > len(data):
                        raise ValueError("Invalid netlink response length")
                    payload, data = data[16:size], data[(size + 3) & ~3:]
                    if seq != sequence:
                        continue
                    if message == 2:  # NLMSG_ERROR, including successful ACK.
                        error, = struct.unpack_from("=i", payload)
                        if error:
                            raise OSError(-error, os.strerror(-error))
                        if kind != 18 or reply is not None:
                            return reply
                    elif message == 16:  # RTM_NEWLINK
                        reply = payload
                        if kind == 18:
                            return reply

    def details(self):
        body = self._request(18)
        _, _, _, index, flags, _ = struct.unpack_from("=BBHiII", body)
        if index != self.index:
            raise ValueError("CAN interface changed during query")
        link = attributes(attributes(body[16:]).get(18, b""))  # IFLA_LINKINFO
        kind = link.get(1, b"").rstrip(b"\0").decode("ascii")
        data = attributes(link.get(2, b""))
        state = struct.unpack("=I", data[4])[0] if 4 in data else None
        states = ("ERROR-ACTIVE", "ERROR-WARNING", "ERROR-PASSIVE", "BUS-OFF", "STOPPED", "SLEEPING")
        bitrate = struct.unpack_from("=I", data[1])[0] if 1 in data else None
        return dict(flags=["UP"] if flags & 1 else [], linkinfo=dict(info_kind=kind,
                    info_data=dict(state=states[state] if state is not None and state < len(states) else "UNKNOWN",
                                   bittiming=dict(bitrate=bitrate))))

    def set_up(self, enabled):
        self._request(16, flags=int(enabled), change=1)

    def set_bitrate(self, bitrate):
        # struct can_bittiming: bitrate followed by seven optional timing fields.
        timing = attribute(1, struct.pack("=8I", bitrate, *([0] * 7)))
        info = attribute(1, b"can\0") + attribute(2 | 0x8000, timing)
        self._request(16, extra=attribute(18 | 0x8000, info))
