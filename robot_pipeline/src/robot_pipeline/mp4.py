# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fragmented MP4 for the native NVENC contract: one Annex-B access unit/call.

Single H.264 or 8-bit YUV444 HEVC track, no B frames, microsecond clock. This
is deliberately not a general media framework. Parameter changes and reordered
or nonmonotonic timestamps fail explicitly. One pending frame lets each sample
span the actual time to the next capture, including stalls and dropped frames.
"""
import re
import struct


def box(kind, *payload):
    body = b"".join(payload)
    return struct.pack(">I4s", len(body) + 8, kind.encode("ascii")) + body


def full(kind, version, flags, *payload):
    return box(kind, bytes([version]) + flags.to_bytes(3, "big"), *payload)


def u32(*values):
    return struct.pack(">" + "I" * len(values), *values)


def nal_units(data):
    units = re.split(b"\x00\x00\x00?\x01", data)
    if len(units) < 2 or units[0]:
        raise ValueError("Expected an Annex-B encoded access unit")
    return [unit.rstrip(b"\0") for unit in units[1:] if unit.rstrip(b"\0")]


class _Bits:
    def __init__(self, data):
        self.bits = "".join(f"{value:08b}" for value in data)
        self.position = 0

    def read(self, count):
        if self.position + count > len(self.bits):
            raise ValueError("Truncated video SPS")
        value = int(self.bits[self.position:self.position + count], 2) if count else 0
        self.position += count
        return value

    def ue(self):
        zeros = 0
        while self.read(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid video SPS integer")
        return (1 << zeros) - 1 + self.read(zeros)


def avc_config(sps, pps):
    if len(sps) < 4:
        raise ValueError("Truncated H.264 SPS")
    config = b"\x01" + sps[1:4] + b"\xff\xe1" + struct.pack(">H", len(sps)) + sps
    config += b"\x01" + struct.pack(">H", len(pps)) + pps
    if sps[1] in (100, 110, 122, 144, 244):
        # ISO/IEC 14496-15 high-profile extension. Derive these fields from
        # the SPS rather than assuming an encoder's chroma format/bit depth.
        bits = _Bits(re.sub(b"\x00\x00\x03", b"\x00\x00", sps[4:]))
        bits.ue()  # seq_parameter_set_id
        chroma = bits.ue()
        if chroma == 3:
            bits.read(1)  # separate_colour_plane_flag
        luma_depth, chroma_depth = bits.ue(), bits.ue()
        if chroma > 3 or luma_depth > 7 or chroma_depth > 7:
            raise ValueError("Invalid H.264 SPS chroma format/bit depth")
        config += bytes([0xfc | chroma, 0xf8 | luma_depth, 0xf8 | chroma_depth, 0])
    return config


def hevc_config(sps):
    # HEVC SPS RBSP: header, profile_tier_level, then sequence/chroma/depth.
    bits = _Bits(re.sub(b"\x00\x00\x03", b"\x00\x00", sps[2:]))
    read, ue = bits.read, bits.ue
    read(4)
    layers, nested = read(3), read(1)
    profile = bytes(read(8) for _ in range(12))
    sublayers = [(read(1), read(1)) for _ in range(layers)]
    if layers:
        read((8 - layers) * 2)
    for has_profile, has_level in sublayers:
        if has_profile:
            read(88)
        if has_level:
            read(8)
    ue()  # sps_seq_parameter_set_id
    chroma = ue()
    if chroma == 3:
        read(1)
    ue(), ue()  # luma width, height (the sample entry supplies display size)
    if read(1):
        for _ in range(4):
            ue()
    luma_depth, chroma_depth = ue(), ue()
    if chroma != 3 or luma_depth or chroma_depth:
        raise ValueError("Stereo recording requires 8-bit YUV444 HEVC")
    return (b"\x01" + profile + b"\xf0\x00\xfc" + bytes([0xfc | chroma,
            0xf8 | luma_depth, 0xf8 | chroma_depth]) + b"\x00\x00" +
            bytes([((layers + 1) << 3) | (nested << 2) | 3]))


MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)


class Mp4Writer:
    """Stream compressed packets to recoverable fragments; close flushes the tail."""
    def __init__(self, path, width, height, *, hevc=False, fps=30):
        if not 0 < width <= 65535 or not 0 < height <= 65535 or not 0 < fps <= 1000:
            raise ValueError("Invalid MP4 dimensions/frame rate")
        self.width, self.height, self.hevc = width, height, hevc
        self.duration = round(1_000_000 / fps)
        self.output = path.open("wb")
        self.parameters = {}
        self.pending = None
        self.first_us = None
        self.sequence = 0
        self.initialized = False

    def _header(self):
        types = (32, 33, 34) if self.hevc else (7, 8)
        if any(kind not in self.parameters for kind in types):
            raise ValueError("Initial keyframe is missing video parameter sets")
        if self.hevc:
            config = hevc_config(self.parameters[33]) + bytes([3])
            for kind in types:
                nal = self.parameters[kind]
                config += bytes([0x80 | kind]) + struct.pack(">HH", 1, len(nal)) + nal
            codec, config_box = "hvc1", box("hvcC", config)
        else:
            sps, pps = (self.parameters[kind] for kind in types)
            codec, config_box = "avc1", box("avcC", avc_config(sps, pps))
        sample = box(codec, bytes(6), struct.pack(">H", 1), bytes(16),
            struct.pack(">HH", self.width, self.height), u32(0x480000, 0x480000, 0),
            struct.pack(">H", 1), bytes(32), b"\x00\x18\xff\xff", config_box)
        stbl = box("stbl", full("stsd", 0, 0, u32(1), sample),
            full("stts", 0, 0, u32(0)), full("stsc", 0, 0, u32(0)),
            full("stsz", 0, 0, u32(0, 0)), full("stco", 0, 0, u32(0)))
        dinf = box("dinf", full("dref", 0, 0, u32(1), full("url ", 0, 1)))
        mdia = box("mdia", full("mdhd", 0, 0, u32(0, 0, 1_000_000, 0), b"\x55\xc4\0\0"),
            full("hdlr", 0, 0, u32(0), b"vide", bytes(12), b"NVENC\0"),
            box("minf", full("vmhd", 0, 1, bytes(8)), dinf, stbl))
        trak = box("trak", full("tkhd", 0, 7, u32(0, 0, 1, 0, 0), bytes(16),
            MATRIX, u32(self.width << 16, self.height << 16)), mdia)
        moov = box("moov", full("mvhd", 0, 0, u32(0, 0, 1_000_000, 0, 0x10000),
            b"\x01\x00", bytes(10), MATRIX, bytes(24), u32(2)), trak,
            box("mvex", full("trex", 0, 0, u32(1, 1, 0, 0, 0))))
        self.output.write(box("ftyp", b"isom", u32(0x200), b"isomiso6mp41"))
        self.output.write(moov)
        self.initialized = True

    def write(self, data, timestamp_us, keyframe):
        if self.output.closed:
            raise ValueError("Recording is closed")
        if self.pending and timestamp_us <= self.pending[1]:
            raise ValueError("Non-monotonic video timestamps")
        if not self.initialized and not keyframe:
            raise ValueError("Recording must start with a keyframe")
        units = nal_units(data)
        payload = []
        for nal in units:
            kind = (nal[0] >> 1) & 63 if self.hevc else nal[0] & 31
            parameters = (32, 33, 34) if self.hevc else (7, 8)
            if kind in parameters:
                if len(nal) > 65535:
                    raise ValueError("Video parameter set too large")
                if kind in self.parameters and self.parameters[kind] != nal:
                    raise ValueError("Video parameter sets changed during recording")
                self.parameters[kind] = nal
            elif kind not in ((35, 38) if self.hevc else (9, 12)):
                payload.append(u32(len(nal)) + nal)
        if not payload:
            raise ValueError("Empty encoded video frame")
        if not self.initialized:
            self._header()
            self.first_us = timestamp_us
        if self.pending:
            self._fragment(timestamp_us - self.pending[1])
        self.pending = (b"".join(payload), timestamp_us, keyframe)

    def _fragment(self, duration):
        if not 0 < duration <= 0xffffffff:
            raise ValueError("Video timestamp gap exceeds MP4 sample duration")
        data, timestamp, keyframe = self.pending
        self.sequence += 1
        def fragment(offset):
            return box("moof", full("mfhd", 0, 0, u32(self.sequence)), box("traf",
                full("tfhd", 0, 0x20000, u32(1)),
                full("tfdt", 1, 0, struct.pack(">Q", timestamp - self.first_us)),
                full("trun", 0, 0x701, u32(1, offset, duration, len(data),
                    0x02000000 if keyframe else 0x01010000))))
        moof = fragment(0)
        self.output.write(fragment(len(moof) + 8))
        self.output.write(box("mdat", data))
        self.output.flush()
        self.pending = None

    def close(self):
        if self.output.closed:
            return
        try:
            if self.pending:
                self._fragment(self.duration)
        finally:
            self.output.close()
