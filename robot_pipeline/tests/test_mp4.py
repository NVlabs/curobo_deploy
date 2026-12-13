# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Container contracts: capture gaps, complete fragments and stream errors."""
import struct

import pytest
from robot_pipeline.mp4 import Mp4Writer, avc_config

# Minimal AVC parameter sets; these tests inspect container timing, not decoding.
IDR = bytes.fromhex('0000000167640028ac0000000168ee3c8000000001658884')
P_FRAME = bytes.fromhex('00000001419a80')


def boxes(data):
    while data:
        size, kind = struct.unpack_from('>I4s', data)
        assert 8 <= size <= len(data)
        yield kind, data[8:size]
        data = data[size:]


def test_fragment_timestamps_preserve_gaps_and_close_flushes_tail(tmp_path):
    path = tmp_path / 'video.mp4'
    writer = Mp4Writer(path, 640, 480, fps=25)
    writer.write(IDR, 2000000, True)
    writer.write(P_FRAME, 2040000, False)
    writer.write(P_FRAME, 2500000, False)
    # The file already contains the first two completed, recoverable fragments.
    assert sum(kind == b'mdat' for kind, _ in boxes(path.read_bytes())) == 2
    writer.close()
    writer.close()
    timestamps, durations, flags = [], [], []
    chunks = list(boxes(path.read_bytes()))
    assert [kind for kind, _ in chunks[:2]] == [b'ftyp', b'moov']
    for kind, fragment in chunks:
        if kind != b'moof':
            continue
        traf = next(body for name, body in boxes(fragment) if name == b'traf')
        for name, body in boxes(traf):
            if name == b'tfdt':
                timestamps.append(struct.unpack_from('>Q', body, 4)[0])
            if name == b'trun':
                count, offset, duration, size, flag = struct.unpack_from('>5I', body, 4)
                assert count == 1 and offset == len(fragment) + 16 and size > 0
                durations.append(duration)
                flags.append(flag)
    assert timestamps == [0, 40000, 500000]
    assert durations == [40000, 460000, 40000]
    assert flags == [0x02000000, 0x01010000, 0x01010000]


def test_recording_rejects_missing_idr_and_changed_parameters(tmp_path):
    writer = Mp4Writer(tmp_path/'video.mp4', 640, 480)
    try:
        with pytest.raises(ValueError, match='keyframe'):
            writer.write(P_FRAME, 0, False)
        with pytest.raises(ValueError, match='parameter sets'):
            writer.write(b'\0\0\0\1\x65\x88', 0, True)
        writer.write(IDR, 0, True)
        with pytest.raises(ValueError, match='changed'):
            writer.write(IDR.replace(b'\x64\x00\x28', b'\x64\x00\x29'), 100, True)
        with pytest.raises(ValueError, match='Non-monotonic'):
            writer.write(P_FRAME, 0, False)
    finally:
        writer.close()


def test_close_also_closes_file_on_failed_tail_write(tmp_path):
    writer = Mp4Writer(tmp_path/'video.mp4', 640, 480)
    writer.write(IDR, 0, True)
    writer.output.close()
    # A close after an externally closed stream is idempotent.
    writer.close()
    with pytest.raises(ValueError, match='closed'):
        writer.write(P_FRAME, 1000, False)


@pytest.mark.parametrize("profile,chroma,luma,chroma_depth,expected", [
    (100, 1, 0, 0, bytes.fromhex("fdf8f800")),
    (110, 1, 2, 2, bytes.fromhex("fdfafa00")),
    (244, 3, 0, 0, bytes.fromhex("fff8f800")),
])
def test_high_profile_avcc_contains_sps_chroma_and_depth(profile, chroma, luma, chroma_depth, expected):
    # SPS prefix fields through bit depths; the remaining SPS is irrelevant
    # to this container contract. An independent Exp-Golomb generator supplies it.
    def ue(value):
        binary = f"{value + 1:b}"
        return "0" * (len(binary) - 1) + binary
    bits = ue(0) + ue(chroma) + ("0" if chroma == 3 else "") + ue(luma) + ue(chroma_depth)
    bits += "1"  # RBSP stop bit
    bits += "0" * (-len(bits) % 8)
    sps = bytes([0x67, profile, 0, 40]) + int(bits, 2).to_bytes(len(bits) // 8, "big")
    pps = bytes.fromhex("68ee3c80")
    config = avc_config(sps, pps)
    # Skip the two parameter-set arrays as a consumer does.
    position = 6 + 2 + struct.unpack_from(">H", config, 6)[0]
    assert config[position] == 1
    position += 1
    position += 2 + struct.unpack_from(">H", config, position)[0]
    assert config[position:] == expected


def test_main_profile_avcc_needs_no_high_profile_extension():
    sps, pps = bytes.fromhex("674d0028ac"), bytes.fromhex("68ee3c80")
    config = avc_config(sps, pps)
    assert len(config) == 11 + len(sps) + len(pps)


def test_high_profile_avcc_rejects_truncated_sps():
    with pytest.raises(ValueError, match="Truncated"):
        avc_config(bytes.fromhex("67640028"), bytes.fromhex("68ee3c80"))
