#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export ZED rectification maps for the HD720 capture and full-view 1280x720 inference."""

from __future__ import annotations

import argparse
import configparser
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MAGIC = b"ZEDMAP1\0"
VERSION = 1
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720


@dataclass(frozen=True)
class CaptureMode:
    calibration_suffix: str
    eye_width: int
    height: int


CAPTURE_MODES = {
    "hd720": CaptureMode("HD", 1280, 720),
}


def _camera_matrix(
    parser: configparser.ConfigParser, section_name: str
) -> np.ndarray:
    section = parser[section_name]
    return np.asarray(
        (
            (section.getfloat("fx"), 0.0, section.getfloat("cx")),
            (0.0, section.getfloat("fy"), section.getfloat("cy")),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


def _valid_map(x: np.ndarray, y: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Require samples inside their own eye, not the side-by-side capture."""
    width, height = size
    return (
        np.isfinite(x) & np.isfinite(y)
        & (x >= 0.0) & (x <= width - 1)
        & (y >= 0.0) & (y <= height - 1)
    )


def _resize_projection(projection: np.ndarray, source_size: tuple[int, int]) -> np.ndarray:
    """Resize the full rectified image with the pixel-center convention."""
    sx, sy = OUTPUT_WIDTH / source_size[0], OUTPUT_HEIGHT / source_size[1]
    affine = np.asarray(((sx, 0, (sx - 1) / 2),
                         (0, sy, (sy - 1) / 2), (0, 0, 1)))
    return affine @ projection


def _distortion(section: configparser.SectionProxy) -> np.ndarray:
    return np.asarray(
        (
            section.getfloat("k1", fallback=0.0),
            section.getfloat("k2", fallback=0.0),
            section.getfloat("p1", fallback=0.0),
            section.getfloat("p2", fallback=0.0),
            section.getfloat("k3", fallback=0.0),
        ),
        dtype=np.float64,
    )


def export_maps(factory_config: Path, output: Path, mode_name: str) -> None:
    mode = CAPTURE_MODES[mode_name]
    parser = configparser.ConfigParser(interpolation=None)
    if not parser.read(factory_config):
        raise FileNotFoundError(f"Could not read ZED calibration: {factory_config}")

    left_name = f"LEFT_CAM_{mode.calibration_suffix}"
    right_name = f"RIGHT_CAM_{mode.calibration_suffix}"
    left_section = parser[left_name]
    right_section = parser[right_name]
    stereo = parser["STEREO"]
    left_k = _camera_matrix(parser, left_name)
    right_k = _camera_matrix(parser, right_name)
    rotation_vector = np.asarray(
        (
            stereo.getfloat(f"RX_{mode.calibration_suffix}"),
            stereo.getfloat(f"CV_{mode.calibration_suffix}"),
            stereo.getfloat(f"RZ_{mode.calibration_suffix}"),
        ),
        dtype=np.float64,
    )
    rotation, _ = cv2.Rodrigues(rotation_vector)
    translation_mm = np.asarray(
        (
            -stereo.getfloat("Baseline"),
            stereo.getfloat("TY", fallback=0.0),
            stereo.getfloat("TZ", fallback=0.0),
        ),
        dtype=np.float64,
    )
    translation_mm = translation_mm.reshape(3, 1)
    native_size = (mode.eye_width, mode.height)
    is_fisheye = (
        left_section.get("k4") is not None
        and right_section.get("k4") is not None
        and left_section.get("p1") is None
        and right_section.get("p1") is None
    )
    if is_fisheye:
        left_d = np.asarray(
            [left_section.getfloat(f"k{index}") for index in range(1, 5)],
            dtype=np.float64,
        ).reshape(4, 1)
        right_d = np.asarray(
            [right_section.getfloat(f"k{index}") for index in range(1, 5)],
            dtype=np.float64,
        ).reshape(4, 1)
        left_r, right_r, left_p, right_p, _ = cv2.fisheye.stereoRectify(
            left_k,
            left_d,
            right_k,
            right_d,
            native_size,
            rotation,
            translation_mm,
            flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=native_size,
            balance=0.0,
            fov_scale=1.0,
        )
        left_x, left_y = cv2.fisheye.initUndistortRectifyMap(
            left_k, left_d, left_r, left_p, native_size, cv2.CV_32FC1
        )
        right_x, right_y = cv2.fisheye.initUndistortRectifyMap(
            right_k, right_d, right_r, right_p, native_size, cv2.CV_32FC1
        )
    else:
        left_d = _distortion(left_section)
        right_d = _distortion(right_section)
        left_r, right_r, left_p, right_p, _, _, _ = cv2.stereoRectify(
            left_k,
            left_d,
            right_k,
            right_d,
            native_size,
            rotation,
            translation_mm,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0.0,
            newImageSize=native_size,
        )
        left_x, left_y = cv2.initUndistortRectifyMap(
            left_k, left_d, left_r, left_p, native_size, cv2.CV_32FC1
        )
        right_x, right_y = cv2.initUndistortRectifyMap(
            right_k, right_d, right_r, right_p, native_size, cv2.CV_32FC1
        )

    rectified_intrinsics = left_p[:3, :3].copy()
    left_p = _resize_projection(left_p, native_size)
    right_p = _resize_projection(right_p, native_size)
    make_map = (cv2.fisheye.initUndistortRectifyMap if is_fisheye
                else cv2.initUndistortRectifyMap)
    # Generate directly from the resized projection: no resampling of map grids,
    # no second image pass, and no extra per-frame kernel or host copy.
    left_x, left_y = make_map(left_k, left_d, left_r, left_p,
                              (OUTPUT_WIDTH, OUTPUT_HEIGHT), cv2.CV_32FC1)
    right_x, right_y = make_map(right_k, right_d, right_r, right_p,
                                (OUTPUT_WIDTH, OUTPUT_HEIGHT), cv2.CV_32FC1)
    valid = _valid_map(left_x, left_y, native_size) & _valid_map(right_x, right_y, native_size)
    invalid_samples = int((~valid).sum())
    if not all(np.isfinite(m).all() for m in (left_x, left_y, right_x, right_y)):
        raise ValueError("Non-finite rectification map coordinates")
    calibration = (
        float(left_p[0, 0]),
        float(left_p[1, 1]),
        float(left_p[0, 2]),
        float(left_p[1, 2]),
        abs(stereo.getfloat("Baseline")) / 1000.0,
    )
    header = struct.pack(
        "<8sIIIII5d",
        MAGIC,
        VERSION,
        OUTPUT_WIDTH,
        OUTPUT_HEIGHT,
        mode.eye_width,
        mode.height,
        *calibration,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        handle.write(header)
        for x, y in ((left_x, left_y), (right_x, right_y)):
            handle.write(np.asarray(np.stack((x, y), axis=-1), dtype="<f4").tobytes(order="C"))
    output.with_suffix(".json").write_text(json.dumps({
        "schema": "robot_pipeline.rectification/2", "mode": mode_name,
        "capture_hw": [mode.height, mode.eye_width], "capture_fps": 60, "invalid_output_pixels": invalid_samples,
        "output_hw": [OUTPUT_HEIGHT, OUTPUT_WIDTH],
        "image_transform": "rectify_hd720_full_view",
        "pixel_center_scale_xy": [OUTPUT_WIDTH / mode.eye_width, OUTPUT_HEIGHT / mode.height],
        "rectified_intrinsics": rectified_intrinsics.tolist(),
        "output_intrinsics": left_p[:3, :3].tolist(),
        "left_rectification_rotation": left_r.tolist(),
    }, indent=2) + "\n")
    print(
        f"wrote {output} ({output.stat().st_size} bytes) "
        f"source={2 * mode.eye_width}x{mode.height} "
        f"output={OUTPUT_WIDTH}x{OUTPUT_HEIGHT} full_view_downsample=False "
        f"fx={calibration[0]:.6f} fy={calibration[1]:.6f} "
        f"cx={calibration[2]:.6f} cy={calibration[3]:.6f} invalid_samples={invalid_samples}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-file", type=Path, required=True)
    parser.add_argument("--mode", choices=tuple(CAPTURE_MODES), default="hd720")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    factory_config = args.calibration_file.expanduser().resolve()
    output = args.output
    if output is None:
        output = factory_config.with_name(
            f"{factory_config.stem}_native_{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}.bin"
        )
    export_maps(factory_config, output.expanduser().resolve(), args.mode)


if __name__ == "__main__":
    main()
