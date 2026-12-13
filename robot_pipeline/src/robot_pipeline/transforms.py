# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated robot and camera transform loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def image_rotation_quarters(robot_from_camera) -> int:
    """Clockwise quarter turns that put projected base gravity nearest image down."""
    transform = validate_transform(np.asarray(robot_from_camera).reshape(4, 4))
    x, y = -transform[2, :2]
    return int(np.argmax([y, x, -y, -x]))


def rotate_image_point(x, y, quarters):
    """Rotate normalized image coordinates clockwise, without cropping."""
    for _ in range(quarters % 4):
        x, y = 1. - y, x
    return x, y


def camera_static_obstacles(obstacles, cameras):
    """Place vertical camera posts from the supporting table top to camera height."""
    from copy import deepcopy

    result = deepcopy(obstacles)
    if result["frame"] != "robot_base":
        raise ValueError("Static obstacles must use robot-base coordinates")
    for box in result["cuboids"]:
        if "camera_index" in box:
            camera = cameras[box["camera_index"]]
            pose = validate_transform(np.asarray(camera["robot_from_camera"]).reshape(4, 4))
            box["center"][:2] = pose[:2, 3].tolist()
            table = next(b for b in result["cuboids"] if b["name"] == box["base_obstacle"])
            bottom = table["center"][2] + table["dimensions"][2] / 2
            top = float(pose[2, 3])
            if top <= bottom:
                raise ValueError("Camera must be above its tripod support surface")
            box["center"][2] = (top + bottom) / 2
            box["dimensions"][2] = top - bottom
    return result


def validate_transform(value: Any, label: str = "transform") -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"{label} must be 4x4, got {transform.shape}")
    if not np.isfinite(transform).all():
        raise ValueError(f"{label} contains a non-finite value")
    if not np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0), atol=1.0e-5):
        raise ValueError(f"{label} must have homogeneous last row [0,0,0,1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=5.0e-3):
        raise ValueError(f"{label} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=5.0e-3):
        raise ValueError(f"{label} rotation determinant must be +1")
    return np.ascontiguousarray(transform, dtype=np.float32)


def load_transform(path: str | Path, *, camera_serial: str | None = None) -> np.ndarray:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if resolved.suffix.lower() == ".npy":
        value: Any = np.load(resolved, allow_pickle=False)
    else:
        text = resolved.read_text(encoding="utf-8")
        if resolved.suffix.lower() == ".json":
            value = json.loads(text)
        else:
            import yaml

            value = yaml.safe_load(text)
        if isinstance(value, dict):
            if (camera_serial is not None and "camera_serial" in value
                    and str(value["camera_serial"]) != str(camera_serial)):
                raise ValueError(f"{resolved}: camera serial does not match connected ZED {camera_serial}")
            for key in ("camera_from_base", "T_camera_base", "matrix"):
                if key in value:
                    value = value[key]
                    break
            else:
                raise ValueError(
                    f"{resolved} must contain camera_from_base, T_camera_base, or matrix"
                )
    return validate_transform(value, str(resolved))
