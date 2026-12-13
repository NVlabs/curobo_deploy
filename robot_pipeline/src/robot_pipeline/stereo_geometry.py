# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline stereo rectification for asset preparation and obstacle previews."""
import configparser

import cv2
import numpy as np


def rectification(factory_file, mode="HD", *, output_size=None, crop=True):
    config = configparser.ConfigParser()
    if not config.read(factory_file):
        raise FileNotFoundError(factory_file)
    size = {"2K": (2208, 1242), "FHD": (1920, 1080), "HD": (1280, 720), "VGA": (672, 376)}[mode]
    target_size = size if output_size is None else tuple(output_size)
    cameras = [config[f"{side}_CAM_{mode}"] for side in ("LEFT", "RIGHT")]
    k = [np.array([[s.getfloat("fx"), 0, s.getfloat("cx")],
                   [0, s.getfloat("fy"), s.getfloat("cy")], [0, 0, 1]]) for s in cameras]
    stereo = config["STEREO"]
    r = cv2.Rodrigues(np.array([stereo.getfloat(f"{key}_{mode}") for key in ("RX", "CV", "RZ")]))[0]
    t = np.array([-stereo.getfloat("Baseline"), stereo.getfloat("TY", fallback=0),
                  stereo.getfloat("TZ", fallback=0)]) / 1000
    fisheye = all("k4" in s and "p1" not in s for s in cameras)
    if fisheye:
        d = [np.array([s.getfloat(f"k{i}") for i in range(1, 5)]) for s in cameras]
        r1, r2, p1, p2, _ = cv2.fisheye.stereoRectify(
            k[0], d[0], k[1], d[1], size, r, t, flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=target_size, balance=0, fov_scale=1)
        make_map = cv2.fisheye.initUndistortRectifyMap
    else:
        d = [np.array([s.getfloat(key, fallback=0) for key in ("k1", "k2", "p1", "p2", "k3")]) for s in cameras]
        r1, r2, p1, p2, *_ = cv2.stereoRectify(k[0], d[0], k[1], d[1], size, r, t,
                                               flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
                                               newImageSize=target_size)
        make_map = cv2.initUndistortRectifyMap
    maps = [make_map(ki, di, ri, pi, target_size, cv2.CV_32FC1)
            for ki, di, ri, pi in zip(k, d, (r1, r2), (p1, p2))]
    valid = np.ones(target_size[::-1], bool)
    for x, y in maps:
        valid &= np.isfinite(x) & np.isfinite(y) & (x >= 1) & (y >= 1) & (x < size[0]-2) & (y < size[1]-2)
    # Common centered crop, preserving original pixel density (no fake upsampling).
    x0 = y0 = 0
    x1, y1 = target_size
    while crop and not valid[y0:y1, x0:x1].all():
        x0 += 2; x1 -= 2; y0 += 1; y1 -= 1
        if x1-x0 < target_size[0]//2 or y1-y0 < target_size[1]//2:
            raise ValueError("No adequate common stereo crop")
    maps = [(x[y0:y1, x0:x1].copy(), y[y0:y1, x0:x1].copy()) for x, y in maps]
    intrinsics = p1[:3, :3].copy()
    intrinsics[0, 2] -= x0
    intrinsics[1, 2] -= y0
    return maps, intrinsics, abs(float(p2[0, 3] / p2[0, 0])), r1, (x0, y0, x1-x0, y1-y0)
