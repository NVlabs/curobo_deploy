#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit per-frame native USB RGB availability to synchronized planning-ESDF timing."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summary(values):
    values = sorted(values)
    def percentile(p):
        position = (len(values) - 1) * p
        low = math.floor(position)
        high = math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)
    return {"median_ms": statistics.median(values), "p95_ms": percentile(.95),
            "p99_ms": percentile(.99), "max_ms": values[-1]}


def audit(path, warmup_seconds=5., minimum_samples=1800, target_ms=10.):
    raw = path.read_bytes()
    # A running recorder can have an incomplete final CSV line.
    complete = raw[:raw.rfind(b'\n') + 1]
    rows = list(csv.DictReader(complete.decode().splitlines()))
    if not rows:
        raise ValueError("No completed camera/ESDF samples")
    rows = [row for row in rows if int(row["camera"]) == 0]
    start = int(rows[0]["usb_rgb_ns"])
    warmed = [row for row in rows if (int(row["usb_rgb_ns"]) - start) * 1.e-9 >= warmup_seconds]
    if not warmed:
        raise ValueError("Still warming up")
    for row in warmed:
        timestamps = [int(row[key]) for key in ("usb_rgb_ns", "inference_done_ns", "esdf_ready_ns")]
        if not 0 < timestamps[0] <= timestamps[1] <= timestamps[2]:
            raise ValueError("Invalid measured endpoint timestamps")
        measured = (timestamps[2] - timestamps[0]) / 1.e6
        if abs(measured - float(row["rgb_to_esdf_ms"])) > 1.e-5:
            raise ValueError("Recorded RGB-to-ESDF value disagrees with endpoint timestamps")
    values = [float(row["rgb_to_esdf_ms"]) for row in warmed]
    violations = [row for row in warmed if float(row["rgb_to_esdf_ms"]) >= target_ms]
    sequence_delta = sum((int(b["sequence"]) - int(a["sequence"])) % (1 << 32)
                         for a, b in zip(warmed, warmed[1:]))
    usb_seconds = (int(warmed[-1]["usb_rgb_ns"]) - int(warmed[0]["usb_rgb_ns"])) * 1.e-9
    ready_seconds = (int(warmed[-1]["esdf_ready_ns"]) - int(warmed[0]["esdf_ready_ns"])) * 1.e-9
    worst = sorted(warmed, key=lambda row: float(row["rgb_to_esdf_ms"]), reverse=True)[:5]
    return {"trace": str(path.resolve()), "trace_snapshot_bytes": len(complete),
            "endpoint": "complete UVC RGB available in userspace -> synchronized robot-excluded planning ESDF",
            "warmup_seconds": warmup_seconds, "warmup_samples": len(rows) - len(warmed),
            "samples": len(warmed), "minimum_samples": minimum_samples,
            "camera_fps_measured": sequence_delta / usb_seconds if usb_seconds else None,
            "esdf_updates_per_second": (len(warmed) - 1) / ready_seconds if ready_seconds else None,
            "camera_frames_without_esdf_update": sequence_delta - (len(warmed) - 1),
            "usb_queue_drops_during_window": int(warmed[-1]["queue_dropped"]) - int(warmed[0]["queue_dropped"]),
            "rgb_to_esdf": summary(values),
            "stages": {key: summary([float(row[key]) for row in warmed]) for key in
                       ("queue_age_ms", "rgb_to_inference_ms", "inference_gpu_ms",
                        "inference_to_mapping_ms", "mapping_to_esdf_ms", "mapping_gpu_ms", "esdf_gpu_ms",
                        "camera_to_esdf_ms", "mapping_input_pack_gpu_ms", "tsdf_gpu_ms")
                       if key in warmed[0]},
            "target_ms": target_ms, "frames_at_or_over_target": len(violations),
            "target_met": len(warmed) >= minimum_samples and not violations,
            "all_samples_including_startup_max_ms": max(float(row["rgb_to_esdf_ms"]) for row in rows),
            "worst_samples": worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--warmup-seconds", type=float, default=5.)
    parser.add_argument("--minimum-samples", type=int, default=1800)
    parser.add_argument("--target-ms", type=float, default=10.)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.trace, args.warmup_seconds, args.minimum_samples, args.target_ms)
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end='')


if __name__ == "__main__":
    main()
