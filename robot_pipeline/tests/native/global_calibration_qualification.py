# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify camera-free FK and no-prior inference on recorded RGB; no hardware."""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.extension_dir))
    from _native_runtime import NativeRuntime

    manifest = json.loads((args.bundle / "deployment.json").read_text())
    assets = manifest["assets"]
    parameters = [
        str(args.bundle / assets["perception"]),
        str(args.bundle / assets["robot"]),
        str(args.bundle / manifest["cameras"][0]["rectification"]),
    ]
    with np.load(args.input) as data:
        left, right = (np.ascontiguousarray(data[k]) for k in ("left", "right"))
    q = np.zeros(7, dtype=np.float32)
    moved = q.copy()
    moved[1] = 0.3
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = 1
    expected = []
    rows = []
    for graph in (False, True):
        runtime = NativeRuntime(*parameters, graph)
        c = runtime.calibration
        intrinsics = np.array([c[k] for k in ("fx", "fy", "cx", "cy")], dtype=np.float32)

        def fk():
            descriptor = runtime.cuda_buffers["outputs"]["robot_link_positions"]

            class View:
                __cuda_array_interface__ = dict(
                    shape=tuple(descriptor["shape"]), typestr="<f4",
                    data=(descriptor["ptr"], False), version=3,
                    stream=runtime.cuda_stream,
                )

            return torch.as_tensor(View(), device="cuda").cpu().numpy().copy()

        results, poses = [], []
        for joints, pose in ((q, transform), (q, None), (moved, None), (None, None), (q, transform)):
            runtime.reset_tracker()
            runtime.reset_depth_history()
            result = runtime.infer_rgb(left, right, joints, pose, intrinsics if pose is not None else None)
            prior = joints is not None and pose is not None
            assert result["robot_prior_mode"] == ("with_prior" if prior else "without_prior")
            assert result["robot_sphere_mask_active"] == prior
            assert result["robot_score_kind"] == ("roi_validity" if prior else "detection_confidence")
            arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
            assert all(np.isfinite(v).all() for v in arrays.values())
            if not prior:
                # Disabled projection leaves every pixel eligible for detection.
                assert (runtime.robot_sphere_mask_fullres() == 1).all()
            poses.append(fk())
            results.append(arrays)
        np.testing.assert_allclose(poses[0], poses[1], atol=1e-6)
        assert np.max(np.abs(poses[1] - poses[2])) > 0.01
        for k in results[1]:
            np.testing.assert_allclose(results[1][k], results[2][k], atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(results[1][k], results[3][k], atol=1e-4, rtol=1e-4)
        if graph:
            for actual, reference in zip(results, expected):
                for k in actual:
                    np.testing.assert_allclose(actual[k], reference[k], atol=1e-4, rtol=1e-4, err_msg=k)
        else:
            expected = results
        for invalid in (np.zeros(6, dtype=np.float32), np.full(7, np.nan, dtype=np.float32)):
            try:
                runtime.infer_rgb(left, right, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid joints accepted without a camera pose")
        rows.append(dict(cuda_graph=graph, camera_free_fk=True, no_prior_parity=True))
        del fk, runtime
        gc.collect()
        torch.cuda.empty_cache()
    runtime = NativeRuntime(*parameters, True, True)
    try:
        runtime.infer_rgb(left, right, q)
    except ValueError:
        pass
    else:
        raise AssertionError("Prior-only runtime accepted a missing camera pose")
    report = dict(passed=True, scope="Recorded RGB on GPU; no camera/controller opened", rows=rows)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
