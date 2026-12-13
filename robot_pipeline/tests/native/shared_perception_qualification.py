# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recorded-frame shared-core qualification; no camera or controller is opened."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from robot_pipeline._native_runtime import NativeRuntime
from robot_pipeline.runtime import CudaBufferView
from scenefields.perception import validate_perception_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Directory of recorded left/right NPZ frames",
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((args.bundle / "deployment.json").read_text())
    assert manifest["schema"] == "robot_deploy.deployment/4"
    assets = manifest["assets"]
    camera = manifest["cameras"][0]
    model = validate_perception_bundle(args.bundle / assets["perception"])
    paths = sorted(args.inputs.glob("*.npz"))[:3]
    assert len(paths) == 3
    inputs = []
    for path in paths:
        with np.load(path) as data:
            inputs.append(
                tuple(np.ascontiguousarray(data[k]) for k in ("left", "right"))
            )
    expected = []
    rows = []
    for graph in (False, True):
        runtime = NativeRuntime(
            str(args.bundle / assets["perception"]),
            str(args.bundle / assets["robot"]),
            str(args.bundle / camera["rectification"]),
            graph,
        )

        def run(left, right, active_runtime=runtime):
            active_runtime.reset_tracker()
            active_runtime.reset_depth_history()
            result = active_runtime.infer_rgb(left, right)
            tensors = {
                k: torch.as_tensor(
                    CudaBufferView(v, active_runtime.cuda_stream, active_runtime),
                    device="cuda",
                ).clone()
                for k, v in active_runtime.cuda_buffers["outputs"].items()
                if k
                in (
                    "disparity_fullres",
                    "depth_m",
                    "object_boxes_xyxy",
                    "object_scores",
                    "object_valid_int32",
                    "object_class_ids",
                    "object_mask_roi_probabilities",
                    "robot_boxes_xyxy",
                    "robot_scores",
                    "robot_mask_fullres_probabilities",
                )
            }
            torch.cuda.synchronize()
            arrays = {k: v.cpu().numpy() for k, v in tensors.items()}
            assert all(np.isfinite(v).all() for v in arrays.values())
            return arrays, result["runtime_ms"]

        for index, (left, right) in enumerate(inputs):
            actual, ms = run(left, right)
            if graph:
                for key, value in actual.items():
                    np.testing.assert_allclose(
                        value, expected[index][key], rtol=1e-4, atol=1e-4, err_msg=key
                    )
            else:
                expected.append(actual)
            rows.append(dict(graph=graph, case=paths[index].name, runtime_ms=ms))
        # Changing the right camera must not alter left-camera segmentation.
        original, _ = run(*inputs[0])
        changed, _ = run(inputs[0][0], inputs[1][1])
        for key, value in original.items():
            if key in ("disparity_fullres", "depth_m"):
                continue
            np.testing.assert_allclose(
                value, changed[key], rtol=1e-4, atol=1e-4, err_msg=key
            )
        del run, runtime
        gc.collect()
        torch.cuda.empty_cache()
    report = dict(
        passed=True,
        model=model["model"],
        scope="Three recorded native720p pairs; eager/CUDA Graph equality, right-image segmentation independence, finite outputs; no camera/controller/physical execution",
        rows=rows,
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
