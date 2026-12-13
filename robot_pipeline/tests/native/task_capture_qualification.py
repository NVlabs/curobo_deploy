# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify task-data recording on a recorded bundle without hardware execution."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from robot_pipeline._deployment import Deployment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "deployment.json").read_text())
    assert manifest["source"]["kind"] != "camera", "Use an offline replay bundle"
    owner = Deployment(args.bundle)
    try:
        deadline = time.monotonic() + 60
        while owner.status().frame < 5:
            assert not owner.status().error, owner.status().error
            assert time.monotonic() < deadline, "Replay startup timed out"
            time.sleep(.02)
        assert owner.status().controller.feedback is None
        owner.capture_stereo()
        while True:
            status = owner.status()
            assert not status.error, status.error
            if status.last_stereo_capture:
                directory = Path(status.last_stereo_capture)
                if (directory / "COMPLETE.json").exists():
                    break
            assert time.monotonic() < deadline, "Capture did not commit"
            time.sleep(.02)
        metadata = json.loads((directory / "COMPLETE.json").read_text())
        assert metadata["schema"] == "robot_deploy.task_capture/1"
        assert metadata["event"] == "manual"
        arrays = {}
        for entry in metadata["arrays"]:
            array = np.load(directory / entry["file"], allow_pickle=False)
            assert list(array.shape) == entry["shape"]
            assert array.dtype == np.dtype(entry["dtype"])
            arrays[entry["file"]] = array
        for name in ("camera0_left_rgb_fp16_nchw.npy", "camera0_right_rgb_fp16_nchw.npy",
                     "camera0_depth_m.npy", "camera0_robot_mask_fullres_probabilities.npy",
                     "camera0_robot_link_positions.npy", "scene_voxels.npy",
                     "scene_voxel_semantic_probabilities.npy", "scene_voxel_instance_slots.npy",
                     "scene_tsdf_roi_block_coords.npy", "scene_tsdf_roi_sdf_weight.npy",
                     "scene_tsdf_roi_semantic_sums.npy", "scene_tsdf_roi_semantic_weight.npy"):
            assert name in arrays, f"Missing evidence: {name}"
        raw = arrays["scene_tsdf_roi_sdf_weight.npy"]
        assert raw.ndim == 3 and raw.shape[1:] == (metadata["block_size"] ** 3, 2)
        assert len(raw) == len(arrays["scene_tsdf_roi_block_coords.npy"])
        assert np.isfinite(raw).all() and (raw[..., 1] >= 0).all()
        assert metadata["gather"]["input_voxel_count"] <= len(arrays["scene_voxels.npy"])
        assert metadata["tsdf_generation"] > 0
        assert len(metadata["measured_joints"]) == 7
        print(json.dumps({"capture": str(directory), "arrays": len(arrays),
                          "raw_tsdf_blocks": len(raw), "physical_execution": False}))
    finally:
        owner.stop()


if __name__ == "__main__":
    main()
