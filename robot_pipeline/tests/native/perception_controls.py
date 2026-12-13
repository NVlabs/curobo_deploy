# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recorded GPU checks for depth selection, region edits, and rotated leases."""
import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.prefix))
    import torch
    from robot_pipeline._deployment import Deployment, PerceptionSettings, ViewSettings
    from robot_pipeline.runtime import CudaBufferView

    def wait(d, predicate, label, allow_error=False):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            s = d.status()
            if s.error and not allow_error:
                raise AssertionError(f"{label}: {s.error}")
            if predicate(s):
                return s
            time.sleep(.01)
        raise AssertionError(f"Deadline: {label}")

    with tempfile.TemporaryDirectory(prefix="native-perception-controls-") as temporary:
        root = Path(temporary) / "bundle"
        shutil.copytree(args.bundle, root, copy_function=os.link,
                        ignore=shutil.ignore_patterns("records"))
        manifest = root / "deployment.json"
        j = json.loads(manifest.read_text())
        assert j["source"]["kind"] == "replay", "Only recorded input is allowed"
        manifest.unlink()  # Keep the qualified source manifest immutable.
        j["depth_source"] = "nn"
        manifest.write_text(json.dumps(j))
        d = Deployment(root)
        try:
            s = wait(d, lambda s: s.ready and s.frame >= 5, "NN startup")
            assert not s.controller.feedback and s.retiming_enabled
            _s2 = wait(d, lambda s2: s2.scene_generation >= s.scene_generation + 5, "NN live mapping")
            lease = d.acquire_view()
            for image in lease.buffers()["images"]:
                original = torch.as_tensor(CudaBufferView(image["rgba"], 1, lease), device="cuda")
                rotated = torch.as_tensor(CudaBufferView(image["rgba_clockwise"], 1, lease), device="cuda")
                quarters = image["rotation_quarters"]
                assert torch.equal(rotated, torch.rot90(original, -quarters, (0, 1)))
            del lease, original, rotated
            for bad in ([], [[1., -.1, 0., 1., 0., 1., 1.]] * (2 * s.camera_count)):
                try:
                    d.set_perception(bad)
                except (ValueError, RuntimeError):
                    pass
                else:
                    raise AssertionError("Malformed regions accepted")
            rows = s.detection_regions
            # Mask thresholds change the actual rotated pixel labels, not just widgets.
            settings = PerceptionSettings()
            for field in ("object_score", "robot_score", "object_mask", "robot_mask", "robot_dilation", "decay", "minimum_weight"):
                setattr(settings, field, getattr(s.perception, field))
            settings.object_mask = settings.robot_mask = 1.
            d.set_perception(rows, settings)
            _high = wait(d, lambda s: s.ready and s.phase == "observing" and s.perception.object_mask == 1., "High mask thresholds")
            lease = d.acquire_view()
            for image in lease.buffers()["images"]:
                mask = torch.as_tensor(CudaBufferView(image["mask_clockwise"], 1, lease), device="cuda").long()
                expected = (1280, 720) if image["rotation_quarters"] % 2 else (720, 1280)
                assert tuple(mask.shape) == expected and not torch.any(mask)
            del lease, mask
            settings.object_mask, settings.robot_mask = .42, .03
            settings.object_score = 1.
            d.set_perception(rows, settings)
            high_score = wait(d, lambda s: s.ready and s.phase == "observing" and s.perception.object_score == 1., "High detection score")
            assert not any(o.class_id == 0 for o in high_score.objects), "Score did not remove objects"
            settings.object_score = s.perception.object_score
            d.set_perception(rows, settings)
            low = wait(d, lambda s: s.ready and s.phase == "observing" and abs(s.perception.object_mask - .42) < 1.e-6 and
                       s.perception.object_score < 1., "Restore saved thresholds")
            lease = d.acquire_view()
            labels = []
            for image in lease.buffers()["images"]:
                mask = torch.as_tensor(CudaBufferView(image["mask_clockwise"], 1, lease), device="cuda").long()
                labels.extend(torch.unique(mask).cpu().tolist())
            assert any(label >= 2 for label in labels), "Restored mask thresholds produced no objects"
            del lease, mask
            # Display-only recoloring/slicing must not integrate or change collision generations.
            view = low.view
            view.integrate, view.mode, view.slice_axis = False, 0, 2
            view.slice_index = low.esdf_shape[2] // 2
            d.set_view(view)
            frozen = wait(d, lambda s: not s.view.integrate and s.view.mode == 0, "Pause live integration")
            frozen = wait(d, lambda s: s.frame >= frozen.frame + 3, "Drain view update")
            lease = d.acquire_view()
            rgb = torch.as_tensor(CudaBufferView(lease.buffers()["voxel_rgba"], 1, lease), device="cuda").clone()
            del lease
            view.mode = 1
            d.set_view(view)
            colored = wait(d, lambda s: s.view.mode == 1 and s.frame >= frozen.frame + 3, "Semantic TSDF colors")
            assert colored.scene_generation == frozen.scene_generation
            lease = d.acquire_view()
            semantic = torch.as_tensor(CudaBufferView(lease.buffers()["voxel_rgba"], 1, lease), device="cuda").clone()
            assert rgb.shape == semantic.shape and not torch.equal(rgb, semantic), "TSDF mode did not recolor"
            del lease, rgb, semantic
            for axis in range(3):
                view.slice_axis, view.slice_index = axis, low.esdf_shape[axis] // 2
                before = d.status().frame
                d.set_view(view)
                wait(d, lambda s: s.view.slice_axis == axis and s.frame >= before + 2, "ESDF slice axis")
                lease = d.acquire_view()
                shape = lease.buffers()["slice_voxels"]["shape"]
                expected = 1
                for other in range(3):
                    if other != axis: expected *= low.esdf_shape[other]
                assert shape == (expected, 4), (axis, shape, expected)
                del lease
            bad = ViewSettings()
            bad.mode = 6
            try:
                d.set_view(bad)
            except (ValueError, RuntimeError):
                pass
            else:
                raise AssertionError("Malformed display settings accepted")
            view.integrate = True
            d.set_view(view)
            current = wait(d, lambda s: s.ready and s.phase == "observing", "NN live scene")
            assert current.objects, "Recorded neural-depth scene has no object to prepare"
            prepared = None
            for attempt in range(6):
                token = d.prepare_pick(next(o.id for o in current.objects if o.class_id == 0))
                result = wait(d, lambda s: s.pending_plan == token or bool(s.error),
                              "Retimed preparation", allow_error=True)
                if result.pending_plan == token:
                    prepared = result
                    break
                print(f"rejected_attempt={attempt + 1} reason={result.error}", flush=True)
            assert prepared is not None, "No recorded object produced a retimed plan in six attempts"
            wait(d, lambda s: s.frame >= prepared.frame + 10, "Prepared scene freeze")
            assert d.status().pending_plan == token
            view.mode = 5
            d.set_view(view)
            wait(d, lambda s: s.view.mode == 5 and s.frame >= prepared.frame + 15,
                 "Display preserves prepared token")
            assert d.status().pending_plan == token
            # Exclude the original detections and rebuild, rather than retaining stale IDs.
            excluded = [list(row) for row in rows]
            for camera in range(s.camera_count):
                excluded[2 * camera] = [1., 0., 0., .001, 0., .001, .001, 0., .001]
            d.set_perception(excluded)
            assert d.status().pending_plan == 0
            nn = wait(d, lambda s: s.ready and not s.pending_plan,
                      "NN restore and region rebuild")
            assert not any(o.class_id == 0 for o in nn.objects), "Region retained excluded object IDs"
            nn2 = wait(d, lambda s: s.scene_generation >= nn.scene_generation + 5, "NN restored mapping")
            print(json.dumps({"passed": True, "cameras": s.camera_count,
                              "gravity_aligned_pixels_exact": True, "region_rebuild": True,
                              "prepared_token_invalidated": True,
                              "neural_depth_only": True,
                              "retiming_enabled": nn2.retiming_enabled,
                              "thresholds_functional": True, "tsdf_recolor": True,
                              "esdf_axes": True, "display_preserves_plan": True,
                              "physical_execution": False}))
        finally:
            d.stop()
            del d
            gc.collect()


if __name__ == "__main__":
    main()
