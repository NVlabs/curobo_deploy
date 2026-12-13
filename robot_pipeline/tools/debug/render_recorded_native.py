# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Robo Viz views from a native recorded bundle, without robot commands."""
import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace


class CaptureViewer:
    """Keep render options in memory while omitting the interactive control panel."""
    def __init__(self, viewer):
        self.viewer, self.values = viewer, {}

    def __getattr__(self, name):
        return getattr(self.viewer, name)

    def configure_ui_section(self, *args):
        pass

    def set_ui_defaults(self, values):
        self.values.update(values)

    def add_ui_checkbox(self, key, label, initial_value, **kwargs):
        self.values[key] = initial_value

    def add_ui_slider_float(self, key, label, minimum, maximum, step, initial_value, **kwargs):
        self.values[key] = initial_value

    add_ui_slider_int = add_ui_slider_float

    def add_ui_combo(self, key, label, items, initial_index, **kwargs):
        self.values[key] = initial_index

    def add_ui_button(self, *args, **kwargs):
        pass

    def add_ui_text(self, *args, **kwargs):
        pass

    def set_ui_text(self, *args):
        pass

    def ui_checkbox(self, key):
        return bool(self.values[key])

    def ui_int(self, key):
        return int(self.values[key])

    ui_combo = ui_int

    def ui_float(self, key):
        return float(self.values[key])

    def set_ui_checkbox(self, key, value):
        self.values[key] = value

    set_ui_int = set_ui_checkbox
    set_ui_float = set_ui_checkbox
    set_ui_combo = set_ui_checkbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-capture", type=Path)
    parser.add_argument("--warmup-frames", type=int, default=40)
    parser.add_argument("--hide-controls", action="store_true", help="Capture clean scene views")
    args = parser.parse_args()
    root = args.bundle.resolve()
    manifest_path = root / "deployment.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["source"]["kind"] != "replay":
        parser.error("Rendering requires a recorded replay bundle")
    if args.warmup_frames < 1:
        parser.error("Warmup frames must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    # Keep these offline preferences isolated from the operator's live settings.
    os.environ["ROBOT_PIPELINE_STATE_DIR"] = str(args.output / "viewer_state")
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from robot_pipeline._deployment import Deployment, ExecutionMode
    from robot_pipeline.native_ui import NativeRenderer, NativeViewControls

    import robot_viz

    deployment, viewer, lease = None, None, None
    captures = []
    try:
        deployment = Deployment(root, ExecutionMode.Preview)

        def wait_for(predicate, timeout=120.):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                status = deployment.status()
                if status.error:
                    raise RuntimeError(status.error)
                if predicate(status):
                    return status
                time.sleep(.01)
            raise TimeoutError("Recorded native renderer did not reach the requested state")

        status = wait_for(lambda s: s.ready)
        if status.foundation_stereo:
            raise ValueError("This visualization requires the NN-depth replay variant")
        settings = status.perception
        settings.object_mask, settings.robot_mask = .42, .03
        deployment.set_perception(False, status.detection_regions, settings)
        start_frame = status.frame
        status = wait_for(lambda s: s.frame >= start_frame + args.warmup_frames)
        viewer = robot_viz.Viewer(width=1600, height=1000, title="Robo Viz: recorded NN-depth scene")
        if args.hide_controls:
            viewer = CaptureViewer(viewer)
        controls = NativeViewControls(viewer, status, manifest["assets"])
        renderer = NativeRenderer(viewer, manifest["cameras"], root, manifest["assets"], status.camera_intrinsics)
        operator = SimpleNamespace(plan_kind=None, play_requested=False)
        for key, value in {"draw_3d_boxes": True, "show_3d_labels": True,
                           "show_2d_image": True, "show_masks": True,
                           "show_objects": True, "show_robot_mesh": True,
                           "show_gripper_mesh": False, "show_robot_spheres": False,
                           "show_pose_target": False, "mapping_bounds": False,
                           "mapping_visible": False, "esdf_visible": False,
                           "point_cloud_visible": True, "run": False}.items():
            viewer.set_ui_checkbox(key, value)
        viewer.set_ui_int("point_stride", 1)
        viewer.set_ui_float("point_size", 2.)
        viewer.set_grid_visible(False)
        objects = [o for o in status.objects if o.class_id == 0]
        if not objects:
            raise RuntimeError("No mapped objects in this recorded frame")
        bounds = np.asarray([o.bounds for o in objects])
        center = (bounds[:, :3].min(axis=0) + bounds[:, 3:].max(axis=0)) / 2
        viewer.set_camera(float(center[0]), float(center[1]), .14, 1.5, -1.22, .62)
        viewer.set_ui_text("status", "OFFLINE REPLAY | NN depth | recorded calibration | no robot commands")
        viewer.set_ui_text("objects", ", ".join(str(o.id) for o in objects))
        viewer.set_ui_text("depth_status", "NN depth; FoundationStereo disabled")

        def capture(name, title, mapping, esdf, points, mode=0, pitch=.62):
            nonlocal status, lease
            viewer.set_ui_checkbox("mapping_visible", mapping)
            viewer.set_ui_checkbox("esdf_visible", esdf)
            viewer.set_ui_checkbox("point_cloud_visible", points)
            viewer.set_ui_combo("mapping_display_mode", mode)
            viewer.set_ui_combo("esdf_axis", 2)
            # The ESDF is a horizontal metric slice through the detected objects.
            # The qualified native mapper's ESDF grid is 2 cm (TSDF is finer).
            spacing = .02
            lower_z = status.volume_origin[2] - status.esdf_shape[2] * spacing / 2
            slice_z = .08
            index = int(np.clip(round((slice_z - lower_z) / spacing - .5), 0, status.esdf_shape[2] - 1))
            viewer.set_ui_int("esdf_position", round(index * 100 / (status.esdf_shape[2] - 1)))
            viewer.set_ui_float("esdf_distance_range", .20)
            previous = deployment.acquire_view()
            previous_pointer = previous.buffers()["voxels"]["ptr"]
            revision = status.view_revision
            controls.update_view(deployment)
            status = wait_for(lambda s: s.view_revision > revision)
            # The settings acknowledgement precedes publication. Retain the old
            # lease and wait for its replacement before capturing new colors.
            end = time.monotonic() + 30.
            while time.monotonic() < end:
                lease = deployment.acquire_view()
                if lease and lease.buffers()["voxels"]["ptr"] != previous_pointer:
                    break
                time.sleep(.01)
            else:
                raise TimeoutError("Updated native display lease unavailable")
            previous = None
            renderer.render(lease, 0, status, controls, operator)
            viewer.set_camera(float(center[0]), float(center[1]), .14, 1.5, -1.22, pitch)
            for _ in range(4):
                if not viewer.render():
                    raise RuntimeError("Recorded viewer closed before capture")
            path = args.output / name
            Image.fromarray(viewer.capture_rgba()).convert("RGB").save(path)
            captures.append({"path": path.name, "title": title, "frame": status.frame,
                             "boxes_3d": len(renderer.detection_tracks), "objects": len(objects),
                             "tsdf_voxels": lease.buffers()["voxels"]["shape"][0],
                             "esdf_slice_cells": lease.buffers()["slice_voxels"]["shape"][0],
                             "esdf_slice_index": status.view.slice_index, "esdf_range_m": status.view.slice_range})

        capture("01_detected_objects_3d.png", "Detected objects: 3D boxes and RGB points", False, False, True)
        capture("02_tsdf_instances_rgb.png", "TSDF: object instances and RGB", True, False, False, mode=5)
        capture("03_esdf_slice.png", "ESDF: horizontal clearance slice over RGB TSDF", True, True, False, pitch=.98)
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font = ImageFont.truetype(font_path, 25)
        sheet = Image.new("RGB", (2400, 570), (245, 246, 249))
        draw = ImageDraw.Draw(sheet)
        titles = ["Detected objects: 3D boxes", "TSDF: instances + RGB", "ESDF: clearance slice"]
        for i, (record, title) in enumerate(zip(captures, titles)):
            with Image.open(args.output / record["path"]) as panel:
                panel = panel.resize((800, 500), getattr(Image, "Resampling", Image).LANCZOS)
                sheet.paste(panel, (i * 800, 65))
            draw.text((i * 800 + 18, 20), title, font=font, fill=(30, 36, 48))
        sheet.save(args.output / "robo_viz_recorded_overview.png")
        metadata = dict(bundle=str(root), bundle_identity=manifest["identity"],
                        source_capture=str(args.source_capture) if args.source_capture else None,
                        depth_source="nn", foundation_stereo=False, execution_mode="Preview",
                        renderer="Robo Viz with NativeRenderer and native Deployment replay",
                        physical_execution=False, controls_visible=not args.hide_controls, panels=captures,
                        detection_thresholds={k: getattr(status.perception, k) for k in
                                             ("object_score", "robot_score", "object_mask", "robot_mask")})
        (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2), flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        lease = None
        if deployment is not None:
            deployment.stop()
        deployment = None
        gc.collect()


if __name__ == "__main__":
    main()
