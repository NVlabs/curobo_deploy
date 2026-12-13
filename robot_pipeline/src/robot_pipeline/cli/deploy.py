# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional Viz UI for the native Deployment owner."""
import argparse
import json
import signal
import time
from pathlib import Path

from robot_pipeline.transforms import image_rotation_quarters, rotate_image_point


class DetectionRegionControl:
    """Edit the displayed camera; runtime and saved polygons stay unrotated."""
    def __init__(self, viewer, cameras, rows):
        if len(rows) != len(cameras):
            raise ValueError("One object region is required per camera")
        self.viewer, self.cameras = viewer, cameras
        self.rotations = [image_rotation_quarters(c["robot_from_camera"])
                          if "robot_from_camera" in c else 1 for c in cameras]
        self.rows = [list(row) for row in rows]
        from robot_pipeline.viewer_defaults import REGION_DEFAULTS_PATH
        from robot_pipeline.viewer_settings import SETTINGS_PATH
        saved = json.loads(REGION_DEFAULTS_PATH.read_text()) if REGION_DEFAULTS_PATH.exists() else {}
        preferences = json.loads(SETTINGS_PATH.read_text()).get("values", {}) if SETTINGS_PATH.exists() else {}
        for index, camera in enumerate(cameras):
            region = saved.get(str(camera["identity"]))
            if region and "polygon" in region:
                self.rows[index] = [float(region["enabled"]),
                                        *(v for point in region["polygon"] for v in point)]
        self.camera = 0
        self.drawing = False
        self.draw_previous = None
        self.transaction = None
        viewer.configure_ui_section("Detection region", "Detect", 105, True)
        viewer.add_image_region("objects_region", "Objects", 0, 1, (185, 125, 235, 255))
        viewer.add_ui_checkbox("restrict_region", "Restrict object detection", False,
                               section="Detection region")
        viewer.add_ui_checkbox("show_region", "Show region", bool(preferences.get("show_region", True)), section="Detection region")
        viewer.add_ui_button("draw_region", "Draw region on RGB", section="Detection region")
        viewer.add_ui_button("reset_region", "Reset region", section="Detection region")
        viewer.add_ui_text("region_help", "", "Click vertices; Enter closes; Esc cancels. Completed edits apply and save while idle.",
                           section="Detection region")
        self._show()

    def _show(self):
        row = self.rows[self.camera]
        self.viewer.set_image_region("objects_region",
                                     [rotate_image_point(x, y, self.rotations[self.camera])
                                      for x, y in zip(row[1::2], row[2::2])])
        self.viewer.set_ui_checkbox("restrict_region", bool(row[0]))

    def _read(self):
        polygon = self.viewer.image_region("objects_region")
        self.rows[self.camera] = [float(self.viewer.ui_checkbox("restrict_region")),
                                     *(value for u, v in polygon for value in
                                       rotate_image_point(u, v, -self.rotations[self.camera]))]

    def tick(self, camera):
        if self.drawing and not self.viewer.image_region_editing():
            polygon = self.viewer.image_region("objects_region")
            if polygon == self.draw_previous[0]:
                self.viewer.set_ui_checkbox("restrict_region", self.draw_previous[1])
        self._read()
        if camera != self.camera:
            self.camera = camera
            self._show()
        if self.viewer.consume_ui_button("reset_region"):
            self.viewer.reset_image_region("objects_region")
            self.viewer.set_ui_checkbox("restrict_region", False)
        if self.viewer.consume_ui_button("draw_region"):
            self.draw_previous = (self.viewer.image_region("objects_region"),
                                  self.viewer.ui_checkbox("restrict_region"))
            self.viewer.set_ui_checkbox("restrict_region", True)
            self.viewer.begin_image_region("objects_region")
        self.drawing = self.viewer.image_region_editing()
        self.viewer.set_image_regions_visible(self.viewer.ui_checkbox("show_region"))
        self._read()
        return self.rows if self.transaction is None else self.transaction

    def begin_edit(self):
        from copy import deepcopy
        self.transaction = deepcopy(self.rows)

    def cancel_edit(self):
        if self.transaction is not None:
            self.rows, self.transaction = self.transaction, None
        self.viewer.cancel_image_region()
        self.drawing = False
        self._show()

    def commit_edit(self, rows):
        from copy import deepcopy
        self.rows, self.transaction = deepcopy(rows), None
        self.save(rows)
        self._show()

    def save(self, rows):
        from robot_pipeline.viewer_defaults import save_object_region
        for camera, data in zip(self.cameras, rows[::2]):
            save_object_region(camera["identity"], list(zip(data[1::2], data[2::2])), bool(data[0]))


from robot_pipeline.native_ui import (
    NativeOperatorControls,
    NativeRenderer,
    NativeViewControls,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--record-task-data", action="store_true",
                        help="Record raw stereo, task data, and attachment snapshots")
    parser.add_argument("--web", action="store_true", help="Serve the GPU-rendered viewer over HTTP")
    parser.add_argument("--web-host", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=8090)
    parser.add_argument("--no-present", action="store_true", help="Render to the FBO without desktop swaps")
    args = parser.parse_args()
    import robot_viz
    from robot_pipeline._deployment import Deployment, ExecutionMode
    manifest = args.bundle / "deployment.json" if args.bundle.is_dir() else args.bundle
    manifest_data = json.loads(manifest.read_text())
    owner_cpu = manifest_data["source"].get("gpu_owner_cpu", -1)
    if owner_cpu >= 0:
        import os
        allowed = os.sched_getaffinity(0)
        if owner_cpu not in allowed or len(allowed) < 2:
            raise RuntimeError("GPU owner CPU must be reserved within the launcher's allowed CPUs")
        os.sched_setaffinity(0, allowed - {owner_cpu})
    deployment = Deployment(args.bundle, ExecutionMode.Execute if args.execute else ExecutionMode.Preview)
    viewer = robot_viz.Viewer(width=1280, height=720, title="Pick and Place")
    viewer.set_camera(0., 0., .2, 2.5, .75, .65)
    initial = deployment.status()
    cameras, assets = manifest_data["cameras"], manifest_data["assets"]
    controls = NativeViewControls(viewer, initial, assets)
    if args.record_task_data:
        viewer.set_ui_checkbox("record_data", True)
    regions = DetectionRegionControl(viewer, cameras, initial.detection_regions)
    operator = NativeOperatorControls(viewer, deployment, controls, regions, initial)
    from robot_pipeline.operator_ui import OperatorWorkspace
    workspace = OperatorWorkspace(viewer, deployment, operator, regions)
    renderer = NativeRenderer(viewer, cameras, manifest.parent, assets, initial.camera_intrinsics)
    from robot_viz.web import BrowserViewer, SharedFrameEncoder
    browser = BrowserViewer(args.web_host, args.web_port, fps=30) if args.web else None
    if browser:
        print(f"Viewer: {browser.url}", flush=True)
    encoder = SharedFrameEncoder(viewer)
    next_frame = time.monotonic()
    running = True
    def stop_viewer(signum, frame):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop_viewer)
    signal.signal(signal.SIGINT, stop_viewer)
    lease = None
    operator_error = ""
    try:
        while running and viewer.is_open():
            if browser:
                browser.apply_events(viewer)
            status = deployment.status()
            camera = viewer.ui_int("camera") if len(cameras) > 1 else 0
            rows = regions.tick(camera)
            try:
                if viewer.consume_ui_button("op_stop"):
                    for key in operator.STOP_BUTTONS + operator.BUTTONS:
                        viewer.consume_ui_button(key)
                    action = "operator_stop"
                else:
                    action = operator.tick(status, rows)
                workspace_action = workspace.tick(status, action)
                action = workspace_action or action
                if action:
                    operator_error = ""
                operator.acknowledge(status)
                if (not action and operator.restore_settings(status, rows) and
                        operator.apply_live_edits(status, rows)):
                    action = "settings"
                    operator_error = ""
                selection = viewer.poll_selection()
                if workspace.debug and selection and not action and operator.restored and not status.active and not viewer.ui_checkbox("drop_edit"):
                    object_id = None
                    if selection.type == robot_viz.SelectionType.MASK2D and 2 <= selection.index < 0xffffffff:
                        object_id = selection.index - 2
                    elif selection.type == robot_viz.SelectionType.BOX2D:
                        object_id = renderer.resolve_box(camera, selection.index)
                    else:
                        detection = viewer.resolve_detection_selection(selection)
                        if detection:
                            object_id = detection["track_id"]
                        elif selection.type == robot_viz.SelectionType.VOXEL:
                            point = selection.world_position
                            candidates = [o for o in status.objects if o.class_id == 0 and
                                all(o.bounds[i] - .01 <= point[i] <= o.bounds[i + 3] + .01 for i in range(3))]
                            if len(candidates) == 1:
                                object_id = candidates[0].id
                    if object_id is not None:
                        if any(o.id == object_id and o.class_id == 0 for o in status.objects):
                            operator.prepare_pick(object_id, status)
                            operator_error = ""
                        else:
                            operator_error = "Clicked detection has no mapped object yet; wait for the map."
            except (ValueError, RuntimeError, OSError) as error:
                operator_error = str(error)
                workspace.message = str(error)
            # View controls remain usable when a task/configuration request is
            # rejected. An operator error must not skip display updates.
            try:
                controls.update_view(deployment)
            except (ValueError, RuntimeError, OSError) as error:
                operator_error = str(error)
            viewer.set_ui_text("status", operator_error or status.error or
                               f"{status.phase} | {status.mode.name} | retiming on | plan {status.pending_plan}")
            viewer.set_ui_text("objects", ", ".join(str(o.id) for o in status.objects if o.class_id == 0))
            viewer.set_ui_text("task_active_speed", f"{status.speeds.arm:.2f}x arm; {status.speeds.grasp_insertion:.2f}x insertion/lift multiplier")
            if status.camera_fps and status.rgb_to_esdf_ms >= 0:
                viewer.set_ui_text("latency", f"{status.rgb_to_esdf_ms:.2f} ms (last map) | camera {status.camera_fps} fps | target <10 ms")
            current = deployment.acquire_view()
            if current:
                lease = current
                try:
                    renderer.render(lease, camera, status, controls, operator)
                    workspace.render(status)
                except (ValueError, RuntimeError) as error:
                    operator_error = f"Display: {error}"
            try:
                if status.ready and operator.restored and operator.pending_perception is None:
                    controls.save(status, writer=deployment.save_settings)
            except OSError as error:
                operator_error = f"Could not save viewer settings: {error}"
            viewer.render(present=not args.no_present)
            encoder.begin_frame(force_idr=bool(browser and browser.needs_keyframe))
            operator.record_video(status, capture=encoder)
            if browser:
                browser.publish(encoder)
            # Application cadence keeps UI responsive without busy-spinning
            # when desktop vsync is disabled (including monitor-off streaming).
            next_frame += 1 / 60
            now = time.monotonic()
            if next_frame > now:
                time.sleep(next_frame - now)
            else:
                next_frame = now
    finally:
        try:
            if operator.restored and operator.pending_perception is None:
                controls.save(deployment.status(), force=True, writer=deployment.save_settings)
        finally:
            if args.execute:
                deployment.stop()
            operator.stop_video("viewer_closed", wait=True)
            operator.stop_raw_stereo(wait=True)
            if browser:
                browser.close()
            viewer.close()
            lease = None


if __name__ == "__main__":
    main()
