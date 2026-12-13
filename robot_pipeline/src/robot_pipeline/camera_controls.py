# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard V4L2 image controls retained with camera-to-robot calibration."""
import json
from pathlib import Path

CONTROL_NAMES = ("brightness", "contrast")


def validate_camera_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError("Camera settings must be an object")
    for name, value in settings.items():
        if name not in CONTROL_NAMES or type(value) is not int or not 0 <= value <= 2147483647:
            raise ValueError(f"Invalid camera setting: {name}")
    return dict(settings)


def load_camera_settings(path, camera_serial):
    payload = json.loads(Path(path).read_text())
    if str(payload.get("camera_serial")) != str(camera_serial):
        raise ValueError("Camera settings serial does not match the selected camera")
    return validate_camera_settings(payload.get("camera_settings", {}))


def snapshot_camera_settings(pipeline):
    from ._native_runtime import get_camera_controls
    if getattr(pipeline, "camera_control_error", None):
        raise RuntimeError(pipeline.camera_control_error)
    return {name: info["value"] for name, info in get_camera_controls(str(pipeline.args.camera)).items()}


def setup_camera_controls(viewer, pipeline, args):
    if not hasattr(args, "camera"):
        return
    from ._native_runtime import get_camera_controls, set_camera_controls
    viewer.configure_ui_section("Camera image", "Calibration", -1, True)
    viewer.add_ui_text("camera_controls_status", "Image settings", "", section="Camera image")
    pipeline.camera_controls = {}
    try:
        path = args.calibration_output.with_suffix(".camera_settings.json")
        if path.exists():
            settings = load_camera_settings(path, pipeline.camera_serial)
            if settings:
                set_camera_controls(str(args.camera), settings)
                pipeline.runner.reset_depth_history()
        pipeline.camera_controls = get_camera_controls(str(args.camera))
        for name, info in pipeline.camera_controls.items():
            viewer.add_ui_slider_int("camera_" + name, name.title(), info["minimum"],
                info["maximum"], max(1, info["step"]), info["value"], section="Camera image")
        viewer.add_ui_button("camera_settings_save", "Save camera settings", section="Camera image")
        viewer.set_ui_text("camera_controls_status", "Saved with each pose and calibration")
    except (OSError, RuntimeError, ValueError) as error:
        viewer.set_ui_text("camera_controls_status", str(error))


def read_camera_controls(viewer, pipeline, args):
    controls = getattr(pipeline, "camera_controls", {})
    if not controls:
        return
    from ._native_runtime import set_camera_controls
    requested = {name: int(viewer.ui_int("camera_" + name)) for name in controls}
    current = {name: info["value"] for name, info in controls.items()}
    try:
        if requested != current:
            actual = set_camera_controls(str(args.camera), requested)
            pipeline.runner.reset_depth_history()
            for name in controls:
                controls[name]["value"] = actual[name]
            pipeline.camera_control_error = None
            viewer.set_ui_text("camera_controls_status", "Applied; save camera settings or capture a pose")
        if viewer.consume_ui_button("camera_settings_save"):
            settings = snapshot_camera_settings(pipeline)
            path = args.calibration_output.with_suffix(".camera_settings.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name("." + path.name + ".tmp")
            temporary.write_text(json.dumps(dict(camera_serial=pipeline.camera_serial,
                camera_settings=settings), indent=2) + "\n")
            temporary.replace(path)
            viewer.set_ui_text("camera_controls_status", "Camera settings saved")
    except (OSError, RuntimeError, ValueError) as error:
        pipeline.camera_control_error = str(error)
        viewer.set_ui_text("camera_controls_status", str(error))
