# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image settings stay bound to the selected camera and calibration."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from robot_pipeline import camera_controls as controls


@pytest.mark.parametrize("bad", [{"exposure": 10}, {"brightness": True},
    {"contrast": 1.5}, {"brightness": -1}, [], {"contrast": 2147483648}])
def test_reject_settings_that_cannot_be_restored(bad):
    with pytest.raises(ValueError):
        controls.validate_camera_settings(bad)


def test_bundle_uses_transform_and_settings_from_same_camera(tmp_path):
    path = Path(__file__).parents[1] / "tools/robot/package_native_bundle.py"
    spec = importlib.util.spec_from_file_location("camera_bundle", path)
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    calibration = tmp_path / "calibration.json"
    transform = [[1, 0, 0, .1], [0, 1, 0, .2], [0, 0, 1, .3], [0, 0, 0, 1]]
    settings = {"brightness": 3, "contrast": 5}
    calibration.write_text(json.dumps(dict(camera_serial="14717848",
        base_from_camera=transform, camera_settings=settings)))
    camera = dict(identity="14717848", calibration_file=str(calibration), robot_from_camera=[])
    result = package.resolve_camera_calibration(camera)
    assert result["camera_settings"] == settings
    assert result["robot_from_camera"] == [x for row in transform for x in row]
    assert camera["robot_from_camera"] == []
    assert controls.load_camera_settings(calibration, "14717848") == settings
    with pytest.raises(ValueError, match="serial"):
        controls.load_camera_settings(calibration, "other")
    with pytest.raises(ValueError, match="serial"):
        package.resolve_camera_calibration(dict(camera, identity="other"))
    with pytest.raises(ValueError, match="differ"):
        package.resolve_camera_calibration(dict(camera, camera_settings={"brightness": 4}))


def test_ui_change_save_and_restore_uses_hardware_readback(tmp_path, monkeypatch):
    from robot_pipeline import _native_runtime as native
    hardware = {"brightness": 4, "contrast": 4}
    events = []
    def query(device):
        return {name: dict(minimum=0, maximum=8, step=1, value=value)
                for name, value in hardware.items()}
    def apply(device, values):
        hardware.update(values)
        events.append(dict(values))
        return dict(hardware)
    monkeypatch.setattr(native, "get_camera_controls", query, raising=False)
    monkeypatch.setattr(native, "set_camera_controls", apply, raising=False)
    class UI:
        def __init__(self): self.values = {}
        def configure_ui_section(self, *args): pass
        def add_ui_text(self, key, label, value, **kw): self.values[key] = value
        def add_ui_slider_int(self, key, label, lo, hi, step, value, **kw): self.values[key] = value
        def add_ui_button(self, key, *args, **kw): self.values[key] = False
        def set_ui_text(self, key, value): self.values[key] = value
        def ui_int(self, key): return self.values[key]
        def consume_ui_button(self, key):
            value = self.values[key]; self.values[key] = False; return value
    args = NS(camera="/dev/video0", calibration_output=tmp_path / "calibration.json")
    pipeline = NS(args=args, camera_serial="14717848",
        runner=NS(reset_depth_history=lambda: events.append("reset")))
    ui = UI()
    controls.setup_camera_controls(ui, pipeline, args)
    assert not events  # Opening UI preserves current image settings.
    ui.values.update(camera_brightness=2, camera_contrast=6, camera_settings_save=True)
    controls.read_camera_controls(ui, pipeline, args)
    assert events == [{"brightness": 2, "contrast": 6}, "reset"]

    sidecar = args.calibration_output.with_suffix(".camera_settings.json")
    assert controls.load_camera_settings(sidecar, "14717848") == hardware
    events.clear()
    hardware.update(brightness=4, contrast=4)
    controls.setup_camera_controls(UI(), pipeline, args)
    assert hardware == {"brightness": 2, "contrast": 6}
    assert events == [{"brightness": 2, "contrast": 6}, "reset"]
