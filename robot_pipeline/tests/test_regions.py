# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

FULL = ((0, 0), (1, 0), (1, 1), (0, 1))
POLYGON = ((.1, .2), (.8, .2), (.7, .9), (.2, .7))
DISABLED = (0, 0, 0, 1, 0, 1, 1, 0, 1)


@pytest.fixture(autouse=True)
def isolated_region_defaults(tmp_path, monkeypatch):
    from robot_pipeline import viewer_defaults
    monkeypatch.setattr(viewer_defaults, "REGION_DEFAULTS_PATH", tmp_path / "regions.json")
    viewer_defaults.load_viewer_defaults.cache_clear()
    yield
    viewer_defaults.load_viewer_defaults.cache_clear()


class Viewer:
    def __init__(self):
        self.checks = {}
        self.boxes = {}
        self.buttons = set()
        self.editing = None

    def configure_ui_section(self, *args): pass
    def add_ui_text(self, *args, **kwargs): pass
    def add_ui_button(self, *args, **kwargs): pass
    def add_ui_checkbox(self, key, label, value, **kwargs): self.checks[key] = value
    def ui_checkbox(self, key): return self.checks[key]
    def set_ui_checkbox(self, key, value): self.checks[key] = value
    def add_image_region(self, key, *args): self.boxes[key] = FULL
    def image_region(self, key): return self.boxes[key]
    def set_image_region(self, key, box): self.boxes[key] = tuple(map(tuple, box))
    def reset_image_region(self, key): self.boxes[key] = FULL
    def begin_image_region(self, key): self.editing = key
    def image_region_editing(self): return self.editing is not None
    def set_image_regions_visible(self, visible): self.visible = visible
    def consume_ui_button(self, key):
        if key not in self.buttons: return False
        self.buttons.remove(key)
        return True


def test_saved_rectangle_is_migrated(tmp_path):
    from robot_pipeline import viewer_defaults
    viewer_defaults.REGION_DEFAULTS_PATH.write_text(json.dumps({"123": {"box": [.1,.2,.8,.9], "enabled": True}}))
    assert viewer_defaults.load_viewer_defaults()["object_regions"]["123"] == [[.1,.2],[.8,.2],[.8,.9],[.1,.9]]


def test_native_rotated_region_edit_switch_and_persistence():
    from robot_pipeline.cli.deploy import DetectionRegionControl

    from robot_pipeline import viewer_defaults
    viewer = Viewer()
    rows = [DISABLED] * 2
    control = DetectionRegionControl(viewer, [{"identity": "123"}, {"identity": "456"}], rows)
    viewer.buttons.add("draw_region")
    control.tick(0)
    assert viewer.editing == "objects_region"
    # Asymmetric display vertices distinguish clockwise from counterclockwise.
    viewer.boxes["objects_region"] = POLYGON
    edited = control.tick(0)
    expected = (1., *(v for u, v_ in POLYGON for v in (v_, 1. - u)))
    assert edited[0] == pytest.approx(expected)
    control.tick(1)
    assert not viewer.checks["restrict_region"]
    control.tick(0)
    assert [v for p in viewer.boxes["objects_region"] for v in p] == pytest.approx(
        [v for p in POLYGON for v in p])
    control.save(control.rows)
    saved = json.loads(viewer_defaults.REGION_DEFAULTS_PATH.read_text())
    assert [v for p in saved["123"]["polygon"] for v in p] == pytest.approx(expected[1:])
    assert saved["123"]["enabled"]
    reopened = DetectionRegionControl(Viewer(), [{"identity": "456"}, {"identity": "123"}], rows)
    assert reopened.rows[1] == pytest.approx(expected)
    viewer.buttons.add("reset_region")
    assert control.tick(0)[0][0] == 0.


@pytest.mark.parametrize("quarters,xy", [(0, (0, -1)), (1, (-1, 0)), (2, (0, 1)), (3, (1, 0))])
def test_calibrated_rgb_orientation_preserves_region_coordinates(quarters, xy):
    import numpy as np
    from robot_pipeline.cli.deploy import DetectionRegionControl
    from robot_pipeline.transforms import image_rotation_quarters, rotate_image_point

    x, y = xy
    pose = np.array([[y, -x, 0, .03], [0, 0, -1, .73], [x, y, 0, .6], [0, 0, 0, 1]])
    assert image_rotation_quarters(pose) == quarters
    viewer = Viewer()
    row = [1., *(v for p in POLYGON for v in p)]
    control = DetectionRegionControl(viewer, [dict(identity="camera", robot_from_camera=pose.reshape(-1).tolist())], [row])
    displayed = [rotate_image_point(x, y, quarters) for x, y in POLYGON]
    np.testing.assert_allclose(viewer.boxes["objects_region"], displayed)
    assert control.tick(0)[0] == pytest.approx(row)
    viewer.boxes["objects_region"] = [(0.2, 0.3), (0.8, 0.4), (0.6, 0.9)]
    edited = control.tick(0)[0]
    expected = [rotate_image_point(x, y, -quarters) for x, y in viewer.boxes["objects_region"]]
    np.testing.assert_allclose(np.asarray(edited[1:]).reshape(-1, 2), expected)


def test_camera_obstacle_moves_existing_post_from_table_top_to_camera():
    import numpy as np
    from robot_pipeline.transforms import (
        camera_static_obstacles,
        image_rotation_quarters,
    )

    scene = dict(frame="robot_base", cuboids=[
        dict(name="table", center=[.3, -.2, -.055], dimensions=[.74, 1.67, .05]),
        dict(name="post", camera_index=0, base_obstacle="table", center=[.005, -.7, .6], dimensions=[.05, .05, 1.2]),
    ])
    pose = np.eye(4)
    pose[:3, 3] = [.033, .729, .732]
    result = camera_static_obstacles(scene, [dict(robot_from_camera=pose.reshape(-1).tolist())])
    assert result["cuboids"][0] == scene["cuboids"][0]
    post = result["cuboids"][1]
    np.testing.assert_allclose(post["center"], [.033, .729, (.732-.03)/2])
    np.testing.assert_allclose(post["dimensions"], [.05, .05, .732+.03])
    assert post["center"][2] - post["dimensions"][2]/2 == pytest.approx(-.03)
    assert post["center"][2] + post["dimensions"][2]/2 == pytest.approx(.732)
    assert scene["cuboids"][1]["center"] == [.005, -.7, .6]
    assert image_rotation_quarters(pose) == 0  # Optical axis parallel to gravity.
    pose[2, 3] = -.1
    with pytest.raises(ValueError, match="above"):
        camera_static_obstacles(scene, [dict(robot_from_camera=pose.reshape(-1).tolist())])


def test_native_bins_removed_and_old_saved_bin_regions_ignored():
    from robot_pipeline.cli.deploy import DetectionRegionControl

    from robot_pipeline import viewer_defaults
    viewer = Viewer()
    cameras = [{"identity": "123"}, {"identity": "456"}]
    old = viewer_defaults.REGION_DEFAULTS_PATH.with_name("viewer_bin_regions.json")
    old.write_text(json.dumps({"123": [1, *DISABLED[1:]]}))
    control = DetectionRegionControl(viewer, cameras, [[1, *DISABLED[1:]]] * 2)
    assert "bins_region" not in viewer.boxes
    assert "restrict_bins_region" not in viewer.checks
    assert len(control.rows) == len(cameras)
    assert all(row[0] == 1 for row in control.rows)
    control.save(control.rows)
    assert json.loads(old.read_text()) == {"123": [1, *DISABLED[1:]]}


def test_native_drawing_waits_for_commit_and_escape_preserves_restriction():
    from robot_pipeline.cli.deploy import DetectionRegionControl
    viewer = Viewer()
    control = DetectionRegionControl(viewer, [{"identity": "123"}], [DISABLED])
    viewer.buttons.add("draw_region")
    control.tick(0)
    assert control.drawing
    viewer.editing = None  # Escape leaves the committed polygon unchanged.
    assert control.tick(0)[0][0] == 0 and not control.drawing
    viewer.buttons.add("draw_region")
    control.tick(0)
    viewer.boxes["objects_region"] = POLYGON
    viewer.editing = None  # Enter publishes the completed polygon.
    assert control.tick(0)[0][0] == 1 and not control.drawing


def test_native_region_overlay_visibility_restores_without_disabling_filter(tmp_path, monkeypatch):
    from robot_pipeline.cli.deploy import DetectionRegionControl

    from robot_pipeline import viewer_settings
    preferences = tmp_path / "viewer_settings.json"
    preferences.write_text(json.dumps({"values": {"show_region": False}}))
    monkeypatch.setattr(viewer_settings, "SETTINGS_PATH", preferences)
    viewer = Viewer()
    control = DetectionRegionControl(viewer, [{"identity": "123"}], [[1, *DISABLED[1:]]])
    assert control.tick(0)[0][0] == 1 and not viewer.visible
