# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import Mock

from robot_pipeline import viewer_settings as settings


def test_settings_save_restore(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_PATH", path)
    monkeypatch.setattr(settings, "_last_check", 0.)
    monkeypatch.setattr(settings, "_last_values", None)
    viewer = Mock()
    viewer.ui_values.return_value = {"task_speed_scale": .5, "@camera_yaw": 1.2}
    settings.save(viewer)
    assert json.loads(path.read_text())["values"] == viewer.ui_values.return_value
    settings.restore(viewer)
    viewer.set_ui_defaults.assert_called_once_with(viewer.ui_values.return_value)
