# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remember scalar UI controls and camera orbit, never pending robot actions."""
import json
import time

from .paths import STATE_ROOT

SETTINGS_PATH = STATE_ROOT / "viewer_settings.json"
_last_check = 0.
_last_values = None


def restore(viewer):
    if SETTINGS_PATH.exists():
        values = json.loads(SETTINGS_PATH.read_text())["values"]
        viewer.set_ui_defaults(values)


def save(viewer):
    global _last_check, _last_values
    now = time.monotonic()
    if now-_last_check < 1.:
        return
    _last_check = now
    values = viewer.ui_values()
    if values == _last_values:
        return
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = SETTINGS_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(values=values), indent=2, allow_nan=False)+"\n")
        temporary.replace(SETTINGS_PATH)
        _last_values = values
    except OSError as error:
        print(f"Viewer settings save failed: {error}", flush=True)
