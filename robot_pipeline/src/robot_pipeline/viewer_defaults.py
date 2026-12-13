# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recorded operator defaults; regions are tied to camera serial numbers."""
import json
import tempfile
from functools import lru_cache
from pathlib import Path

from .paths import STATE_ROOT

REGION_DEFAULTS_PATH = STATE_ROOT / "viewer_object_regions.json"


@lru_cache(maxsize=1)
def load_viewer_defaults() -> dict:
    defaults = json.loads(Path(__file__).with_suffix(".json").read_text())
    defaults["object_regions_enabled"] = {}
    if REGION_DEFAULTS_PATH.exists():
        saved = json.loads(REGION_DEFAULTS_PATH.read_text())
        for serial, region in saved.items():
            defaults["object_regions"][serial] = region.get("polygon", region.get("box"))
            defaults["object_regions_enabled"][serial] = region["enabled"]
    # One-time migration of saved rectangle defaults to polygon vertices.
    for serial, polygon in defaults["object_regions"].items():
        if len(polygon) == 4 and isinstance(polygon[0], (int, float)):
            x0, y0, x1, y1 = polygon
            defaults["object_regions"][serial] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return defaults


def save_object_region(serial, box, enabled) -> None:
    """Persist committed region edits, without writing on unchanged frames."""
    serial, box, enabled = str(serial), [list(point) for point in box], bool(enabled)
    defaults = load_viewer_defaults()
    if (defaults["object_regions"].get(serial) == box and
            defaults["object_regions_enabled"].get(serial, serial in defaults["object_regions"]) == enabled):
        return
    saved = json.loads(REGION_DEFAULTS_PATH.read_text()) if REGION_DEFAULTS_PATH.exists() else {}
    saved[serial] = {"polygon": box, "enabled": enabled}
    REGION_DEFAULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=REGION_DEFAULTS_PATH.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(saved, stream, indent=2)
            stream.write("\n")
        temporary.replace(REGION_DEFAULTS_PATH)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    defaults["object_regions"][serial] = box
    defaults["object_regions_enabled"][serial] = enabled
