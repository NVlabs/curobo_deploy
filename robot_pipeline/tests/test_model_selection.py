# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment accepts one complete, target-built shared YAM perception bundle."""
import json

import pytest
from robot_pipeline.model_selection import (
    copy_perception_bundle,
    validate_deployment_perception_bundle,
)
from scenefields.perception import (
    BUNDLE_FORMAT,
    PERCEPTION_PLUGIN_LIBRARY,
    engine_filenames,
)


@pytest.fixture
def bundle(tmp_path):
    directory = tmp_path / "perception"
    directory.mkdir()
    files = {}
    for name in (*engine_filenames(1), PERCEPTION_PLUGIN_LIBRARY):
        payload = name.encode()
        (directory / name).write_bytes(payload)
        files[name] = dict(bytes=len(payload))
    manifest = dict(
        format=BUNDLE_FORMAT,
        robot="yam",
        files=files,
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def test_copied_bundle_preserves_contract_and_rejects_truncation(bundle, tmp_path):
    copied = copy_perception_bundle(bundle, tmp_path / "copy", batches=(1,))
    assert validate_deployment_perception_bundle(copied)["robot"] == "yam"
    plugin = copied / PERCEPTION_PLUGIN_LIBRARY
    plugin.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size mismatch"):
        validate_deployment_perception_bundle(copied)


@pytest.mark.parametrize("failure", ["engine", "robot", "format", "missing_mode"])
def test_rejects_incompatible_or_incomplete_bundle(bundle, failure):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    if failure == "engine":
        (bundle / engine_filenames(1)[0]).write_bytes(b"truncated")
    elif failure == "robot":
        manifest["robot"] = "franka"
    elif failure == "missing_mode":
        del manifest["files"][engine_filenames(1, "without_prior")[0]]
    else:
        manifest["format"] = "unsupported-model-format"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate_deployment_perception_bundle(bundle)
