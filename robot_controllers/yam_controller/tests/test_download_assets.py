# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source verification and transactional preparation of external robot assets."""

import hashlib
import importlib.util
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/download_assets.py"
spec = importlib.util.spec_from_file_location("download_yam_assets", SCRIPT)
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


def entry(data):
    return {"url": "https://raw.githubusercontent.com/test/fixtures/commit/mesh",
            "path": "assets/test.stl", "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def test_verified_download_is_reused_and_corrupt_cache_is_replaced(tmp_path, monkeypatch):
    data = b"an authored test fixture"
    calls = []

    def open_url(*args, **kwargs):
        calls.append(args[0])
        return io.BytesIO(data)

    monkeypatch.setattr(assets, "urlopen", open_url)
    cached = assets.fetch(entry(data), tmp_path)
    assert cached.read_bytes() == data
    assert assets.fetch(entry(data), tmp_path) == cached and len(calls) == 1
    cached.write_bytes(b"X" * len(data))
    assert assets.fetch(entry(data), tmp_path).read_bytes() == data
    assert len(calls) == 2


@pytest.mark.parametrize("response", [b"different", b"too long" * 20])
def test_unverified_download_is_not_published(tmp_path, monkeypatch, response):
    monkeypatch.setattr(assets, "urlopen", lambda *a, **kw: io.BytesIO(response))
    with pytest.raises(ValueError, match="size|SHA-256"):
        assets.fetch(entry(b"expected!"), tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_preparation_does_not_publish_a_partial_robot(tmp_path, monkeypatch):
    def unavailable(*args):
        raise OSError("controlled download failure")

    monkeypatch.setattr(assets, "fetch", unavailable)
    output = tmp_path / "yam"
    with pytest.raises(OSError, match="controlled"):
        assets.prepare(output, tmp_path / "cache")
    assert not output.exists() and not list(tmp_path.glob(".yam-*"))


def test_preparation_refuses_to_replace_an_existing_robot(tmp_path):
    output = tmp_path / "yam"
    output.mkdir()
    model = output / "yam_single.urdf"
    model.write_text("existing operator model")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        assets.prepare(output, tmp_path / "cache")
    assert model.read_text() == "existing operator model"


def test_paths_cannot_escape_the_prepared_directory(tmp_path):
    for path in ("../outside.stl", "/tmp/outside.stl"):
        with pytest.raises(ValueError, match="relative"):
            assets.contained(tmp_path, path)
    (tmp_path / "link").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        assets.contained(tmp_path, "link/outside.stl")


def test_overlay_preserves_inertias_and_applies_deployment_joint_frames(tmp_path):
    source = tmp_path / "source.urdf"
    source.write_text('<robot name="fixture"><link name="base"/>'
        '<link name="arm"><inertial><mass value="2.5"/></inertial><visual/></link>'
        '<joint name="pivot" type="revolute"><origin xyz="0 0 0"/>'
        '<parent link="base"/><child link="arm"/></joint></robot>')
    (tmp_path / "yam_overrides.json").write_text(json.dumps({
        "name": "prepared", "updates": [{"path": "joint[@name='pivot']/origin",
        "attributes": {"xyz": "0.01 0.02 0.03"}}],
        "geometry": {"arm": [{"kind": "collision", "attributes": {},
            "origin": {"xyz": "0 0 0", "rpy": "0 0 0"},
            "shape": {"kind": "mesh", "attributes": {"filename": "assets/own.stl"}}}]},
        "order": [["link", "base"], ["link", "arm"], ["joint", "pivot"], ["link", "tool"]],
    }))
    (tmp_path / "yam_custom_fingers.xml").write_text('<robot><link name="tool"/></robot>')
    output = tmp_path / "prepared.urdf"
    assets.compose_model(source, output, tmp_path)
    tree = ET.parse(output)
    assert tree.find("link[@name='arm']/inertial/mass").get("value") == "2.5"
    assert tree.find("joint/origin").get("xyz") == "0.01 0.02 0.03"
    assert tree.find("link[@name='arm']/visual") is None
    assert tree.find("link[@name='arm']/collision/geometry/mesh").get("filename") == "assets/own.stl"
