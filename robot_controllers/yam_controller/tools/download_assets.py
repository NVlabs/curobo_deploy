#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download pinned I2RT/Menagerie inputs and prepare the external YAM model."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

CONTROLLER = Path(__file__).resolve().parents[1]
REPOSITORY = CONTROLLER.parents[1]
RECIPE = CONTROLLER / "assets"
CUSTOM_MESHES = RECIPE / "assets/robot_cad_flat_toe_20261110"


def default_output():
    root = Path(os.environ.get("ROBOT_ASSETS_ROOT", REPOSITORY.parent / "robot_assets"))
    return root.expanduser() / "robots/yam"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Asset path must be relative: {relative}")
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Asset path escapes its directory: {relative}")
    return target


def fetch(entry, cache):
    """Publish only a size- and SHA-256-verified download into the local cache."""
    digest = entry["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid source SHA-256")
    target = cache / digest
    if target.is_file() and target.stat().st_size == entry["bytes"] and sha256(target) == digest:
        return target
    if not entry["url"].startswith("https://raw.githubusercontent.com/"):
        raise ValueError("Robot sources must use pinned GitHub HTTPS downloads")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(entry["url"], timeout=60) as response:
                count = 0
                while block := response.read(min(1024 * 1024, entry["bytes"] + 1 - count)):
                    count += len(block)
                    if count > entry["bytes"]:
                        raise ValueError(f"Robot source exceeds expected size: {entry['path']}")
                    stream.write(block)
            stream.flush()
            if temporary.stat().st_size != entry["bytes"] or sha256(temporary) != digest:
                raise ValueError(f"Robot source size or SHA-256 mismatch: {entry['path']}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def compose_model(source, output, recipe=RECIPE):
    """Apply deployment parameter overrides and NVIDIA geometry to the upstream model."""
    robot = ET.parse(source).getroot()
    settings = json.loads((recipe / "yam_overrides.json").read_text())
    for update in settings["updates"]:
        element = robot.find(update["path"])
        if element is None:
            raise ValueError(f"Upstream robot lacks {update['path']}")
        element.attrib.update(update["attributes"])
    for link in robot.findall("link"):
        for element in list(link):
            if element.tag in ("visual", "collision"):
                link.remove(element)
        for geometry in settings.get("geometry", {}).get(link.get("name"), []):
            element = ET.SubElement(link, geometry["kind"], geometry["attributes"])
            ET.SubElement(element, "origin", geometry["origin"])
            shape = ET.SubElement(element, "geometry")
            ET.SubElement(shape, geometry["shape"]["kind"], geometry["shape"]["attributes"])
            if "material" in geometry:
                data = geometry["material"]
                material = ET.SubElement(element, "material", data["attributes"])
                ET.SubElement(material, "color", data["color"])
    for name, attributes in settings.get("mimics", {}).items():
        joint = robot.find(f"joint[@name='{name}']")
        if joint is None:
            raise ValueError(f"Upstream robot lacks mimic joint {name}")
        ET.SubElement(joint, "mimic", attributes)
    robot.extend(copy.deepcopy(element) for element in
                 ET.parse(recipe / "yam_custom_fingers.xml").getroot())
    elements = {(element.tag, element.get("name")): element for element in robot}
    order = [tuple(key) for key in settings["order"]]
    if len(elements) != len(order) or set(elements) != set(order):
        raise ValueError("Prepared robot has unexpected links or joints")
    prepared = ET.Element("robot", name=settings["name"])
    prepared.extend(elements[key] for key in order)
    ET.indent(prepared, space="  ")
    ET.ElementTree(prepared).write(output, encoding="utf-8", xml_declaration=True)


def crop_gripper(source, destination):
    # Imported only for preparation; source-only controller tools need no Torch/CUDA.
    import trimesh

    destination.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        mesh = trimesh.load_mesh(source / f"tip_{side}.stl")
        mount = mesh.slice_plane([0, 0, -.15451], [0, 0, 1], cap=False)
        if not len(mount.faces) or mount.bounds[0, 2] < -.154511:
            raise ValueError("Invalid carriage crop")
        mount.export(destination / f"tip_{side}_mount.stl")


def validate_model(root):
    robot = ET.parse(root / "yam_single.urdf")
    for mesh in robot.iter("mesh"):
        path = contained(root, mesh.attrib["filename"])
        if not path.is_file() or path.stat().st_size <= 84:
            raise ValueError(f"Missing or incomplete robot mesh: {path}")


def preparation_identity():
    inputs = [Path(__file__), RECIPE / "robot_sources.json", RECIPE / "yam_overrides.json",
              RECIPE / "yam_custom_fingers.xml", REPOSITORY / "LICENSE"]
    inputs.extend(sorted(p for p in CUSTOM_MESHES.rglob("*") if p.is_file()))
    return hashlib.sha256("\n".join(
        f"{p.relative_to(REPOSITORY)}:{sha256(p)}" for p in inputs).encode()).hexdigest()


def validate_prepared(output, identity):
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("schema") != "curobo-deploy.prepared-robot/1" or manifest.get("recipe_sha256") != identity:
        raise ValueError("Existing robot was prepared with another recipe; choose a new --output")
    for name, expected in manifest["files"].items():
        path = contained(output, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Existing prepared robot failed verification: {path}")
    validate_model(output)


def prepare(output, cache):
    output, cache = Path(output).expanduser().absolute(), Path(cache).expanduser().absolute()
    if output.resolve().is_relative_to(REPOSITORY):
        raise ValueError("Choose --output outside curobo_deploy so downloaded assets stay external")
    identity = preparation_identity()
    if output.exists():
        try:
            validate_prepared(output, identity)
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"Refusing to overwrite {output}; choose a new --output: {error}") from error
        return output
    sources = json.loads((RECIPE / "robot_sources.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "robot"
        staged.mkdir()
        for entry in sources["files"]:
            target = contained(staged, entry["path"])
            source = fetch(entry, cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        custom = staged / "assets" / CUSTOM_MESHES.name
        shutil.copytree(CUSTOM_MESHES, custom)
        shutil.copyfile(REPOSITORY / "LICENSE", custom / "LICENSE")
        compose_model(staged / "sources/i2rt/yam.urdf", staged / "yam_single.urdf")
        crop_gripper(staged / "sources/i2rt", staged / "assets/i2rt_official_5b72c47")
        shutil.copyfile(staged / "LICENSE", staged / "assets/i2rt_official_5b72c47/LICENSE")
        validate_model(staged)
        manifest = {"schema": "curobo-deploy.prepared-robot/1", "recipe_sha256": identity,
                    "sources": sources, "files": {
                        str(p.relative_to(staged)): sha256(p)
                        for p in sorted(staged.rglob("*")) if p.is_file()}}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output())
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get(
        "XDG_CACHE_HOME", Path.home() / ".cache")) / "curobo-deploy/robot-sources")
    args = parser.parse_args(argv)
    try:
        output = prepare(args.output, args.cache)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Robot asset preparation failed: {error}\n")
    print(f"Prepared YAM model: {output / 'yam_single.urdf'}")


if __name__ == "__main__":
    main()
