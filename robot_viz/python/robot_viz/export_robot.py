#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack cuRobo YAML kinematics and visual meshes for the native Viz runtime."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

MAGIC = b"VIZROB2\0"


def _write_string(stream, value: str) -> None:
    encoded = value.encode("utf-8")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)


def _urdf_visual_colors(urdf: Path) -> dict[str, list[np.ndarray | None]]:
    """Resolve inline and named URDF materials in each link's visual order."""
    robot = ET.parse(urdf).getroot()
    named = {material.get("name"): material for material in robot.findall("material")
             if material.find("color") is not None}
    for material in robot.findall("./link/visual/material"):
        if material.get("name") and material.find("color") is not None:
            named.setdefault(material.get("name"), material)
    result = {}
    for link in robot.findall("link"):
        colors = []
        for visual in link.findall("visual"):
            material = visual.find("material")
            color = None if material is None else material.find("color")
            if color is None and material is not None:
                definition = named.get(material.get("name"))
                color = None if definition is None else definition.find("color")
            rgba = None if color is None else np.fromstring(color.get("rgba", ""), sep=" ")
            if rgba is not None:
                if rgba.shape != (4,) or not np.isfinite(rgba).all() or np.any((rgba < 0) | (rgba > 1)):
                    raise ValueError(f"Invalid URDF visual color on link {link.get('name')}")
                rgba = np.rint(rgba * 255).astype(np.uint8)
            colors.append(rgba)
        result[link.get("name")] = colors
    return result


def main() -> None:
    default_curobo = Path(__file__).resolve().parents[4] / "curobo_dev"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot_yaml", type=Path)
    parser.add_argument("output", type=Path, help="Output .vizrobot asset")
    parser.add_argument(
        "--curobo-root",
        type=Path,
        default=Path(os.environ.get("CUROBO_ROOT", default_curobo)),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    curobo_root = args.curobo_root.expanduser().resolve()
    exporter = curobo_root / "cpp_runtime/robot/tools/export_kinematics.py"
    if not exporter.is_file():
        parser.error("--curobo-root must point to a cuRobo checkout with cpp_runtime/robot")
    yaml_path = args.robot_yaml.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(curobo_root))
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import DeviceCfg

    config = KinematicsCfg.from_robot_yaml_file(
        str(yaml_path),
        device_cfg=DeviceCfg(device=args.device),
        load_meshes=True,
    )
    model = Kinematics(config)
    params = model.kinematics_config
    urdf = config.generator_config.urdf_path
    visual_colors = {} if urdf is None else _urdf_visual_colors(Path(urdf).expanduser().resolve())
    meshes_by_name: dict[str, list[tuple[object, np.ndarray | None]]] = {}
    for name in dict.fromkeys(str(name) for name in params.mesh_link_names):
        # Export each visual separately so merging link geometry cannot discard
        # its individual material. All pieces still use the same GPU link pose.
        geometries = config.kinematics_parser.get_link_geometry(name)
        if not geometries:
            continue
        colors = visual_colors.get(name, [None] * len(geometries))
        if len(colors) != len(geometries):
            raise ValueError(f"URDF/parser visual count differs for link {name}")
        meshes_by_name[name] = list(zip(geometries, colors))
    if not meshes_by_name:
        raise RuntimeError("Robot YAML produced no visual link meshes")

    runtime_directory = output.parent / f"{output.stem}_curobo"
    export_command = [
        sys.executable,
        str(exporter),
        "--robot-config",
        str(yaml_path),
        "--out",
        str(runtime_directory),
    ]
    for name in meshes_by_name:
        export_command.extend(("--tool-frame", str(name)))
    subprocess.run(export_command, check=True)

    manifest_path = runtime_directory / "robot_kinematics_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime_link_names = tuple(str(name) for name in manifest["tool_frames"])
    if set(runtime_link_names) != set(meshes_by_name):
        missing = sorted(set(runtime_link_names) - set(meshes_by_name))
        extra = sorted(set(meshes_by_name) - set(runtime_link_names))
        raise RuntimeError(
            f"Visual/FK link mismatch; missing visuals={missing}, extra visuals={extra}"
        )
    # The AOT exporter canonicalizes tool frames into kinematic order. Every
    # visual belonging to a link must use that link's one runtime transform.

    vertices_parts: list[np.ndarray] = []
    faces_parts: list[np.ndarray] = []
    link_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    vertex_offset = 0
    fallback = np.array([150, 160, 172, 255], dtype=np.uint8)

    for link_index, name in enumerate(runtime_link_names):
        for mesh, urdf_color in meshes_by_name[name]:
            geometry = mesh.get_trimesh_mesh(
                process=False, process_color=True, transform_with_pose=True
            )
            vertices = np.ascontiguousarray(geometry.vertices, dtype=np.float32)
            faces = np.ascontiguousarray(geometry.faces, dtype=np.uint32)
            if vertices.ndim != 2 or vertices.shape[1] != 3:
                raise RuntimeError(f"Invalid vertices for link {name}")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise RuntimeError(f"Non-triangle visual mesh for link {name}")
            try:
                colors = np.asarray(geometry.visual.vertex_colors, dtype=np.uint8)
                if colors.shape[0] != vertices.shape[0]:
                    raise ValueError
                if colors.shape[1] == 3:
                    colors = np.concatenate(
                        [
                            colors,
                            np.full((len(colors), 1), 255, dtype=np.uint8),
                        ],
                        axis=1,
                    )
                colors = np.ascontiguousarray(colors[:, :4], dtype=np.uint8)
            except (AttributeError, IndexError, ValueError):
                colors = np.tile(fallback, (len(vertices), 1))
            if urdf_color is not None:
                colors = np.tile(urdf_color, (len(vertices), 1))
            vertices_parts.append(vertices)
            faces_parts.append(faces + vertex_offset)
            link_parts.append(np.full(len(vertices), link_index, dtype=np.uint32))
            color_parts.append(colors)
            vertex_offset += len(vertices)

    vertices = np.ascontiguousarray(np.concatenate(vertices_parts), dtype=np.float32)
    faces = np.ascontiguousarray(np.concatenate(faces_parts), dtype=np.uint32)
    vertex_links = np.ascontiguousarray(np.concatenate(link_parts), dtype=np.uint32)
    colors = np.ascontiguousarray(np.concatenate(color_parts), dtype=np.uint8)

    with output.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(
            struct.pack(
                "<IIII", 2, len(vertices), len(faces), len(runtime_link_names)
            )
        )
        _write_string(stream, runtime_directory.name)
        for name in runtime_link_names:
            _write_string(stream, name)
        stream.write(vertices.tobytes(order="C"))
        stream.write(faces.tobytes(order="C"))
        stream.write(vertex_links.tobytes(order="C"))
        stream.write(colors.tobytes(order="C"))

    source = {"format": "viz_robot_source_v1", "robot_yaml": str(yaml_path),
              "joint_names": list(model.joint_names),
              "colors": "URDF visual RGBA; mesh colors when no URDF color is specified"}
    if urdf is not None:
        urdf = Path(urdf).expanduser().resolve()
        source.update(urdf=str(urdf))
    output.with_suffix(output.suffix + ".source.json").write_text(json.dumps(source, indent=2) + "\n")

    print(
        f"wrote {output} ({len(vertices)} vertices, {len(faces)} triangles, "
        f"{len(runtime_link_names)} links)"
    )


if __name__ == "__main__":
    main()
