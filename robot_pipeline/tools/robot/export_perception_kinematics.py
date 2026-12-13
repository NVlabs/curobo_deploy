#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack perception collision spheres from a cuRobo YAML or planning artifact."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"YAMSPH1\0"
VERSION = 1


def _write_string(stream, value: str) -> None:
    encoded = value.encode("utf-8")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Robot YAML or full planning artifact directory")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--kinematics-artifact",
        type=Path,
        help="All-link FK artifact; defaults to the planning artifact.",
    )
    args = parser.parse_args()

    source = args.source.expanduser().absolute()
    if source.is_file() and args.kinematics_artifact is None:
        parser.error("Robot YAML input requires --kinematics-artifact")
    kinematics = (
        args.kinematics_artifact.expanduser().absolute()
        if args.kinematics_artifact is not None
        else source
    )
    output = args.output.expanduser().absolute()
    manifest = json.loads(
        (kinematics / "robot_kinematics_manifest.json").read_text(encoding="utf-8")
    )
    joint_names = tuple(str(value) for value in manifest["joint_names"])
    link_names = tuple(str(value) for value in manifest["link_names"])
    if len(joint_names) != int(manifest["num_dof"]):
        raise ValueError("kinematics manifest has inconsistent joint dimensions")
    if len(link_names) != int(manifest["num_links"]):
        raise ValueError("kinematics manifest has inconsistent link dimensions")
    if tuple(manifest["tool_frames"]) != link_names:
        raise ValueError("perception kinematics must export every robot link")

    if source.is_file():
        from curobo.kinematics import KinematicsCfg

        params = KinematicsCfg.from_robot_yaml_file(
            str(source), tool_frames=list(link_names), load_collision_spheres=True
        ).kinematics_config
        source_links = tuple(name for name, _ in sorted(
            params.link_name_to_idx_map.items(), key=lambda item: item[1]))
        source_joints = tuple(params.joint_names)
        spheres = params.link_spheres.detach().cpu().numpy().astype(np.float32).ravel()
        sphere_links = params.link_sphere_idx_map.detach().cpu().numpy().astype(np.int16).ravel()
    else:
        planning_manifest = json.loads(
            (source / "robot_kinematics_manifest.json").read_text(encoding="utf-8"))
        source_joints = tuple(planning_manifest["joint_names"])
        source_links = tuple(planning_manifest["link_names"])
        spheres = np.fromfile(source / "link_spheres.f32", dtype=np.float32)
        sphere_links = np.fromfile(source / "link_sphere_map.i16", dtype=np.int16)
    if source_joints != joint_names or source_links != link_names:
        raise ValueError("Source and perception joint/link orders do not match")
    if spheres.size == 0 or spheres.size % 4:
        raise ValueError("link_spheres.f32 must contain non-empty float4 spheres")
    sphere_count = spheres.size // 4
    if sphere_links.size != sphere_count:
        raise ValueError("link_sphere_map.i16 does not match the sphere count")
    if not np.isfinite(spheres).all():
        raise ValueError("link_spheres.f32 contains non-finite values")
    if np.any(sphere_links < 0) or np.any(sphere_links >= len(link_names)):
        raise ValueError("link_sphere_map.i16 contains an invalid link index")
    if kinematics.parent != output.parent:
        raise ValueError("kinematics artifact and sphere asset must be siblings")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(
            struct.pack(
                "<IIII",
                VERSION,
                len(joint_names),
                len(link_names),
                sphere_count,
            )
        )
        _write_string(stream, kinematics.name)
        for name in joint_names:
            _write_string(stream, name)
        for name in link_names:
            _write_string(stream, name)
        stream.write(spheres.tobytes(order="C"))
        stream.write(sphere_links.tobytes(order="C"))
    print(
        f"wrote {output} ({len(joint_names)} joints, {len(link_names)} links, "
        f"{sphere_count} spheres)"
    )
    output.with_suffix(".json").write_text(json.dumps(dict(
        source=str(source),
        sphere_count=sphere_count, joint_names=joint_names, link_names=link_names,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
