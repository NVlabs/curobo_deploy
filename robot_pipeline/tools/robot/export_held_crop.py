#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export link-local finger hulls and fingertip seeds for attachment geometry."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import yourdfpy

FINGERS = {"left_finger_set", "right_finger_set", "left_finger_flex", "right_finger_flex"}


def export(urdf: Path, kinematics: Path, output: Path) -> None:
    manifest = json.loads((kinematics / "robot_kinematics_manifest.json").read_text())
    names = manifest["link_names"]
    if manifest["tool_frames"] != names or manifest["num_dof"] != 7:
        raise ValueError("Held crop requires seven-joint, all-link perception FK")
    robot = yourdfpy.URDF.load(str(urdf))
    parents = {joint.child: joint for joint in robot.robot.joints}
    vertices, links, tips, tip_links = [], [], [], []
    for node in robot.scene.graph.nodes_geometry:
        parent = robot.scene.graph.transforms.parents[node]
        if parent not in FINGERS or "contact_tape" in node:
            continue
        anchor = parent
        while anchor not in names:
            joint = parents[anchor]
            if joint.type != "fixed":
                raise ValueError(f"Moving finger link {anchor} absent from perception FK")
            anchor = joint.parent
        anchor_from_parent = robot.get_transform(parent, frame_from=anchor)
        transform, geometry = robot.scene.graph.get(node, frame_from=parent)
        mesh = robot.scene.geometry[geometry]
        points = mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
        # Projection extrema are attained at convex-hull vertices, including
        # perspective projection while the entire mesh is in front of the camera.
        hull = mesh.convex_hull.vertices @ transform[:3, :3].T + transform[:3, 3]
        vertices.append((hull @ anchor_from_parent[:3, :3].T + anchor_from_parent[:3, 3]).astype(np.float32))
        links.extend([names.index(anchor)] * len(hull))
        if "inner_padding" in node or "toe_shoe" in node:
            gripper_from_link = robot.get_transform(parent, frame_from="gripper")
            local = points @ gripper_from_link[:3, :3].T + gripper_from_link[:3, 3]
            distal = local[local[:, 2] <= local[:, 2].min() + .003]
            center = (distal.min(0) + distal.max(0)) / 2
            tip = (center - gripper_from_link[:3, 3]) @ gripper_from_link[:3, :3]
            tips.append(tip @ anchor_from_parent[:3, :3].T + anchor_from_parent[:3, 3])
            tip_links.append(names.index(anchor))
    if len(tips) != 2 or len(set(tip_links)) != 2:
        raise ValueError("Expected one padding or toe-shoe fingertip on each finger")
    xyz = np.concatenate(vertices).astype("<f4")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(b"HELDCRP1")
        stream.write(struct.pack("<IIII", 7, len(names), len(xyz), names.index("franka_gripper")))
        stream.write(xyz.tobytes())
        stream.write(np.asarray(links, dtype="<i4").tobytes())
        stream.write(np.asarray(tips, dtype="<f4").tobytes())
        stream.write(np.asarray(tip_links, dtype="<i4").tobytes())
    provenance = dict(
        urdf=str(urdf.resolve()),
        vertices=len(xyz), link_names=names, tip_links=[names[i] for i in tip_links],
        policy="distal3mm contact-mesh midpoint; stereo union; ceil(1.15*extent+8) at1280x720")
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Exported {len(xyz)} crop vertices and two fingertip centers: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.urdf, args.kinematics, args.output)
