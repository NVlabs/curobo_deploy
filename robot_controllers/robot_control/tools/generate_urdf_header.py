#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a dependency-free robot_control model header from a fixed-base URDF."""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    mimic_joint: str | None
    mimic_multiplier: float
    mimic_offset: float


def vector(element: ET.Element | None, attribute: str, default: str) -> tuple[float, ...]:
    text = default if element is None else element.attrib.get(attribute, default)
    values = tuple(float(value) for value in text.split())
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"invalid {attribute} vector: {text!r}")
    return values


def rpy_matrix(rpy: tuple[float, float, float]) -> tuple[float, ...]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp, cp * sr, cp * cr,
    )


def matrix_multiply(left: tuple[float, ...], right: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(
        sum(left[row * 3 + inner] * right[inner * 3 + column] for inner in range(3))
        for row in range(3)
        for column in range(3)
    )


def transpose(matrix: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(matrix[column * 3 + row] for row in range(3) for column in range(3))


def rotate_inertia(inertia: tuple[float, ...], rotation: tuple[float, ...]) -> tuple[float, ...]:
    tensor = (
        inertia[0], inertia[3], inertia[4],
        inertia[3], inertia[1], inertia[5],
        inertia[4], inertia[5], inertia[2],
    )
    rotated = matrix_multiply(matrix_multiply(rotation, tensor), transpose(rotation))
    return (rotated[0], rotated[4], rotated[8], rotated[1], rotated[2], rotated[5])


def normalize(axis: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(component * component for component in axis))
    if norm < 1e-12 or not math.isfinite(norm):
        raise ValueError(f"invalid joint axis: {axis}")
    return tuple(component / norm for component in axis)  # type: ignore[return-value]


def cpp_float(value: float) -> str:
    if abs(value) < 5e-17:
        value = 0.0
    return f"{value:.17g}"


def cpp_array(values: tuple[float, ...]) -> str:
    return "{" + ", ".join(cpp_float(value) for value in values) + "}"


def motion_name(kind: str) -> str:
    if kind == "fixed":
        return "robot_control::JointMotion::kFixed"
    if kind in ("revolute", "continuous"):
        return "robot_control::JointMotion::kRevolute"
    if kind == "prismatic":
        return "robot_control::JointMotion::kPrismatic"
    raise ValueError(f"unsupported URDF joint type: {kind}")


def parse_link_inertia(link: ET.Element) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    inertial = link.find("inertial")
    if inertial is None:
        return 0.0, (0.0, 0.0, 0.0), (0.0,) * 6
    origin = inertial.find("origin")
    mass_element = inertial.find("mass")
    inertia_element = inertial.find("inertia")
    if mass_element is None or inertia_element is None:
        raise ValueError(f"link {link.attrib['name']} has an incomplete inertial block")
    mass = float(mass_element.attrib["value"])
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError(f"link {link.attrib['name']} has invalid mass")
    inertia = tuple(
        float(inertia_element.attrib[name])
        for name in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
    )
    if not all(math.isfinite(value) for value in inertia):
        raise ValueError(f"link {link.attrib['name']} has invalid inertia")
    return (
        mass,
        vector(origin, "xyz", "0 0 0"),
        rotate_inertia(inertia, rpy_matrix(vector(origin, "rpy", "0 0 0"))),
    )


def generate(urdf_path: Path, output_path: Path, payload_frame: str, namespace: str) -> None:
    urdf_bytes = urdf_path.read_bytes()
    root = ET.fromstring(urdf_bytes)
    links = {element.attrib["name"]: element for element in root.findall("link")}
    joints: list[Joint] = []
    for element in root.findall("joint"):
        origin = element.find("origin")
        axis = element.find("axis")
        mimic = element.find("mimic")
        joints.append(Joint(
            name=element.attrib["name"],
            kind=element.attrib["type"],
            parent=element.find("parent").attrib["link"],
            child=element.find("child").attrib["link"],
            xyz=vector(origin, "xyz", "0 0 0"),
            rpy=vector(origin, "rpy", "0 0 0"),
            axis=normalize(vector(axis, "xyz", "1 0 0")),
            mimic_joint=None if mimic is None else mimic.attrib["joint"],
            mimic_multiplier=1.0 if mimic is None else float(mimic.attrib.get("multiplier", "1")),
            mimic_offset=0.0 if mimic is None else float(mimic.attrib.get("offset", "0")),
        ))

    children: dict[str, list[Joint]] = {}
    child_links: set[str] = set()
    for joint in joints:
        children.setdefault(joint.parent, []).append(joint)
        child_links.add(joint.child)
    roots = sorted(set(links) - child_links)
    if len(roots) != 1:
        raise ValueError(f"expected one URDF root link, got {roots}")

    ordered: list[Joint] = []

    def visit(parent: str) -> None:
        for joint in children.get(parent, []):
            ordered.append(joint)
            visit(joint.child)

    visit(roots[0])
    if len(ordered) != len(joints):
        raise ValueError("URDF joint graph is disconnected or cyclic")

    dof_by_joint: dict[str, int] = {}
    dof_names: list[str] = []
    for joint in ordered:
        if joint.kind != "fixed" and joint.mimic_joint is None:
            dof_by_joint[joint.name] = len(dof_names)
            dof_names.append(joint.name)

    joint_by_child = {joint.child: joint for joint in ordered}
    required_links = {payload_frame}
    for joint in ordered:
        mass, _, _ = parse_link_inertia(links[joint.child])
        if mass > 0.0 or joint.kind != "fixed":
            required_links.add(joint.child)
    for link_name in tuple(required_links):
        current = link_name
        while current in joint_by_child:
            parent = joint_by_child[current].parent
            if parent == roots[0]:
                break
            required_links.add(parent)
            current = parent
    ordered = [joint for joint in ordered if joint.child in required_links]

    body_by_link: dict[str, int] = {}
    rows: list[str] = []
    for body_index, joint in enumerate(ordered):
        parent_index = body_by_link.get(joint.parent, -1)
        body_by_link[joint.child] = body_index
        if joint.kind == "fixed":
            joint_index, multiplier, offset = -1, 1.0, 0.0
        elif joint.mimic_joint is None:
            joint_index, multiplier, offset = dof_by_joint[joint.name], 1.0, 0.0
        else:
            if joint.mimic_joint not in dof_by_joint:
                raise ValueError(f"mimic driver {joint.mimic_joint} is not an independent DOF")
            joint_index = dof_by_joint[joint.mimic_joint]
            multiplier = joint.mimic_multiplier
            offset = joint.mimic_offset
        mass, com, inertia = parse_link_inertia(links[joint.child])
        rows.append(
            "    robot_control::LinkModel{\n"
            f'        .name = "{joint.child}",\n'
            f"        .parent = {parent_index},\n"
            f"        .joint_index = {joint_index},\n"
            f"        .motion = {motion_name(joint.kind)},\n"
            f"        .joint_axis = {cpp_array(joint.axis)},\n"
            f"        .joint_multiplier = {cpp_float(multiplier)},\n"
            f"        .joint_offset = {cpp_float(offset)},\n"
            "        .parent_to_link = robot_control::RigidTransform{\n"
            f"            .rotation = {cpp_array(rpy_matrix(joint.rpy))},\n"
            f"            .translation = {cpp_array(joint.xyz)},\n"
            "        },\n"
            "        .inertia = robot_control::InertialProperties{\n"
            f"            .mass_kg = {cpp_float(mass)},\n"
            f"            .center_of_mass_m = {cpp_array(com)},\n"
            f"            .inertia_kg_m2 = {cpp_array(inertia)},\n"
            "        },\n"
            "    }"
        )

    if payload_frame not in body_by_link:
        raise ValueError(f"payload frame {payload_frame!r} is not a non-root URDF link")
    quoted_dofs = ", ".join(f'"{name}"' for name in dof_names)
    rows_text = ",\n".join(rows)
    content = f"""// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Generated by robot_control/tools/generate_urdf_header.py. Do not edit.
// Source: {urdf_path.as_posix()}
#pragma once

#include <array>
#include <cstddef>

#include "robot_control/model.hpp"

namespace {namespace} {{

inline constexpr std::array<const char*, {len(dof_names)}> kJointNames{{{quoted_dofs}}};
inline constexpr std::array<robot_control::LinkModel, {len(rows)}> kLinks{{{{
{rows_text}
}}}};
inline constexpr robot_control::LinkId kPayloadParent = {body_by_link[payload_frame]};
inline constexpr char kPayloadFrame[] = "{payload_frame}";

}}  // namespace {namespace}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("urdf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--payload-frame", default="ee_link")
    parser.add_argument("--namespace", default="robot_generated")
    arguments = parser.parse_args()
    generate(arguments.urdf, arguments.output, arguments.payload_frame, arguments.namespace)


if __name__ == "__main__":
    main()
