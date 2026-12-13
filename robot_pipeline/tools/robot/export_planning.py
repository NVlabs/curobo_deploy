#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export YAM planning assets using the controller's compiled soft limits."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from robot_pipeline.paths import CUROBO_ROOT


def prepare_config(source: Path, output: Path, limits: dict) -> Path:
    """Generate a planning-only URDF; never edit the canonical robot geometry."""
    config = yaml.safe_load(source.read_text())
    kinematics = config.get("robot_cfg", config)["kinematics"]
    if kinematics["cspace"]["joint_names"] != limits["joint_names"]:
        raise ValueError("Planning and controller joint orders differ")
    home = list(kinematics["cspace"]["default_joint_position"])
    # Operator joint labels are zero-based: J2 is URDF joint3.
    home[limits["joint_names"].index("joint3")] = 0.2
    if (len(home) != len(limits["joint_names"]) or not np.isfinite(home).all()
            or np.any(np.asarray(home) < limits["lower"])
            or np.any(np.asarray(home) > limits["upper"])):
        raise ValueError("Home configuration must fit controller soft limits")
    kinematics["cspace"]["default_joint_position"] = home
    # One source of truth for planning and native trajectory admission.
    kinematics["cspace"]["max_acceleration"] = list(limits["max_acceleration"])
    kinematics["cspace"]["acceleration_scale"] = [1.0] * len(limits["joint_names"])
    kinematics["cspace"]["velocity_scale"] = [1.0] * len(limits["joint_names"])
    # Planning owns six arm DOFs. Both jaws stay open in collision geometry;
    # perception and the controller retain their independent seven-joint model.
    kinematics["lock_joints"] = {"joint7": -0.045499}
    # Only finger contact is intentional; attached geometry still checks the
    # gripper housing and every arm link.
    kinematics.setdefault("self_collision_ignore", {})["attached_object"] = [
        "tip_left", "tip_right"]
    for key, value in list(kinematics["cspace"].items()):
        if isinstance(value, list) and len(value) == 7:
            kinematics["cspace"][key] = value[:6]
    urdf = Path(kinematics["urdf_path"])
    if not urdf.is_absolute():
        raise ValueError("Export requires a resolved absolute urdf_path")
    tree = ET.parse(urdf)
    for name, lower, upper in zip(limits["joint_names"], limits["lower"], limits["upper"], strict=True):
        joint = tree.find(f"joint[@name='{name}']")
        bound = joint.find("limit") if joint is not None else None
        if (bound is None or not np.isfinite([lower, upper]).all() or lower >= upper
                or lower < float(bound.get("lower")) - 1e-9
                or upper > float(bound.get("upper")) + 1e-9):
            raise ValueError(f"Controller soft limits are incompatible with URDF {name}")
        # Round toward the interior: float32 exports must not round outside
        # the driver's double-precision soft limits.
        lo = np.nextafter(np.float32(lower), np.float32(np.inf))
        hi = np.nextafter(np.float32(upper), np.float32(-np.inf))
        bound.set("lower", str(float(lo)))
        bound.set("upper", str(float(hi)))
    for mesh in tree.findall(".//mesh"):
        filename = mesh.get("filename")
        if "://" not in filename and not Path(filename).is_absolute():
            mesh.set("filename", str((urdf.parent / filename).resolve()))
    for name, velocity, effort in zip(limits["joint_names"], limits["max_velocity"],
                                      limits["max_effort"], strict=True):
        if not np.isfinite([velocity, effort]).all() or min(velocity, effort) <= 0:
            raise ValueError("Controller velocity and effort limits must be positive")
        bound = tree.find(f"joint[@name='{name}']/limit")
        bound.set("velocity", str(velocity))
        bound.set("effort", str(effort))
    output.mkdir(parents=True, exist_ok=False)
    planned_urdf = output / "robot.planning.urdf"
    tree.write(planned_urdf, encoding="unicode", xml_declaration=True)
    # Match the controller's point payload at ee_link, expressed in the
    # planning attachment frame (fixed to franka_gripper).
    import yourdfpy
    robot = yourdfpy.URDF.load(str(planned_urdf), load_meshes=False)
    payload_com = robot.get_transform("ee_link", "franka_gripper")[:3, 3]
    np.asarray(payload_com, dtype=np.float32).tofile(output / "payload_com.f32")
    kinematics["urdf_path"] = str(planned_urdf.resolve())
    kinematics["cspace"]["position_limit_clip"] = 0.0
    target = output / "robot.planning.yml"
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "controller_limits.json").write_text(json.dumps(limits, indent=2) + "\n")
    return target


def verify_limits(output: Path, limits: dict) -> None:
    """Reject exports where any solver retained the wider URDF limits."""
    lower, upper = np.asarray(limits["lower"][:6]), np.asarray(limits["upper"][:6])
    names = json.loads((output / "robot_kinematics_manifest.json").read_text())["joint_names"]
    if names != limits["joint_names"][:6]:
        raise ValueError("Exported joint order differs from controller")
    bounds = []
    for prefix in ("ik", "trajopt"):
        bounds.append(np.fromfile(output / f"{prefix}_position_bounds.f32", dtype=np.float32).reshape(2, -1))
    for lo_name, hi_name in (("rrt_position_lower", "rrt_position_upper"),):
        bounds.append(np.stack([np.fromfile(output / f"{name}.f32", dtype=np.float32)
                                for name in (lo_name, hi_name)]))
    for bound in bounds:
        if (bound.shape != (2, len(lower)) or not np.isfinite(bound).all()
                or np.any(bound[0] < lower) or np.any(bound[1] > upper)
                or not np.allclose(bound[0], lower, atol=1e-6, rtol=0)
                or not np.allclose(bound[1], upper, atol=1e-6, rtol=0)):
            raise ValueError("Exported IK/RRT/TrajOpt limits do not match controller soft limits")
    # cuRobo's IK seed interval intentionally adds its own inward safety margin.
    seed_lo = np.fromfile(output / "joint_position_lower.f32", dtype=np.float32)
    seed_hi = np.fromfile(output / "joint_position_upper.f32", dtype=np.float32)
    if (seed_lo.shape != lower.shape or seed_hi.shape != upper.shape
            or not np.isfinite([seed_lo, seed_hi]).all()
            or np.any(seed_lo < lower) or np.any(seed_hi > upper)
            or np.any(seed_lo >= seed_hi)):
        raise ValueError("Exported seed interval exceeds controller soft limits")
    acceleration = np.asarray(limits["max_acceleration"][:6], dtype=np.float32)
    velocity = np.asarray(limits["max_velocity"][:6], dtype=np.float32)
    effort = np.asarray(limits["max_effort"][:6], dtype=np.float32)
    for filename, expected in (
        ("trajopt_acceleration_bounds.f32", np.stack([-acceleration, acceleration])),
        ("motion_max_acceleration.f32", acceleration),
        ("trajopt_velocity_bounds.f32", np.stack([-velocity, velocity])),
        ("ik_velocity_bounds.f32", np.stack([-velocity, velocity])),
        ("motion_max_velocity.f32", velocity),
        ("rnea_effort_bounds.f32", np.stack([-effort, effort])),
    ):
        actual = np.fromfile(output / filename, dtype=np.float32)
        if not np.array_equal(actual, expected.ravel()):
            raise ValueError(f"Exported limits differ from controller: {filename}")


def verify_grasp_geometry(output: Path) -> None:
    """The provisional fit's local frame must equal the exported attachment frame."""
    metadata = json.loads((output / "robot_kinematics_manifest.json").read_text())
    attachment = metadata.get("source", {}).get("attachment", {})
    if (attachment.get("link_name") != "attached_object"
            or attachment.get("sphere_capacity") != 32
            or metadata.get("tool_frames") != [attachment.get("parent_link_name")]):
        raise ValueError("Planning requires 32 attached_object spheres fixed at the single tool frame")


def configure_linear_motion_weights(output: Path, position: float, orientation: float) -> None:
    """Set native constrained-path weights; free-motion costs are independent."""
    weights = np.asarray([position, orientation], dtype="<f4")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Linear motion weights must be finite and positive")
    target = output / "trajopt_tool_pose_weight.f32"
    if np.fromfile(target, dtype="<f4").shape != (2,):
        raise ValueError("Expected position and orientation weights in planning export")
    weights.tofile(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New artifact directory")
    parser.add_argument("--curobo-root", type=Path,
                        default=CUROBO_ROOT)
    parser.add_argument("--target-device", type=Path,
                        help="Device JSON from curobo_dev's export_device.py; defaults to the local GPU")
    parser.add_argument("--max-voxel-grids", type=int, default=2)
    parser.add_argument("--max-ik-goalset", type=int, default=100,
                        help="IK goal capacity; native deployment evaluates up to 100 grasps")
    parser.add_argument("--linear-position-weight", type=float, default=1_000_000.0)
    parser.add_argument("--linear-orientation-weight", type=float, default=100_000.0)
    args, extra = parser.parse_known_args()
    if args.target_device is not None:
        extra += ["--target-device", str(args.target_device.expanduser().resolve(strict=True))]
    if (not np.isfinite([args.linear_position_weight, args.linear_orientation_weight]).all()
            or min(args.linear_position_weight, args.linear_orientation_weight) <= 0):
        parser.error("linear motion weights must be finite and positive")
    if args.max_voxel_grids < 2:
        parser.error("deployment planning requires full and other-objects ESDF grids")
    if args.max_ik_goalset < 100:
        parser.error("native deployment requires IK goal capacity of at least 100")
    from robot_pipeline._controller_contract import joint_limits
    limits = dict(joint_limits())
    output = args.out.resolve()
    config = prepare_config(args.robot_config.resolve(), output, limits)
    subprocess.run([sys.executable, str(args.curobo_root / "cpp_runtime/robot/tools/export_robot.py"),
                    "--robot-config", str(config), "--out", str(output),
                    "--max-voxel-grids", str(args.max_voxel_grids),
                    "--max-ik-goalset", str(args.max_ik_goalset), *extra], check=True)
    configure_linear_motion_weights(output, args.linear_position_weight,
                                    args.linear_orientation_weight)
    verify_limits(output, limits)
    verify_grasp_geometry(output)
    print(f"Verified controller soft limits for IK, RRT, TrajOpt and seed bounds: {output}")


if __name__ == "__main__":
    main()
