#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify target artifact contracts and the inventory stored beside them."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

REQUIRED_MAPPER_SCHEMA = 2
REQUIRED_MAPPER_KERNELS = frozenset(
    {
        "seed_esdf_sites_gather_kernel",
        "seed_esdf_sites_gather_semantic_kernel",
        "compute_esdf_from_min_tsdf_kernel",
        "compute_esdf_from_min_tsdf_semantic_kernel",
        "prepare_semantic_categorical_keep_kernel",
        "mark_instance_removal_blocks_kernel",
        "remove_instance_geometry_kernel",
        "set_point_query_kernel",
        "set_point_target_class_kernel",
        "count_point_edges_kernel",
        "sample_point_edges_kernel",
        "compact_surface_points_kernel",
        "pose_refiner_count_valid_depth_kernel",
        "pose_refiner_initialize_state_kernel",
        "pose_refiner_solve_candidate_kernel",
        "pose_refiner_accept_candidate_kernel",
        "pose_refiner_copy_best_pose_kernel",
    }
)
REQUIRED_ROBOT_MANIFESTS = (
    "robot_kinematics_manifest.json",
    "robot_ik_manifest.json",
    "robot_rrt_manifest.json",
    "robot_trajopt_manifest.json",
    "robot_motion_manifest.json",
)


def directory_summary(path: Path, patterns: list[str]) -> tuple[int, int]:
    files = {file for pattern in patterns for file in path.glob(pattern) if file.is_file()}
    return len(files), sum(file.stat().st_size for file in files)


def runtime_contract_failures(root: Path) -> list[str]:
    """Return incompatibilities with the current native mapper/planner ABI."""
    failures: list[str] = []
    for relative in ("mapper/single",):
        manifest_path = root / relative / "mapper_aot_manifest.json"
        if not manifest_path.is_file():
            failures.append(f"missing runtime manifest {relative}/mapper_aot_manifest.json")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            failures.append(f"invalid runtime manifest {relative}: {error}")
            continue
        if not isinstance(manifest, dict):
            failures.append(f"invalid runtime manifest {relative}: expected a JSON object")
            continue
        if manifest.get("schema_version") != REQUIRED_MAPPER_SCHEMA:
            failures.append(
                f"stale SceneFields mapper artifact {relative}: expected schema "
                f"{REQUIRED_MAPPER_SCHEMA} for source-aware ESDF; re-export with "
                "the matching SceneFields exporter"
            )
        missing = sorted(REQUIRED_MAPPER_KERNELS - set(manifest.get("kernels", {})))
        if missing:
            failures.append(
                f"stale SceneFields mapper artifact {relative}: missing kernels "
                + ", ".join(missing)
            )
        config = manifest.get("config")
        if not isinstance(config, dict):
            failures.append(f"missing mapper configuration {relative}; re-export the artifact")
            continue
        for name, expected in {
            "num_cameras": 1, "image_height": 720, "image_width": 1280,
            "block_size": 8, "color_grid_size": 8, "feature_dim": 4,
            "feature_block_grid_size": 8, "instance_grid_size": 8,
        }.items():
            if type(config.get(name)) is not int or config[name] != expected:
                failures.append(f"incompatible mapper {relative}: {name} must be {expected}")
        for name in ("voxel_size", "esdf_voxel_size"):
            value = config.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                failures.append(f"incompatible mapper {relative}: {name} must be finite and positive")
            elif name == "esdf_voxel_size" and not math.isclose(value, .02, rel_tol=0, abs_tol=1e-7):
                failures.append(f"incompatible mapper {relative}: esdf_voxel_size must be 0.02")

    robot_root = root / "robot/yam_curobo_runtime"
    for name in REQUIRED_ROBOT_MANIFESTS:
        if not (robot_root / name).is_file():
            failures.append(f"missing planning artifact robot/yam_curobo_runtime/{name}")
    kinematics_path = robot_root / "robot_kinematics_manifest.json"
    planning_kinematics: dict[str, object] | None = None
    if kinematics_path.is_file():
        try:
            kinematics = json.loads(kinematics_path.read_text(encoding="utf-8"))
            planning_kinematics = kinematics
            attachment = kinematics.get("source", {}).get("attachment", {})
            if attachment != {
                "link_name": "attached_object",
                "parent_link_name": "franka_gripper",
                "sphere_capacity": 32,
            }:
                failures.append(
                    "robot planning artifact must reserve 32 attached_object "
                    "spheres on franka_gripper"
                )
            if kinematics.get("num_tool_frames") != 1 or kinematics.get(
                "tool_frames"
            ) != ["franka_gripper"]:
                failures.append(
                    "robot planning artifact must export only franka_gripper "
                    "as its tool frame"
                )
        except (OSError, json.JSONDecodeError) as error:
            failures.append(f"invalid robot kinematics manifest: {error}")

    perception_path = (
        root / "robot/yam_curobo_perception/robot_kinematics_manifest.json"
    )
    if not perception_path.is_file():
        failures.append(
            "missing perception FK artifact "
            "robot/yam_curobo_perception/robot_kinematics_manifest.json"
        )
    else:
        try:
            perception = json.loads(perception_path.read_text(encoding="utf-8"))
            if perception.get("tool_frames") != perception.get("link_names"):
                failures.append(
                    "robot perception artifact must export every link as a tool frame"
                )
            if planning_kinematics is not None:
                planning_joints = planning_kinematics.get("joint_names")
                perception_joints = perception.get("joint_names")
                # The planner locks joint7 open; perception follows its real position.
                joints_match = perception_joints == planning_joints or (
                    planning_joints == [f"joint{i}" for i in range(1, 7)]
                    and perception_joints == [f"joint{i}" for i in range(1, 8)]
                )
                if not joints_match or perception.get("link_names") != planning_kinematics.get("link_names"):
                    failures.append("robot planning and perception joint/link orders do not match")
        except (OSError, json.JSONDecodeError) as error:
            failures.append(f"invalid robot perception manifest: {error}")
    return failures


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="External target artifact directory containing manifest.json",
    )
    parser.add_argument("--write-manifest", action="store_true",
                        help="Create a new inventory after validating freshly exported contracts")
    parser.add_argument("--gpu", help="Target GPU label for a new inventory")
    args = parser.parse_args()
    if args.write_manifest and not args.gpu:
        parser.error("--write-manifest requires --gpu")
    root = args.artifact_dir.expanduser().resolve()
    failures = runtime_contract_failures(root)
    manifest_path = root / "manifest.json"
    if args.write_manifest:
        if failures:
            raise SystemExit("artifact verification failed:\n  " + "\n  ".join(failures))
        entries = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path != manifest_path:
                entries[path.relative_to(root).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
        # Exclusive creation prevents accidentally blessing changed artifacts.
        with manifest_path.open("x", encoding="utf-8") as output:
            json.dump({"format_version": 1, "target": {"gpu": args.gpu},
                       "artifacts": entries}, output, indent=2)
            output.write("\n")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["artifacts"].items():
        path = root / relative
        if not path.is_file():
            failures.append(f"missing {relative}")
            continue
        size = path.stat().st_size
        if size != int(expected["bytes"]):
            failures.append(f"size {relative}: {size} != {expected['bytes']}")
            continue
        if expected.get("sha256") and file_sha256(path) != expected["sha256"]:
            failures.append(f"checksum {relative}")
            continue
        print(f"ok  {relative}  {size} bytes")
    for relative, expected in manifest.get("artifact_directories", {}).items():
        path = root / relative
        if not path.is_dir():
            failures.append(f"missing directory {relative}")
            continue
        count, size = directory_summary(path, expected["patterns"])
        if count != int(expected["files"]):
            failures.append(f"file count {relative}: {count} != {expected['files']}")
        elif size != int(expected["bytes"]):
            failures.append(f"size {relative}: {size} != {expected['bytes']}")
        else:
            print(f"ok  {relative}/  {count} files  {size} bytes")
    if failures:
        raise SystemExit("artifact verification failed:\n  " + "\n  ".join(failures))
    total = len(manifest["artifacts"]) + len(manifest.get("artifact_directories", {}))
    print(f"verified {total} artifact entries for {manifest['target']['gpu']}")


if __name__ == "__main__":
    main()
