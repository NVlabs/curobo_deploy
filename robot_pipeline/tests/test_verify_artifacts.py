# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

VERIFY_SCRIPT = Path(__file__).resolve().parents[1] / "tools/verify_artifacts.py"
MAPPER_CONFIG = json.loads((VERIFY_SCRIPT.parent / "mapping/mapper_single.json").read_text())


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _base_manifest(root: Path) -> None:
    _write_json(
        root / "manifest.json",
        {
            "format_version": 1,
            "target": {"gpu": "test"},
            "artifacts": {},
            "artifact_directories": {},
        },
    )


def test_verify_artifacts_rejects_stale_curobo_bundles(tmp_path: Path) -> None:
    _base_manifest(tmp_path)
    for relative in ("mapper/single",):
        _write_json(
            tmp_path / relative / "mapper_aot_manifest.json",
            {"kernels": {"integrate_voxels_kernel": {}}},
        )

    result = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifact-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "stale SceneFields mapper artifact mapper/single" in result.stderr
    assert "missing planning artifact" in result.stderr


@pytest.mark.parametrize("arm_only", [False, True])
def test_verify_artifacts_accepts_current_curobo_contract(tmp_path: Path, arm_only: bool) -> None:
    _base_manifest(tmp_path)
    required_kernels = {
        "seed_esdf_sites_gather_kernel": {},
        "seed_esdf_sites_gather_semantic_kernel": {},
        "compute_esdf_from_min_tsdf_kernel": {},
        "compute_esdf_from_min_tsdf_semantic_kernel": {},
        "prepare_semantic_categorical_keep_kernel": {},
        "mark_instance_removal_blocks_kernel": {},
        "remove_instance_geometry_kernel": {},
        "compact_surface_points_kernel": {},
        "count_point_edges_kernel": {},
        "sample_point_edges_kernel": {},
        "set_point_query_kernel": {},
        "set_point_target_class_kernel": {},
        "pose_refiner_count_valid_depth_kernel": {},
        "pose_refiner_initialize_state_kernel": {},
        "pose_refiner_solve_candidate_kernel": {},
        "pose_refiner_accept_candidate_kernel": {},
        "pose_refiner_copy_best_pose_kernel": {},
    }
    for relative in ("mapper/single",):
        _write_json(
            tmp_path / relative / "mapper_aot_manifest.json",
            {"schema_version": 2, "kernels": required_kernels, "config": MAPPER_CONFIG},
        )
    robot_root = tmp_path / "robot/yam_curobo_runtime"
    for name in (
        "robot_ik_manifest.json",
        "robot_rrt_manifest.json",
        "robot_trajopt_manifest.json",
        "robot_motion_manifest.json",
    ):
        _write_json(robot_root / name, {})
    _write_json(
        robot_root / "robot_kinematics_manifest.json",
        {
            "joint_names": [f"joint{i}" for i in range(1, 7)] if arm_only else ["joint1"],
            "link_names": ["base", "franka_gripper", "attached_object"],
            "num_tool_frames": 1,
            "tool_frames": ["franka_gripper"],
            "source": {
                "attachment": {
                    "link_name": "attached_object",
                    "parent_link_name": "franka_gripper",
                    "sphere_capacity": 32,
                }
            }
        },
    )
    _write_json(
        tmp_path
        / "robot/yam_curobo_perception/robot_kinematics_manifest.json",
        {
            "joint_names": [f"joint{i}" for i in range(1, 8)] if arm_only else ["joint1"],
            "link_names": ["base", "franka_gripper", "attached_object"],
            "tool_frames": ["base", "franka_gripper", "attached_object"],
        },
    )

    result = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifact-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "verified 0 artifact entries for test" in result.stdout

    # The release inventory lives with the target exports, not in this repo.
    (tmp_path / "manifest.json").unlink()
    payload = tmp_path / "weights.bin"
    payload.write_bytes(b"original")
    command = [sys.executable, str(VERIFY_SCRIPT), "--artifact-dir", str(tmp_path)]
    created = subprocess.run(command + ["--write-manifest", "--gpu", "test"],
                             capture_output=True, text=True)
    assert created.returncode == 0, created.stderr
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["artifacts"]["weights.bin"]["sha256"]) == 64
    duplicate = subprocess.run(command + ["--write-manifest", "--gpu", "test"],
                               capture_output=True, text=True)
    assert duplicate.returncode != 0
    payload.write_bytes(b"tampered")  # Same size; hash verification must detect it.
    corrupted = subprocess.run(command, capture_output=True, text=True)
    assert corrupted.returncode != 0 and "checksum weights.bin" in corrupted.stderr


@pytest.mark.parametrize("schema_version", [None, 1, 3])
def test_verify_artifacts_rejects_wrong_mapper_schema(
    tmp_path: Path, schema_version: int | None
) -> None:
    """Matching kernel names cannot make an incompatible ESDF argument layout valid."""
    import runpy

    _base_manifest(tmp_path)
    required = runpy.run_path(str(VERIFY_SCRIPT))["REQUIRED_MAPPER_KERNELS"]
    _write_json(
        tmp_path / "mapper/single/mapper_aot_manifest.json",
        {"schema_version": schema_version, "kernels": {name: {} for name in required}},
    )
    result = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT), "--artifact-dir", str(tmp_path)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "expected schema 2 for source-aware ESDF; re-export" in result.stderr
    assert "missing kernels" not in result.stderr


@pytest.mark.parametrize("name,value", [
    ("num_cameras", 2), ("image_height", 32), ("image_width", 40),
    ("feature_dim", 8), ("block_size", 4), ("color_grid_size", 4),
    ("feature_block_grid_size", 4), ("instance_grid_size", 4),
    ("voxel_size", 0), ("voxel_size", float("nan")),
    ("esdf_voxel_size", .01), ("esdf_voxel_size", float("inf")),
    ("num_cameras", True),
])
def test_mapper_configuration_matches_deployment_contract(tmp_path, name, value):
    import runpy

    namespace = runpy.run_path(str(VERIFY_SCRIPT))
    config = {**MAPPER_CONFIG, name: value}
    _write_json(tmp_path / "mapper/single/mapper_aot_manifest.json", {
        "schema_version": 2, "config": config,
        "kernels": {name: {} for name in namespace["REQUIRED_MAPPER_KERNELS"]},
    })
    failures = namespace["runtime_contract_failures"](tmp_path)
    assert any("incompatible mapper mapper/single" in error and name in error for error in failures)


def test_mapper_configuration_is_required(tmp_path):
    import runpy

    namespace = runpy.run_path(str(VERIFY_SCRIPT))
    _write_json(tmp_path / "mapper/single/mapper_aot_manifest.json", {
        "schema_version": 2,
        "kernels": {name: {} for name in namespace["REQUIRED_MAPPER_KERNELS"]},
    })
    assert any("missing mapper configuration" in error
               for error in namespace["runtime_contract_failures"](tmp_path))
