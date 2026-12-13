# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-taught calibration poses and pose-indexed rigid registration.

This module never commands a robot. A taught endpoint is not a certified path.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]


def robot_identity(robot_yaml: Path) -> dict:
    import yaml

    path = robot_yaml.expanduser().resolve()
    data = path.read_bytes()
    config = yaml.safe_load(data)
    kin = config.get("robot_cfg", config)["kinematics"]
    urdf = Path(kin["urdf_path"])
    if not urdf.is_absolute():
        urdf = Path(kin.get("asset_root_path", path.parent)) / urdf
    return {"config": config, "urdf": urdf.read_text()}


def observation_contract(*paths: Path) -> list[dict]:
    """Describe calibration inputs without reading large model/map files."""
    result = []
    for path in paths:
        path = path.expanduser().resolve()
        stat = path.stat()
        result.append({"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return result


def _joints(values):
    q = np.asarray(values, dtype=np.float64)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite measured joints")
    return q


class PoseSession:
    """Reuse taught targets; never silently reuse observations from an old run."""

    def __init__(self, directory: Path, camera_serial: str, identity: dict | str,
                 *, resume_observations=False, observation_contract=None):
        self.directory = Path(directory).expanduser().resolve()
        self.path = self.directory / "poses.json"
        self.serial = str(camera_serial)
        self.identity = identity
        self.poses = []
        self.observations = {}
        self.observation_paths = {}
        self.observation_metadata = {}
        self.observation_contract = observation_contract
        self.run_id = uuid.uuid4().hex
        if self.path.exists():
            payload = json.loads(self.path.read_text())
            if (payload.get("format") != "robot_calibration_poses_v1"
                    or payload.get("joint_names") != JOINT_NAMES
                    or payload.get("robot_identity") != identity
                    or payload.get("camera_serial") != self.serial):
                raise ValueError("Pose library robot/camera contract mismatch; use a new directory")
            self.poses = payload["poses"]
            for pose in self.poses:
                _joints(pose["positions"])
                if pose.get("confirmation") != "user_confirmed_stationary_pose":
                    raise ValueError("Unconfirmed pose in library")
            if resume_observations and payload.get("observations"):
                if payload.get("observation_contract") != observation_contract:
                    raise ValueError("Saved observations use a different model or rectification map; start a new buffer")
                self.run_id = payload["observation_run"]
                if len(self.run_id) != 32 or any(c not in "0123456789abcdef" for c in self.run_id):
                    raise ValueError("Invalid saved observation run")
                for index, relative in payload["observations"].items():
                    index = int(index)
                    path = (self.directory / relative).resolve()
                    if not path.is_relative_to(self.directory) or not 0 <= index < len(self.poses):
                        raise ValueError("Invalid saved calibration observation")
                    with np.load(path, allow_pickle=False) as sample:
                        q = _joints(sample["measured_joints"])
                        points = np.asarray(sample["points_camera"], dtype=np.float32)
                        frames = int(sample["accepted_frames"])
                        metadata = json.loads(str(sample["capture_settings"].item())) if "capture_settings" in sample else {}
                    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 10
                            or not np.isfinite(points).all() or frames < 1
                            or np.any(np.abs(q - self.poses[index]["positions"]) >
                                      np.array([.03] * 6 + [.003]))):
                        raise ValueError("Invalid saved calibration observation")
                    self.observations[index] = (q.copy(), points.copy(), frames)
                    self.observation_paths[index] = path
                    self.observation_metadata[index] = metadata

    def capture(self, joints, points, accepted_frames, *, confirmed: bool,
                target: int | None = None, capture_settings=None):
        if not confirmed:
            raise ValueError("Confirm this stationary pose is safe before capturing")
        q = _joints(joints)
        points = np.asarray(points, dtype=np.float32)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 10
                or not np.isfinite(points).all() or accepted_frames < 1):
            raise ValueError("Invalid filtered robot observation")
        if target is None:
            if any(np.max(np.abs(q[:6] - np.asarray(p["positions"])[:6])) < .1
                   for p in self.poses):
                raise ValueError("Pose too similar: change at least one arm joint by 0.1 rad")
            target = len(self.poses)
            record = {"positions": q.tolist(), "taught_unix_s": time.time(),
                      "confirmation": "user_confirmed_stationary_pose"}
        else:
            if not 0 <= target < len(self.poses):
                raise ValueError("Invalid saved pose index")
            delta = np.abs(q - np.asarray(self.poses[target]["positions"]))
            if np.any(delta > np.array([.03] * 6 + [.003])):
                raise ValueError("Move to the saved target first (arm tolerance 0.03 rad)")
            record = None
        self.directory.mkdir(parents=True, exist_ok=True)
        observation_dir = self.directory / self.run_id
        observation_dir.mkdir(exist_ok=True)
        path = observation_dir / f"pose_{target:03d}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, points_camera=points, measured_joints=q,
                                accepted_frames=int(accepted_frames), captured_unix_s=time.time(),
                                capture_settings=json.dumps(capture_settings or {}))
        temporary.replace(path)
        if record is not None:
            self.poses.append(record)
        self.observations[target] = (q.copy(), points.copy(), int(accepted_frames))
        self.observation_paths[target] = path
        self.observation_metadata[target] = dict(capture_settings or {})
        self._write_library()
        return target

    def _write_library(self):
        payload = {"format": "robot_calibration_poses_v1", "joint_names": JOINT_NAMES,
                   "camera_serial": self.serial, "robot_identity": self.identity,
                   "safety": "User-confirmed endpoints only; connecting paths are not validated",
                   "poses": self.poses, "observation_run": self.run_id,
                   "observation_contract": self.observation_contract,
                   "observations": {str(i): str(p.relative_to(self.directory))
                                    for i, p in self.observation_paths.items()}}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(self.path)

    def clear(self):
        """Start an empty buffer, retaining previous captures as an archive."""
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.replace(self.directory / f"poses.archived.{time.time_ns()}.json")
        self.poses = []
        self.observations = {}
        self.observation_paths = {}
        self.observation_metadata = {}
        self.run_id = uuid.uuid4().hex
        self._write_library()


def fit_shared_transform(observations, surfaces, initial, *, iterations=30):
    """Robust point-to-plane ICP with a shared SE(3), pose-local matches.

    Each pose has equal sampling weight. Crucially, points may only match the
    robot surface at that observation's measured joints, never another pose.
    CPU fitting is offline; inference and depth filtering remain native CUDA.
    """
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    if not observations:
        raise ValueError("Save at least one observation before fitting")
    if len(observations) != len(surfaces):
        raise ValueError("Each observation requires its matching robot surface")
    transform = np.asarray(initial, dtype=np.float64).copy()
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(transform[:3, :3]) < .99):
        raise ValueError("Initial camera transform is not SE(3)")
    count = min(2000, *(len(p) for p in observations))
    if count < 50:
        raise ValueError("Too few observed points per pose")
    rng = np.random.default_rng(0)
    observations = [np.asarray(p)[rng.choice(len(p), count, replace=False)] for p in observations]
    trees = [cKDTree(s[0]) for s in surfaces]
    for iteration in range(iterations):
        base_points, target_points, target_normals = [], [], []
        for points, (vertices, normals), tree in zip(observations, surfaces, trees):
            base = (points - transform[:3, 3]) @ transform[:3, :3]
            distance, indices = tree.query(base)
            keep = distance <= min(.08, np.quantile(distance, .9))
            if keep.sum() < count // 2:
                raise ValueError("Insufficient overlap at one pose; check initial camera pose")
            base_points.append(base[keep])
            target_points.append(vertices[indices[keep]])
            target_normals.append(normals[indices[keep]])
        source, target, normals = map(np.concatenate, (base_points, target_points, target_normals))

        def residual(x):
            moved = source @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]
            return np.sum((moved - target) * normals, axis=1)

        result = least_squares(residual, np.zeros(6), loss="huber", f_scale=.01,
                               max_nfev=30)
        if not result.success or np.linalg.matrix_rank(result.jac) < 6:
            raise ValueError("Calibration is underconstrained or did not converge; collect diverse poses")
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(result.x[:3]).as_matrix()
        delta[:3, 3] = result.x[3:]
        transform = transform @ np.linalg.inv(delta)
        if np.linalg.norm(result.x) < 1e-6:
            break
    errors = []
    for points, tree in zip(observations, trees):
        distances, _ = tree.query((points - transform[:3, 3]) @ transform[:3, :3])
        errors.append(float(np.sqrt(np.mean(np.square(distances)))))
    return transform.astype(np.float32), errors, iteration + 1
