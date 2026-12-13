# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-camera calibration from native perception and packaged robot surfaces.

No motor commands, development checkouts, PyTorch, or source-mesh loaders are used.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

from .calibration_poses import fit_shared_transform
from .transforms import validate_transform


def _string(stream):
    raw = stream.read(4)
    if len(raw) != 4:
        raise ValueError("Truncated robot geometry")
    (count,) = struct.unpack("<I", raw)
    if not 0 < count <= 256:
        raise ValueError("Invalid robot geometry name")
    value = stream.read(count)
    if len(value) != count:
        raise ValueError("Truncated robot geometry name")
    return value.decode()


def robot_link_names(path):
    with Path(path).open("rb") as stream:
        if stream.read(8) != b"YAMSPH1\0":
            raise ValueError("Unsupported perception robot geometry")
        version, joints, links, _ = struct.unpack("<4I", stream.read(16))
        if version != 1 or joints != 7 or not 1 <= links <= 32767:
            raise ValueError("Invalid perception robot geometry")
        _string(stream)
        for _ in range(joints):
            _string(stream)
        return [_string(stream) for _ in range(links)]


class RobotSurface:
    """Area-weighted visual triangles in their exported link-local frames."""

    def __init__(self, path, link_names, samples=30000):
        with Path(path).open("rb") as stream:
            if stream.read(8) != b"VIZROB2\0":
                raise ValueError("Unsupported bundled visual robot")
            version, nv, nf, nl = struct.unpack("<4I", stream.read(16))
            if (
                version != 2
                or not 0 < nv < 10000000
                or not 0 < nf < 10000000
                or not 0 < nl < 32768
            ):
                raise ValueError("Invalid bundled visual geometry dimensions")
            _string(stream)
            names = [_string(stream) for _ in range(nl)]

            def array(dtype, count):
                data = stream.read(np.dtype(dtype).itemsize * count)
                result = np.frombuffer(data, dtype=dtype)
                if len(result) != count:
                    raise ValueError("Truncated visual robot")
                return result

            vertices = array("<f4", nv * 3).reshape(-1, 3)
            faces = array("<u4", nf * 3).reshape(-1, 3)
            links = array("<u4", nv)
        if not np.isfinite(vertices).all() or faces.max() >= nv or links.max() >= nl:
            raise ValueError("Invalid visual robot vertices or topology")
        mapping = np.asarray([link_names.index(name) for name in names])
        triangle_links = links[faces]
        if not np.all(triangle_links == triangle_links[:, :1]):
            raise ValueError("Visual triangles cross robot links")
        triangles = vertices[faces].astype(np.float64)
        cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        areas = np.linalg.norm(cross, axis=1)
        if areas.sum() <= 0:
            raise ValueError("Robot surface is empty")
        rng = np.random.default_rng(0)
        indices = rng.choice(nf, samples, p=areas / areas.sum())
        selected = triangles[indices]
        uv = rng.random((samples, 2))
        uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
        self.points = (
            selected[:, 0]
            + uv[:, :1] * (selected[:, 1] - selected[:, 0])
            + uv[:, 1:] * (selected[:, 2] - selected[:, 0])
        )
        self.normals = cross[indices] / areas[indices, None]
        self.links = mapping[triangle_links[indices, 0]]
        self.vertices = vertices.copy()
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        self.vertex_links = mapping[links]
        self.link_count = len(link_names)

    def _transforms(self, positions, quaternions):
        from scipy.spatial.transform import Rotation

        positions = np.asarray(positions).reshape(-1, 3)
        q = np.asarray(quaternions).reshape(-1, 4)
        if (
            len(positions) != self.link_count
            or len(q) != self.link_count
            or not np.isfinite(positions).all()
            or not np.isfinite(q).all()
        ):
            raise ValueError("Robot FK does not match bundled surfaces")
        if np.any(np.abs(np.linalg.norm(q, axis=1) - 1) > 0.005):
            raise ValueError("Invalid FK rotation")
        return positions, Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()

    def at(self, positions, quaternions):
        positions, rotations = self._transforms(positions, quaternions)
        matrices = rotations[self.links]
        return (
            np.einsum("nij,nj->ni", matrices, self.points) + positions[self.links],
            np.einsum("nij,nj->ni", matrices, self.normals),
        )

    def mesh_at(self, positions, quaternions):
        positions, rotations = self._transforms(positions, quaternions)
        return np.ascontiguousarray(
            np.einsum("nij,nj->ni", rotations[self.vertex_links], self.vertices)
            + positions[self.vertex_links],
            dtype=np.float32,
        )


def robot_points(depth, probability, calibration, *, threshold=0.5, maximum=1000):
    from scipy.ndimage import binary_erosion

    depth = np.asarray(depth).squeeze()
    probability = np.asarray(probability).squeeze()
    if depth.shape != probability.shape or depth.ndim != 2:
        raise ValueError("Depth and robot segmentation grids differ")
    mask = (
        (probability >= threshold)
        & np.isfinite(depth)
        & (depth >= 0.2)
        & (depth <= 8.0)
    )
    mask = binary_erosion(mask, structure=np.ones((3, 3)), iterations=1)
    rows, columns = np.nonzero(mask)
    if len(rows) > maximum:
        indices = np.random.default_rng(0).choice(len(rows), maximum, replace=False)
        rows, columns = rows[indices], columns[indices]
    z = depth[rows, columns]
    return np.column_stack(
        (
            (columns - calibration["cx"]) * z / calibration["fx"],
            (rows - calibration["cy"]) * z / calibration["fy"],
            z,
        )
    ).astype(np.float32)


def stationary_status(client):
    status = client.status()
    feedback = status.feedback
    if status.error or status.pending or feedback is None:
        raise ValueError("Wait for fresh, acknowledged robot feedback")
    if feedback.accepted != feedback.applied:
        raise ValueError("Wait until the controller has acknowledged its last command")
    age = time.monotonic_ns() - feedback.sample_ns
    q, velocity = np.asarray(feedback.position), np.asarray(feedback.velocity)
    if not 0 <= age <= 250000000 or feedback.state != 1 or feedback.fault:
        raise ValueError("Robot must be holding without faults before capture")
    if (
        q.shape != (7,)
        or velocity.shape != (7,)
        or not np.isfinite(q).all()
        or not np.isfinite(velocity).all()
    ):
        raise ValueError("Invalid robot feedback")
    if np.any(np.abs(velocity) > np.asarray([0.02] * 6 + [0.002])):
        raise ValueError("Wait until the robot is stationary")
    return status


def stationary_feedback(client):
    return np.asarray(stationary_status(client).feedback.position, dtype=np.float32)


def filter_observation(points, surface, initial, maximum_distance=0.08):
    """Reject segmentation/depth background using the supplied local pose seed."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid robot observation")
    initial = validate_transform(initial, "initial camera pose")
    base = (points - initial[:3, 3]) @ initial[:3, :3]
    distance, _ = cKDTree(surface[0]).query(base)
    keep = distance <= maximum_distance
    if keep.sum() < max(1000, len(points) // 2):
        raise ValueError(
            "Too little robot depth agrees with the initial camera pose. This workflow requires an approximate existing calibration."
        )
    return points[keep], dict(
        raw_points=len(points),
        retained_points=int(keep.sum()),
        retained_fraction=float(keep.mean()),
        maximum_distance_m=maximum_distance,
    )


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def segmentation_settings(state, camera_serial):
    """Start from working operator thresholds, then camera-bound calibration preferences."""
    state = Path(state)
    values = dict(robot_score=0.5, mask_threshold=0.5, mask_dilation=0)
    sources = []
    common = state / "viewer_settings.json"
    if common.is_file():
        record = json.loads(common.read_text()).get("values", {})
        sources.append(
            dict(
                robot_score=record.get("robot_score_threshold", 0.5),
                mask_threshold=record.get("robot_mask_threshold", 0.5),
                mask_dilation=record.get("robot_mask_dilation_px", 0),
            )
        )
    saved = state / "calibration/segmentation_settings.json"
    if saved.is_file():
        record = json.loads(saved.read_text())
        if str(record.get("camera_serial")) == str(camera_serial):
            sources.append(record)
    for source in sources:
        for key, low, high in [
            ("robot_score", 0.01, 1.0),
            ("mask_threshold", 0.0, 1.0),
            ("mask_dilation", 0, 16),
        ]:
            value = source.get(key, values[key])
            if (
                isinstance(value, (float, int))
                and np.isfinite(value)
                and low <= value <= high
            ):
                if key != "mask_dilation" or type(value) is int:
                    values[key] = value
    return values


class CalibrationSession:
    def __init__(self, root, state, controller_socket, *, client=None):
        from ._execution import ControllerClient, ExecutionMode
        from .runtime import PerceptionRuntime

        self.root, self.directory = Path(root), Path(state) / "calibration"
        self.manifest = json.loads((self.root / "bundle/deployment.json").read_text())
        self.bundle = self.root / "bundle"
        camera, assets = self.manifest["cameras"][0], self.manifest["assets"]
        self.camera = camera
        self.seed = np.linalg.inv(
            np.asarray(camera["robot_from_camera"]).reshape(4, 4)
        ).astype(np.float32)
        self.links = robot_link_names(self.bundle / assets["robot"])
        self.surface = RobotSurface(self.bundle / assets["visual_robot"], self.links)
        self.runner = PerceptionRuntime(
            self.bundle / assets["perception"],
            robot_model=self.bundle / assets["robot"],
            calibration_map=self.bundle / camera["rectification"],
        )
        self.client = (
            client
            if client is not None
            else ControllerClient(str(controller_socket), ExecutionMode.Execute)
        )
        self.opened = False
        self.observations, self.surfaces = [], []
        self.meshes, self.joints = [], []
        thresholds = segmentation_settings(state, camera["identity"])
        self.robot_score, self.mask_threshold, self.mask_dilation = (
            thresholds[k] for k in ("robot_score", "mask_threshold", "mask_dilation")
        )
        self.global_fit = False
        self.paths = []
        self.observation_quality = []
        self.candidate = None
        self.preview = None
        self.contract = dict(
            camera_serial=camera["identity"],
            rectification_bytes=(self.bundle / camera["rectification"]).stat().st_size,
            robot_bytes=(self.bundle / assets["robot"]).stat().st_size,
            visual_bytes=(self.bundle / assets["visual_robot"]).stat().st_size,
            perception=json.loads(
                (self.bundle / assets["perception"] / "manifest.json").read_text()
            ),
            observation_filter=dict(
                maximum_robot_distance_m=0.08, minimum_retained_fraction=0.5
            ),
        )
        self.contract["capture_schema"] = "native-3d-calibration/1"

    @property
    def display_transform(self):
        return (
            self.seed
            if self.candidate is None
            else np.asarray(self.candidate["camera_from_base"], dtype=np.float32)
        )

    def open_camera(self):
        if not self.opened:
            if self.camera.get("camera_settings"):
                from ._native_runtime import set_camera_controls

                set_camera_controls(
                    self.camera["device"], self.camera["camera_settings"]
                )
            self.runner.open_camera(
                self.camera["device"],
                calibration_map=self.bundle / self.camera["rectification"],
                fps=self.manifest.get("source", {}).get("fps", 60),
            )
            self.opened = True

    def frame(self, joints):
        self.open_camera()
        self.runner.set_robot_mask_dilation(self.mask_dilation)
        return self.runner.capture(
            robot_joints=joints,
            camera_from_base=None if self.global_fit else self.display_transform,
        )

    def capture(self, frames=20):
        self.candidate = None
        q = stationary_feedback(self.client)
        self.open_camera()
        self.runner.set_robot_mask_dilation(self.mask_dilation)
        self.runner.reset_depth_history()
        collected = []
        peak_score = 0.0
        for frame_index in range(frames + 6):
            current = stationary_feedback(self.client)
            if np.any(np.abs(current - q) > np.asarray([0.005] * 6 + [0.0005])):
                raise ValueError("Robot moved during capture; capture discarded")
            result = self.runner.capture(
                robot_joints=current,
                camera_from_base=None if self.global_fit else self.seed,
            )
            timestamp = (
                result["capture_timestamp_ns"]
                if result.get("capture_timestamp_monotonic")
                else result["usb_read_timestamp_ns"]
            )
            age = time.monotonic_ns() - int(timestamp)
            if not 0 <= age <= 500000000:
                raise ValueError("Camera frame is stale; capture discarded")
            if frame_index < 6:
                settled = stationary_feedback(self.client)
                if np.any(np.abs(settled - q) > np.asarray([0.005] * 6 + [0.0005])):
                    raise ValueError("Robot moved while settling; capture discarded")
                continue
            data = self.runner.download_cuda_outputs(
                [
                    "depth_m",
                    "robot_mask_fullres_probabilities",
                    "robot_scores",
                    "robot_link_positions",
                    "robot_link_quaternions",
                    "left_rgb",
                ]
            )
            after = stationary_feedback(self.client)
            if np.any(np.abs(after - q) > np.asarray([0.005] * 6 + [0.0005])):
                raise ValueError("Robot moved during capture; capture discarded")
            rgb = np.asarray(data["left_rgb"]).squeeze()
            if rgb.ndim == 3 and rgb.shape[0] == 3:
                rgb = rgb.transpose(1, 2, 0)
            self.preview = np.ascontiguousarray(rgb, dtype=np.uint8)
            score = float(np.max(data["robot_scores"]))
            peak_score = max(peak_score, score)
            if score < self.robot_score:
                continue
            points = robot_points(
                data["depth_m"],
                data["robot_mask_fullres_probabilities"],
                self.runner.calibration,
                threshold=self.mask_threshold,
            )
            if len(points) >= 50:
                collected.append(points)
        if len(collected) < 5 or sum(map(len, collected)) < 1000:
            if peak_score < self.robot_score:
                raise ValueError(
                    f"Robot detection score {peak_score:.3f} is below threshold {self.robot_score:.3f}. Check the live mask and adjust Robot detection threshold."
                )
            raise ValueError(
                f"Too little robot depth: {len(collected)}/{frames} usable frames. Check the live mask, Mask threshold and dilation, then capture again."
            )
        raw_points = np.concatenate(collected)
        surface = self.surface.at(
            data["robot_link_positions"], data["robot_link_quaternions"]
        )
        if self.global_fit:
            points, quality = (
                raw_points,
                dict(
                    raw_points=len(raw_points),
                    retained_points=len(raw_points),
                    retained_fraction=1.0,
                    global_initialization=True,
                ),
            )
        else:
            points, quality = filter_observation(raw_points, surface, self.seed)
        vertices = self.surface.mesh_at(
            data["robot_link_positions"], data["robot_link_quaternions"]
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"capture-{time.time_ns()}.npz"
        np.savez_compressed(
            path,
            points_camera=points,
            raw_points_camera=raw_points,
            surface_points=surface[0],
            surface_normals=surface[1],
            capture_quality=json.dumps(quality),
            mesh_vertices_base=vertices,
            capture_settings=json.dumps(
                dict(
                    robot_score=self.robot_score,
                    mask_threshold=self.mask_threshold,
                    mask_dilation=self.mask_dilation,
                    camera_settings=self.camera.get("camera_settings", {}),
                )
            ),
            measured_joints=q,
            preview_rgb=self.preview,
            contract=json.dumps(self.contract),
            accepted_frames=len(collected),
        )
        self.paths.append(path.name)
        self.observations.append(points)
        self.surfaces.append(surface)
        self.candidate = None
        self.observation_quality.append(quality)
        self.meshes.append(vertices)
        self.joints.append(q.copy())
        _write(
            self.directory / "session.json",
            dict(captures=self.paths, contract=self.contract),
        )
        return len(collected), len(points)

    def load_saved(self):
        record = json.loads((self.directory / "session.json").read_text())
        if record["contract"] != self.contract:
            raise ValueError(
                "Saved captures belong to different robot, camera, or model assets"
            )
        observations, surfaces, paths, quality, meshes, joints = [], [], [], [], [], []
        for name in record["captures"]:
            path = (self.directory / name).resolve()
            if (
                not path.is_relative_to(self.directory.resolve())
                or path.suffix != ".npz"
            ):
                raise ValueError("Invalid saved capture path")
            with np.load(path, allow_pickle=False) as data:
                if json.loads(str(data["contract"].item())) != self.contract:
                    raise ValueError("Saved capture contract mismatch")
                points, vertices, normals = (
                    np.asarray(data[key]).copy()
                    for key in ("points_camera", "surface_points", "surface_normals")
                )
                if any(
                    v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                    for v in (points, vertices, normals)
                ):
                    raise ValueError("Invalid saved point cloud")
                if len(vertices) != len(normals) or len(points) < 1000:
                    raise ValueError("Invalid saved calibration surface")
                self.preview = np.asarray(data["preview_rgb"]).copy()
                if (
                    self.preview.shape != (720, 1280, 3)
                    or self.preview.dtype != np.uint8
                ):
                    raise ValueError("Invalid saved calibration preview")
                observations.append(points)
                surfaces.append((vertices, normals))
                paths.append(name)
                quality.append(json.loads(str(data["capture_quality"].item())))
                mesh = np.asarray(data["mesh_vertices_base"], dtype=np.float32).copy()
                q = np.asarray(data["measured_joints"], dtype=np.float32).copy()
                if (
                    mesh.shape != self.surface.vertices.shape
                    or not np.isfinite(mesh).all()
                    or q.shape != (7,)
                    or not np.isfinite(q).all()
                ):
                    raise ValueError("Invalid saved robot mesh or measured joints")
                meshes.append(mesh)
                joints.append(q)
        self.observations, self.surfaces, self.paths = observations, surfaces, paths
        self.observation_quality = quality
        self.meshes, self.joints = meshes, joints
        self.candidate = None
        return len(paths)

    def fit(self):
        self.candidate = None
        initial = self.seed
        native_metrics = None
        if self.meshes:
            from ._calibration import PoseCalibration

            solver = PoseCalibration(
                str(self.root / "runtime/share/calibration-kernels")
            )
            result = solver.detect(
                self.meshes[0],
                self.surface.faces,
                np.ascontiguousarray(self.observations[0], dtype=np.float32),
                None if self.global_fit else initial,
            )
            if not result.success or not np.isfinite(result.surface_rms):
                raise ValueError(
                    result.error
                    or "Native mesh alignment failed or returned a non-finite error"
                )
            initial = result.camera_from_base
            native_metrics = dict(
                surface_rms_m=result.surface_rms,
                valid_ratio=result.valid_ratio,
                icp_mean_distance_m=result.icp_mean_distance,
                global_initialization=self.global_fit,
            )
        transform, errors, iterations = fit_shared_transform(
            self.observations, self.surfaces, initial
        )
        if not errors or not np.isfinite(errors).all():
            raise ValueError(
                "Alignment returned missing or non-finite errors"
            )
        self.candidate = dict(
            format="viz_robot_camera_calibration_v1",
            camera_serial=self.camera["identity"],
            camera_from_base=validate_transform(
                transform, "fitted camera pose"
            ).tolist(),
            robot_from_camera=np.linalg.inv(transform).tolist(),
            alignment_errors_m=errors,
            iterations=iterations,
            observations=len(errors),
            created_unix_s=time.time(),
            capture_quality=self.observation_quality,
            native_registration=native_metrics,
            camera_settings=self.camera.get("camera_settings", {}),
            validation="candidate_visual_inspection_required",
        )
        _write(self.directory / "candidate.json", self.candidate)
        # Preview/refine the fitted pose in memory; only Apply changes deployment.
        self.seed = np.asarray(transform, dtype=np.float32).copy()
        return errors

    def clear(self):
        library = self.directory / "session.json"
        if library.is_file():
            library.replace(self.directory / f"session-archived-{time.time_ns()}.json")
        self.observations, self.surfaces, self.paths, self.observation_quality = (
            [],
            [],
            [],
            [],
        )
        self.meshes, self.joints = [], []
        self.candidate = None
        self.runner.reset_depth_history()

    def apply(self, confirmed):
        if not confirmed or self.candidate is None:
            raise ValueError(
                "Fit and visually confirm the candidate before applying it"
            )
        path = self.root / "bundle/deployment.json"
        current = json.loads(path.read_text())
        if current["cameras"][0]["identity"] != self.camera["identity"]:
            raise ValueError("Camera changed since calibration started")
        _write(
            self.directory / f"previous-{time.time_ns()}.json",
            dict(robot_from_camera=current["cameras"][0]["robot_from_camera"]),
        )
        record = dict(self.candidate, validation="operator_visually_confirmed")
        _write(self.directory / "camera_from_robot.json", record)
        current["cameras"][0]["robot_from_camera"] = (
            np.asarray(record["robot_from_camera"]).reshape(-1).tolist()
        )
        _write(path, current)
        self.manifest, self.seed = (
            current,
            np.asarray(record["camera_from_base"], dtype=np.float32),
        )
        self.candidate = None

    def close(self):
        if self.opened:
            self.runner.close_camera()
            self.opened = False
        self.client = None

    def save_segmentation_settings(self):
        _write(
            self.directory / "segmentation_settings.json",
            dict(
                camera_serial=self.camera["identity"],
                robot_score=self.robot_score,
                mask_threshold=self.mask_threshold,
                mask_dilation=self.mask_dilation,
            ),
        )
