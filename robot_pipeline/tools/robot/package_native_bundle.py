# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an immutable native deployment bundle from an explicit source spec.

This is an export tool; neither Python nor these source paths are used at runtime.
Destination promotion is atomic and existing bundles are never overwritten.
"""
import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path

CONTRACT = dict(width=1280, height=720, arm_joints=6, perception_joints=7,
                timing_controls=32, planning_grasps=100, diffusion_grasps=100,
                obb_grasps=50, ddpm_steps=20, attachment_spheres=32)


def export_display_mesh(source, target):
    """Export a canonical display mesh; only this export step needs trimesh."""
    import numpy as np
    import trimesh
    mesh = trimesh.load_mesh(source, force="mesh", process=False)
    vertices = np.ascontiguousarray(mesh.vertices, dtype="<f4")
    faces = np.ascontiguousarray(mesh.faces, dtype="<u4")
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or faces.ndim != 2 or faces.shape[1:] != (3,) or
            not 0 < len(vertices) <= 1000000 or not 0 < len(faces) <= 1000000 or
            not np.isfinite(vertices).all() or (faces >= len(vertices)).any()):
        raise ValueError("Invalid gripper display mesh")
    target.write_bytes(b"RDMSH001" + struct.pack("<II", len(vertices), len(faces)) + vertices.tobytes() + faces.tobytes())


def export_grasp_volume(bounds, target):
    """Serialize exact capture-volume bounds, including gripper standoff."""
    import numpy as np
    bounds = np.asarray(bounds, dtype="<f4").reshape(2, 3)
    if not np.isfinite(bounds).all() or not (bounds[0] < bounds[1]).all():
        raise ValueError("Grasp volume requires finite minimum < maximum on each axis")
    target.write_bytes(bounds.tobytes())


def resolve_camera_calibration(camera):
    """Take geometry and image settings from the same serial-bound calibration."""
    from robot_pipeline.camera_controls import validate_camera_settings
    result = dict(camera)
    if "calibration_file" in camera:
        payload = json.loads(Path(camera["calibration_file"]).read_text())
        if str(payload.get("camera_serial")) != str(camera["identity"]):
            raise ValueError("Camera calibration serial does not match bundle camera")
        import numpy as np
        transform = np.asarray(payload["base_from_camera"], dtype=np.float64)
        if transform.shape not in ((4, 4), (16,)) or not np.isfinite(transform).all():
            raise ValueError("Camera calibration requires a finite 4x4 transform")
        result["robot_from_camera"] = transform.reshape(16).tolist()
        saved = validate_camera_settings(payload.get("camera_settings", {}))
        if "camera_settings" in camera and camera["camera_settings"] != saved:
            raise ValueError("Camera settings differ from the selected calibration")
        result["camera_settings"] = saved
    if "camera_settings" in result:
        result["camera_settings"] = validate_camera_settings(result["camera_settings"])
    return result


def package(spec, destination):
    if len(spec.get("cameras", [])) != 1:
        raise ValueError("Deployment requires exactly one camera")
    if {"bin_score", "bin_mask", "held_score", "held_mask"} & spec.get("policy", {}).keys():
        raise ValueError("Only object and robot perception thresholds are supported")
    if "held_engine" in spec["assets"]:
        raise ValueError("Neural attachment engines are unsupported; use voxel geometry")
    if len(spec["regions"]) != len(spec["cameras"]):
        raise ValueError("One object region is required per camera")
    import numpy as np
    depth_source = spec.get("depth_source", "nn")
    if depth_source != "nn":
        raise ValueError("Only SceneFields neural stereo depth (nn) is supported")
    if "perception" not in spec["assets"] or {"segmentation", "stereo"} & spec["assets"].keys():
        raise ValueError("A single shared perception asset is required")
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-bundle-", dir=destination.parent) as temporary:
        root = Path(temporary) / "bundle"
        root.mkdir()
        manifest = {k: spec[k] for k in ("identity", "gpu_arch", "tensorrt_version",
                    "drop_robot_from_tool", "initial_joints", "regions", "controller_socket", "policy")}
        manifest.update(schema="robot_deploy.deployment/4", contract=CONTRACT, assets={}, cameras=[],
                        depth_source=depth_source)
        for role, source in spec["assets"].items():
            source = Path(source).resolve(strict=True)
            target = root / "assets" / role
            if role == "perception":
                from robot_pipeline.model_selection import (
                    copy_perception_bundle,
                    validate_perception_bundle,
                )
                validate_perception_bundle(source, batches=(1,))
                copy_perception_bundle(source, target, batches=(1,))
            elif source.is_dir():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.onnx", "*.pt", "*.pth", "*.log", "__pycache__", "checkpoints"))
            else:
                target = target / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if role == "visual_gripper" and source.suffix != ".bin":
                    target = target.with_suffix(".bin")
                    export_display_mesh(source, target)
                elif role == "embeddings" and source.suffix == ".npz":
                    target = target.with_suffix(".bin")
                    with np.load(source, allow_pickle=False) as values:
                        if "grasp_volume" not in spec["assets"]:
                            if "grasp_volume" not in values:
                                raise ValueError("Re-export gripper embeddings with grasp_volume or supply a grasp_volume asset")
                            volume = root / "assets/grasp_volume/grasp_volume.bin"
                            volume.parent.mkdir(parents=True)
                            export_grasp_volume(values["grasp_volume"], volume)
                            manifest["assets"]["grasp_volume"] = str(volume.relative_to(root))
                        data = np.concatenate([np.asarray(values["generator_embedding"]).reshape(512),
                            np.asarray(values["discriminator_embedding"]).reshape(512),
                            np.asarray(values["gripper_depth"]).reshape(1)]).astype("<f4")
                    if not np.isfinite(data).all() or data[-1] <= 0:
                        raise ValueError("Invalid YAM gripper embedding")
                    target.write_bytes(data.tobytes())
                elif role == "grasp_volume":
                    export_grasp_volume(np.fromfile(source, dtype="<f4"), target)
                else:
                    shutil.copy2(source, target)
            manifest["assets"][role] = str(target.relative_to(root))
            if role == "robot":
                data = source.read_bytes()
                if data[:8] != b"YAMSPH1\0":
                    raise ValueError("Not a native robot sphere model")
                length, = struct.unpack_from("<I", data, 24)
                sibling = data[28:28+length].decode()
                if Path(sibling).name != sibling or sibling in (".", ".."):
                    raise ValueError("Invalid kinematics sibling directory")
                shutil.copytree(source.parent / sibling, target.parent / sibling)
            if role == "visual_robot":
                data = source.read_bytes()
                if data[:8] == b"VIZROB2\0":
                    length, = struct.unpack_from("<I", data, 24)
                    sibling = data[28:28+length].decode()
                    if Path(sibling).name != sibling or sibling in (".", ".."):
                        raise ValueError("Invalid visual kinematics sibling directory")
                    shutil.copytree(source.parent / sibling, target.parent / sibling)
        if "grasp_volume" not in manifest["assets"]:
            raise ValueError("Bundle requires a grasp_volume asset or gripper NPZ containing grasp_volume")
        # Geometry indices are meaningful only against this exact link order.
        geometry = Path(spec["assets"]["held_geometry"]).resolve(strict=True)
        metadata = geometry.with_suffix(".json")
        target = root / "assets" / "held_metadata" / metadata.name
        target.parent.mkdir(parents=True)
        shutil.copy2(metadata, target)
        manifest["assets"]["held_metadata"] = str(target.relative_to(root))
        for index, camera in enumerate(map(resolve_camera_calibration, spec["cameras"])):
            source = Path(camera["rectification"]).resolve(strict=True)
            target = root / "cameras" / str(index) / source.name
            target.parent.mkdir(parents=True)
            shutil.copy2(source, target)
            manifest["cameras"].append(dict(identity=camera["identity"], device=camera["device"],
                rectification=str(target.relative_to(root)), robot_from_camera=camera["robot_from_camera"], usb_topology=camera.get("usb_topology", "")))
            if "camera_settings" in camera:
                manifest["cameras"][-1]["camera_settings"] = camera["camera_settings"]
        # NPZ capture export retains separate per-camera measured inference inputs
        # and original driver timestamps. These are not verified exposure times.
        if "replay" in spec:
            frames = spec["replay"]
            if not frames:
                raise ValueError("Replay requires at least one recorded frame")
            count = len(spec["cameras"])
            indices = spec.get("replay_camera_indices", list(range(count)))
            target = root / "replay.bin"
            with target.open("wb") as stream:
                stream.write(b"RDREP001" + struct.pack("<4I", count, CONTRACT["width"], CONTRACT["height"], len(frames)))
                for frame in frames:
                    with np.load(frame, allow_pickle=False) as arrays:
                        left = np.ascontiguousarray(arrays["left_rgb"][indices], dtype=np.uint8)
                        right = np.ascontiguousarray(arrays["right_rgb"][indices], dtype=np.uint8)
                        joints = np.asarray(arrays["robot_joint_positions"][indices], dtype="<f4")
                        stamps = np.asarray(arrays["capture_timestamp_ns"][indices], dtype="<u8")
                        if left.shape != (count, CONTRACT["height"], CONTRACT["width"], 3) or right.shape != left.shape or joints.shape != (count, 7) or not np.isfinite(joints).all():
                            raise ValueError("Invalid recorded stereo contract")
                        stream.write(stamps.tobytes()); stream.write(joints.tobytes())
                        stream.write(left.tobytes()); stream.write(right.tobytes())
            manifest["source"] = dict(kind="replay", path="replay.bin")
        else:
            fps = spec.get("fps", 60)
            if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 60:
                raise ValueError("Camera FPS must be an integer in [1, 60]")
            manifest["source"] = dict(kind="camera", fps=fps)
            for key in ("gpu_owner_cpu", "gpu_owner_rt_priority"):
                if key in spec:
                    manifest["source"][key] = spec[key]
        (root / "deployment.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(package(json.loads(args.spec.read_text()), args.output))


if __name__ == "__main__":
    main()
