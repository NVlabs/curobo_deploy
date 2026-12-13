# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coherent post-grasp capture with background disk writes. No robot commands."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .paths import STATE_ROOT
from .runtime import _download_cuda_buffers, _load_cudart


def _json(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def capture_grasp(owner, packet, count: int, minimum: int):
    """Copy borrowed CUDA buffers while the producer packet is held."""
    pipeline = owner.perception
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = STATE_ROOT / "debug" / "grasps" / stamp
    # COMPLETE.json is written last; an interrupted/incomplete capture is obvious.
    cuda = _load_cudart()
    copied = {}
    for group, descriptors in pipeline.runner.cuda_buffers.items():
        if group not in ("inputs", "outputs"):
            continue
        for name, descriptor in descriptors.items():
            copied[f"{group}_{name}"] = descriptor
    held = getattr(owner, "held_object", None)
    for name, descriptor in (held.prediction.items() if held else ()):
        copied[f"held_{name}"] = descriptor
    arrays = _download_cuda_buffers(copied, pipeline.cuda_stream, cuda)
    mapped = dict(owner.mapping._runtime.download_gather_debug())
    map_arrays = {key: value for key, value in mapped.items() if isinstance(value, np.ndarray)}
    map_metadata = {key: value for key, value in mapped.items() if key not in map_arrays}
    state = owner.controller.state() if owner.controller else None
    arrays["world_from_camera"] = np.array(pipeline.world_from_camera_cv, copy=True)
    arrays["world_from_robot"] = np.array(owner.motion.world_from_robot, copy=True)
    arrays["world_from_tool"] = owner.mapping.tool_pose()
    if "held_tool_position" in arrays:
        # Use image-time measured FK for the sphere overlay, not later feedback.
        w, x, y, z = arrays["held_tool_quaternion"]
        tool = np.eye(4)
        tool[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        tool[:3, 3] = arrays["held_tool_position"]
        arrays["world_from_tool"] = arrays["world_from_robot"] @ tool
    if state is not None:
        arrays["joint_positions"] = np.asarray(state.position)
    metadata = dict(schema_version=4, gathered_points=count, minimum_points=minimum,
        training_label=None, label_source="unreviewed",
        gather_passed=count >= minimum,
        task_state=owner.task.state, object_id=owner.task.object_id,
        camera_serial=pipeline.camera_serial, calibration=asdict(pipeline.calibration),
        robot_state=state, arguments=vars(owner.args),
        perception=packet.perception, mapping_controls=packet.mapping_controls,
        mapper_config=owner.mapping.config, mapping=map_metadata,
        frame_index=packet.frame_index, capture_sequence=packet.cache.capture_sequence,
        usb_read_timestamp_ns=packet.cache.usb_read_timestamp_ns,
        note="Producer held across gather and capture; saved for every gather before release or transfer. "
             "Inference sphere masks precede this gather; attached_projection is reconstructed after gather. "
             "Map contains exported surface voxels and ESDF, not the internal sparse TSDF history. "
             "inference_robot_state contains exact GPU joint/transform inputs; robot_state is snapshot-time feedback.")
    files = {}
    for name in ("camera_from_base_file", "drop_pose_file"):
        path = getattr(owner.args, name, None)
        if path and Path(path).is_file():
            files[f"{name}.json"] = Path(path).read_bytes()
    # Freeze mutable UI/controller metadata before returning the packet.
    return directory, arrays, map_arrays, json.dumps(metadata, default=_json, indent=2), files


def attached_projection(spheres, camera_from_tool, calibration, height, width):
    """Ray/sphere silhouette of the newly attached geometry (not an NN input)."""
    y, x = np.mgrid[:height, :width].astype(np.float32)
    rays = np.stack(((x-calibration['cx'])/calibration['fx'],
                     (y-calibration['cy'])/calibration['fy'], np.ones_like(x)), axis=-1)
    a = np.sum(rays*rays, axis=-1)
    mask = np.zeros((height, width), dtype=bool)
    for sphere in spheres:
        if not np.isfinite(sphere).all() or sphere[3] <= 0:
            continue
        center = camera_from_tool[:3, :3] @ sphere[:3] + camera_from_tool[:3, 3]
        b = rays @ center
        c = center @ center - sphere[3]**2
        discriminant = b*b-a*c
        mask |= (discriminant >= 0) & ((b+np.sqrt(np.maximum(discriminant, 0))) > 0)
    return mask


def write_grasp(capture) -> Path:
    """Compress owned CPU data; never access live CUDA buffers or UI here."""
    from PIL import Image
    directory, arrays, map_arrays, metadata_json, files = capture
    metadata = json.loads(metadata_json)
    directory.mkdir(parents=True, exist_ok=False)
    rgb = arrays['outputs_left_rgb'].reshape(-1, 3)
    height, width = arrays['outputs_depth_m'].shape[-2:]
    rgb = rgb.reshape(height, width, 3)
    Image.fromarray(rgb).save(directory / 'rgb.png')
    masks = {}
    for name, key in (('robot_sphere_input', 'inputs_robot_sphere'),):
        mask = np.squeeze(arrays[key])
        image = Image.fromarray((np.clip(mask, 0, 1)*255).astype(np.uint8))
        image = image.resize((width, height), Image.NEAREST)
        image.save(directory / f'{name}.png')
        masks[name] = np.asarray(image) > 127
    camera_from_tool = np.linalg.inv(arrays['world_from_camera']) @ arrays['world_from_tool']
    mask = attached_projection(map_arrays['attachment_spheres_tool'], camera_from_tool,
                               metadata['calibration'], height, width)
    arrays['attached_projection_post_gather'] = mask
    Image.fromarray(mask.astype(np.uint8)*255).save(directory / 'attached_projection.png')
    for name, mask in {**masks, 'attached_projection': mask}.items():
        overlay = rgb.copy()
        overlay[mask] = (0.5*overlay[mask] + 0.5*np.array([255, 40, 40])).astype(np.uint8)
        Image.fromarray(overlay).save(directory / f'{name}_overlay.png')
    np.savez_compressed(directory / 'frame.npz', **arrays)
    np.savez_compressed(directory / 'map_and_gather.npz', **map_arrays)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    (directory / 'COMPLETE.json').write_text(metadata_json+'\n')
    print(f'Grasp snapshot: {directory}', flush=True)
    return directory


class GraspSnapshotWriter:
    """One outstanding disk write; backpressure only at the next grasp."""
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='grasp-snapshot')
        self.pending = None

    def _finish(self):
        if self.pending is not None:
            try:
                self.pending.result()
            except Exception as error:
                print(f'Grasp snapshot write failed: {error}', flush=True)
            self.pending = None

    def capture(self, owner, packet, count, minimum):
        self._finish()
        capture = capture_grasp(owner, packet, count, minimum)
        self.pending = self.executor.submit(write_grasp, capture)

    def close(self):
        self._finish()
        self.executor.shutdown(wait=True)
