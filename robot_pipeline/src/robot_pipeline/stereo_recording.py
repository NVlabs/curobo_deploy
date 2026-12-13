# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Event-triggered stereo training captures; no inference or robot commands."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np

from .gather_snapshot import _json
from .paths import STATE_ROOT
from .runtime import _download_cuda_buffers, _load_cudart


def rgb8(half):
    """Rectified normalized NCHW -> HWC RGB; exact inputs are also retained."""
    return np.rint(np.clip(np.asarray(half, np.float32).reshape(3, *half.shape[-2:]), 0, 1)
                   .transpose(1, 2, 0)*255).astype(np.uint8)


def write_capture(directory, arrays, metadata):
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory/'stereo.npz', **arrays)
    (directory/'COMPLETE.json').write_text(metadata+'\n')
    return directory


class StereoRecorder:
    def __init__(self):
        self.root = STATE_ROOT/'recordings'/'stereo'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stereo-save')
        self.pending = []
        self.index = 0

    def poll(self):
        for future in list(self.pending):
            if future.done():
                self.pending.remove(future)
                future.result()

    def capture(self, owner, event, packet):
        self.poll()
        if len(self.pending) >= 8:
            raise RuntimeError('Stereo writer queue full; event not recorded')
        p = owner.perception
        buffers = p.runner.cuda_buffers
        descriptors = [dict(buffers['inputs'], **buffers['outputs'])]
        stream = p.cuda_stream
        serials, calibrations, worlds = [p.camera_serial], [p.calibration], [p.world_from_camera_cv]
        timing = p.last_capture_result
        cuda = _load_cudart()
        keys = ('left_rgb_fp16_nchw', 'right_rgb_fp16_nchw', 'inference_robot_state')
        copied = [_download_cuda_buffers({key: view[key] for key in keys}, stream, cuda)
                  for view in descriptors]
        arrays = {key: np.stack([v[key] for v in copied]) for key in copied[0]}
        arrays.update(left_rgb=np.stack([rgb8(v['left_rgb_fp16_nchw']) for v in copied]),
            right_rgb=np.stack([rgb8(v['right_rgb_fp16_nchw']) for v in copied]),
            robot_joint_positions=arrays['inference_robot_state'][:, :7].copy(),
            camera_from_robot=arrays['inference_robot_state'][:, 7:23].reshape(-1,4,4).copy(),
            camera_serials=np.asarray(serials), world_from_camera=np.asarray(worlds).copy(),
            world_from_robot=np.asarray(owner.motion.world_from_robot).copy(),
            intrinsics=np.asarray([[[c.fx,0,c.cx],[0,c.fy,c.cy],[0,0,1]] for c in calibrations]),
            baseline_m=np.asarray([c.baseline_m for c in calibrations]),
            capture_timestamp_ns=np.atleast_1d(timing['capture_timestamp_ns']),
            capture_sequence=np.atleast_1d(timing['capture_sequence']))
        state = owner.controller.state() if owner.controller else None
        metadata = dict(schema_version=1, event=event, task_state=owner.task.state,
            object_id=owner.task.object_id, saved_monotonic_ns=time.monotonic_ns(),
            camera_serials=serials, calibrations=[asdict(c) for c in calibrations],
            robot_joint_names=list(owner.viewer.robot_joint_names()),
            timing=timing, controller_state=state,
            image_format='Rectified cropped RGB at inference resolution. uint8 derived from normalized FP16 inputs; exact FP16 inputs preserved.',
            transform_convention='p_world = world_from_camera @ p_camera_cv; p_world = world_from_robot @ p_robot',
            robot_state_layout='inference_robot_state: joints[7], camera_from_robot row-major[16], fx/fy/cx/cy[4], enabled[1]',
            robot_state_timing='Per-camera inference input joints; controller_state is later snapshot-time feedback, not exposure synchronized.',
            depth_label='None; generate FoundationStereo pseudo-ground-truth offline',
            capture_timestamp_note='Camera driver timestamps, not verified exposure times.')
        self.index += 1
        directory = self.root/f'{self.index:06d}_{event}'
        self.pending.append(self.executor.submit(write_capture, directory, arrays,
            json.dumps(metadata, default=_json, indent=2)))
        return directory

    def close(self):
        self.executor.shutdown(wait=True)
        self.poll()
