# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Ada native artifact smoke; no camera or controller connection."""
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS") != "1", reason="requires target GPU artifacts")
def test_native_goalset_accepts_100_grasps():
    import torch
    from robot_pipeline._native_runtime import NativeMapperRuntime
    from robot_pipeline.runtime import CudaBufferView

    root = Path(os.environ["ROBOT_PIPELINE_ARTIFACT_DIR"])
    mapper = NativeMapperRuntime(str(root / 'mapper/single'), 1000)
    world = np.eye(4, dtype=np.float32)
    planning = Path(os.environ.get('ROBOT_PIPELINE_TEST_PLANNING_ARTIFACT',
                                   str(root / 'robot/yam_curobo_runtime')))
    assert mapper.configure_motion(str(planning), tuple(world.flat), 100)['maximum_grasps'] == 100
    h, w = 720, 1280
    tensors = {}
    def zeros(name, shape, dtype=torch.float32):
        tensors[name] = torch.zeros(shape, dtype=dtype, device='cuda')
    zeros('left_rgb', (h, w, 3), torch.uint8)
    zeros('depth_m', (1, 1, h, w))
    zeros('object_mask_boxes_xyxy', (1, 24, 4))
    zeros('object_scores', (1, 24))
    for name in ('object_valid_int32', 'object_class_ids', 'object_track_ids'):
        zeros(name, (1, 24), torch.int32)
    zeros('object_mask_roi_probabilities', (1, 24, 112, 112))
    for name in ('robot_scores',):
        zeros(name, (1,))
    for name in ('robot_mask_fullres_probabilities',):
        zeros(name, (1, 1, h, w))
    # Register a selected object even in this intentionally empty depth scene.
    # The other-objects ESDF must handle zero sites, without disabling fingers.
    tensors['object_valid_int32'][0, 0] = 1
    tensors['object_class_ids'][0, 0] = 2
    tensors['object_scores'][0, 0] = 1
    tensors['object_track_ids'][0, 0] = 12
    torch.cuda.synchronize()
    outputs = {name: dict(ptr=t.data_ptr(), shape=tuple(t.shape),
                          dtype=str(t.dtype).removeprefix('torch.'), nbytes=t.numel()*t.element_size())
               for name, t in tensors.items()}
    mapper.integrate(outputs, np.array([[[400, 0, w/2], [0, 400, h/2], [0, 0, 1]]], np.float32),
                     world[None])
    for count in (100, 1, 17, 99, 100):
        # Alternate unloaded home and loaded grasp on the same captured planner.
        # Home at the default state must remain feasible after inertial updates.
        home = mapper.plan_home()
        assert home["success"]
        # Preview owns a separate buffer and never changes the planner output.
        from robot_pipeline.runtime import _load_cudart
        def download(view):
            interface = view.__cuda_array_interface__
            array = np.empty(interface['shape'], np.float32)
            cuda = _load_cudart()
            assert cuda.cudaMemcpyAsync(array.ctypes.data, interface['data'][0], array.nbytes,
                                         2, mapper.cuda_stream) == 0
            assert cuda.cudaStreamSynchronize(mapper.cuda_stream) == 0
            return array
        home_view = CudaBufferView(home["buffers"]["trajectory_positions"], mapper.cuda_stream, mapper)
        original = download(home_view)
        preview_view = CudaBufferView(mapper.task_preview(), mapper.cuda_stream, mapper)
        assert preview_view.__cuda_array_interface__['data'][0] != home_view.__cuda_array_interface__['data'][0]
        np.testing.assert_allclose(download(preview_view)[:, :6], original[:, :6])
        np.testing.assert_array_equal(download(home_view), original)
        goals = torch.eye(4, device='cuda').repeat(count, 1, 1)
        goals[:, 0, 3] = 100.  # Unreachable: exercise padding, not hardware motion.
        torch.cuda.synchronize()
        plan = mapper.plan_grasp(goals.data_ptr(), count, tuple(world.flat),
                                 selected_instance_slot=1, selected_track_id=12)
        assert plan["status"] == 1
        for metric in ('esdf_build_wall_ms', 'other_objects_esdf_stream_ms', 'full_esdf_stream_ms'):
            assert np.isfinite(plan[metric])
            assert plan[metric] >= 0


@pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS") != "1", reason="requires target GPU artifacts")
def test_native_payload_lifecycle_with_robot_artifacts():
    import torch
    from robot_pipeline._native_runtime import NativeMapperRuntime

    root = Path(os.environ["ROBOT_PIPELINE_ARTIFACT_DIR"])
    mapper = NativeMapperRuntime(str(root / "mapper/single"), 1000)
    world = np.eye(4, dtype=np.float32)
    planning = os.environ.get("ROBOT_PIPELINE_TEST_PLANNING_ARTIFACT", str(root / "robot/yam_curobo_runtime"))
    config = mapper.configure_motion(planning, tuple(world.flat), 100)
    assert config["maximum_grasps"] == 100
    assert config["attachment_sphere_capacity"] == 32
    mapper.enable_task_observations(True)
    assert not mapper.task_observations()["instances"]
    # This smoke does not integrate a real object; do not claim registry ownership.
    mapper.enable_task_observations(False)
    tool = np.asarray(mapper.tool_pose()).reshape(4,4)
    np.testing.assert_allclose(tool[3], [0,0,0,1])
    assert np.isfinite(tool).all()
    points = torch.tensor([[x,y,z] for x in (-.025,.025) for y in (-.025,.025) for z in (-.025,.025)],
                          dtype=torch.float32,device="cuda")
    grasp = torch.eye(4,dtype=torch.float32,device="cuda")
    torch.cuda.synchronize()
    # Repeat preparation/release to exercise storage lifetime after reset.
    for _ in range(2):
        mapper.enable_task_observations(False)
        status = mapper.prepare_attachment(points.data_ptr(),8,1,7,grasp.data_ptr(),tuple(world.flat))
        assert status["state"] == "prepared" and status["sphere_count"] == 32
        tensors = dict(tool_position=torch.tensor([0.,0.,.5], device='cuda'),
                       tool_quaternion=torch.tensor([1.,0.,0.,0.], device='cuda'),
                       fingertip_points=torch.zeros((2, 3), device='cuda'),
                       fingertip_links=torch.tensor([0, 1], dtype=torch.int32, device='cuda'),
                       link_positions=torch.tensor([[0., 0., .5]] * 2, device='cuda'),
                       link_quaternions=torch.tensor([[1., 0., 0., 0.]] * 2, device='cuda'))
        descriptors = {name: dict(ptr=t.data_ptr(), dtype=str(t.dtype).removeprefix('torch.'), nbytes=t.numel()*4)
                       for name, t in tensors.items()}
        torch.cuda.synchronize()
        mapper.attach_geometry([descriptors], 5)
        # Cached seeds alone cannot declare a successful physical grasp.
        assert mapper.attachment_status()["state"] == "prepared"
        assert mapper.attachment_status()["gathered_point_count"] == 0
        assert mapper.attachment_status()["point_count"] == 0
        assert mapper.attachment_status()["sphere_count"] == 32
        mapper.set_attachment_spheres([[x, y, z, .02]
            for x in (-.03, -.01, .01, .03)
            for y in (-.03, -.01, .01, .03) for z in (.10, .12)])
        assert mapper.attachment_status()["state"] == "attached"
        assert mapper.attachment_status()["sphere_count"] == 32
        mapper.release_attachment()
        assert mapper.attachment_status()["state"] == "none"
