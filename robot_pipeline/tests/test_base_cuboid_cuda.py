# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in GPU geometry test: VIZ_TEST_NATIVE_LIBRARY=/path/to/_native_runtime.so."""
import ctypes
import os
import subprocess

import numpy as np
import pytest


@pytest.mark.parametrize('pose,enabled', [('front',1.),('rotated',1.),('behind',1.),('front',0.)])
def test_base_cuboid_projection(pose, enabled):
    path = os.environ.get('VIZ_TEST_NATIVE_LIBRARY')
    if not path:
        pytest.skip('Set VIZ_TEST_NATIVE_LIBRARY to run the native CUDA projection test')
    import torch
    from scipy.spatial.transform import Rotation
    library = ctypes.CDLL(path)
    symbols = subprocess.check_output(['nm','-D',path],text=True)
    name = next(line.split()[-1] for line in symbols.splitlines()
                if ' T ' in line and 'launch_robot_base_cuboid_mask' in line)
    launch = getattr(library,name)
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr,ptr]
    launch.restype = None
    h,w = 100,120
    t = np.eye(4,dtype=np.float32); t[2,3] = -1 if pose == 'behind' else 1
    if pose == 'rotated':
        t[:3,:3] = Rotation.from_euler('xyz',[20,30,40],degrees=True).as_matrix()
    k = np.array([450,450,60,50],np.float32)
    transform = torch.tensor(t,device='cuda'); intrinsics = torch.tensor(k,device='cuda')
    active = torch.tensor([enabled],device='cuda')
    probability = torch.full((h,w),.25,device='cuda')
    logits = torch.full((h,w),-1.,device='cuda')
    mask = torch.zeros((h,w),device='cuda',dtype=torch.uint8)
    # Exercise the same captured-graph execution used in production.
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        launch(transform.data_ptr(),intrinsics.data_ptr(),active.data_ptr(),h,w,
               probability.data_ptr(),logits.data_ptr(),mask.data_ptr(),torch.cuda.current_stream().cuda_stream)
    graph.replay(); torch.cuda.synchronize()
    y,x = np.mgrid[:h,:w]
    rays = np.stack(((x-k[2])/k[0],(y-k[3])/k[1],np.ones((h,w))),-1)
    origin = -t[:3,:3].T@t[:3,3]
    rays = rays@t[:3,:3]
    near = np.zeros((h,w)); far = np.full((h,w),np.inf); valid = np.ones((h,w),bool)
    for axis,(lo,hi) in enumerate(zip([-.10,-.15,0],[.10,.15,.18])):
        direction = rays[:,:,axis]; parallel = np.abs(direction)<1e-8
        valid &= ~parallel | ((origin[axis]>=lo)&(origin[axis]<=hi))
        safe = np.where(parallel,1,direction)
        a,b = (lo-origin[axis])/safe,(hi-origin[axis])/safe
        near=np.maximum(near,np.where(parallel,-np.inf,np.minimum(a,b)))
        far=np.minimum(far,np.where(parallel,np.inf,np.maximum(a,b)))
    expected=valid&(far>=near)&(far>0)&bool(enabled)
    np.testing.assert_array_equal(mask.cpu().numpy().astype(bool),expected)
    np.testing.assert_array_equal(probability.cpu().numpy(),np.where(expected,1.,.25))
    np.testing.assert_array_equal(logits.cpu().numpy(),np.where(expected,20.,-1.))
