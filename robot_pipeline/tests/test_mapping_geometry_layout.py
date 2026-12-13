# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Asymmetric pixel masks catch RGB/depth/geometry indexing regressions."""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from robot_pipeline.paths import SCENEFIELDS_ROOT

pytestmark=pytest.mark.skipif(os.environ.get("ROBOT_PIPELINE_TEST_ARTIFACTS")!="1",reason="requires target CUDA GPU")

def test_geometric_robot_mask_stays_in_its_camera_and_pixel(tmp_path):
    import torch
    root=Path(__file__).resolve().parents[1]
    wrapper=tmp_path/"probe.cu"
    wrapper.write_text(r"""
#include "mapping_kernels.h"
extern "C" void probe(const unsigned char* rgb, const float* depth,
 const float* score, const float* probability, const unsigned char* geometry,
 unsigned char* rgb_out, float* depth_out, void* semantics, unsigned char* slots,
 int cameras, int height, int width) {
 robot_deploy::MappingSegmentationInput s{};
 s.robot_score=score;s.robot_probability=probability;s.robot_geometry_mask=geometry;
 s.robot_score_threshold=.5f;
 robot_deploy::launch_pack_mapping_frame(rgb,depth,s,cameras,height,width,
 rgb_out,depth_out,semantics,slots,nullptr,nullptr);
}
""")
    so=tmp_path/"probe.so"
    subprocess.run(["/usr/local/cuda/bin/nvcc","-ccbin","/usr/bin/g++","-shared","-Xcompiler","-fPIC","-O2","-arch=sm_89",
        "-I"+str(root/"cpp"),"-I"+str(SCENEFIELDS_ROOT/"cpp_runtime/mapper/include"),
        str(wrapper),str(root/"cpp/mapping_kernels.cu"),"-o",str(so)],check=True)
    lib=ctypes.CDLL(str(so));fn=lib.probe;fn.argtypes=[ctypes.c_void_p]*9+[ctypes.c_int]*3;fn.restype=None
    for cameras in (1,):
        height,width=3,5
        geometry=torch.zeros((height,cameras*width),dtype=torch.uint8,device="cuda")
        geometry[0,1]=1;geometry[2,width-1]=1
        if cameras==2:geometry[1,width+2]=1
        rgb=torch.zeros((height,cameras*width,3),dtype=torch.uint8,device="cuda")
        depth=torch.arange(height*cameras*width,device="cuda",dtype=torch.float32).reshape(height,cameras*width)+1
        score=torch.zeros(1,device="cuda");prob=torch.zeros_like(depth)
        rgb_out=torch.empty((cameras,height,width,3),dtype=torch.uint8,device="cuda")
        depth_out=torch.empty((cameras,height,width),device="cuda")
        semantic=torch.empty((cameras,height,width,4),device="cuda",dtype=torch.float16)
        slots=torch.empty((cameras,height,width),device="cuda",dtype=torch.uint8)
        torch.cuda.synchronize()
        fn(*[t.data_ptr() for t in (rgb,depth,score,prob,geometry,rgb_out,depth_out,semantic,slots)],cameras,height,width)
        torch.cuda.synchronize()
        expected=np.stack(np.split(geometry.cpu().numpy(),cameras,axis=1))
        np.testing.assert_array_equal(semantic[...,1].cpu().numpy(),expected)
        np.testing.assert_array_equal(depth_out.cpu().numpy(),np.stack(np.split(depth.cpu().numpy(),cameras,axis=1)))
