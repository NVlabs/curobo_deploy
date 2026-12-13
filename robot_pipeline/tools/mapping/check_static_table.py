# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU validation of static seed persistence and semantic ESDF; no cameras/robot."""
import argparse
import ctypes as c
import json
from pathlib import Path

import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('artifacts',type=Path)
parser.add_argument('library',type=Path)
parser.add_argument('--seed',type=Path)
parser.add_argument('--obstacles',type=Path,default=Path(__file__).with_name('static_obstacles.json'))
args=parser.parse_args()
root=args.artifacts; lib=c.CDLL(str(args.library))
cfg=json.loads((root/'mapper_aot_manifest.json').read_text())['config']
obstacles=json.loads(args.obstacles.read_text())
table=next(c for c in obstacles['cuboids'] if c['name']=='calibrated_table')
table_top=table['center'][2]+table['dimensions'][2]/2
class Frame(c.Structure):
    _fields_=[(k,c.c_uint64) for k in ('depth','rgb','intrinsics','positions','quaternions','instance','stream')]
class Filter(c.Structure):
    _fields_=[('target',c.c_uint64),('target_class',c.c_int),('similarity',c.c_float),
              ('use_similarity',c.c_int),('argmax',c.c_int),('exclude',c.c_int),('instance',c.c_int)]
lib.scenefields_mapper_last_error.restype=c.c_char_p
def bind(name, args):
    fn=getattr(lib,name); fn.argtypes=args; fn.restype=c.c_int
    def call(*values):
        if fn(*values): raise RuntimeError(lib.scenefields_mapper_last_error().decode())
    return call
ptr,u64,i=c.c_void_p,c.c_uint64,c.c_int
create=bind('scenefields_mapper_create',[c.c_char_p,i,c.POINTER(ptr)])
load=bind('scenefields_mapper_load_static_seed',[ptr,c.c_char_p,u64])
reset=bind('scenefields_mapper_reset',[ptr,u64])
integrate=bind('scenefields_mapper_integrate',[ptr,c.POINTER(Frame)])
compute=bind('scenefields_mapper_compute_esdf_semantic',[ptr,u64,c.POINTER(Filter),u64])
extract=bind('scenefields_mapper_extract_occupied',[ptr,u64,u64,u64,i,i,c.c_float,u64,c.POINTER(i),c.POINTER(i)])
handle=ptr(); create(str(root).encode(),0,c.byref(handle))
stream=torch.cuda.current_stream().cuda_stream
load(handle,str(args.seed or root/'static_table.tsdf').encode(),stream)
shape=cfg['esdf_grid_shape']; output=torch.empty(tuple(shape),device='cuda',dtype=torch.float16)
positions=torch.empty((2000000,3),device='cuda'); pools=torch.empty((2000000,2),device='cuda',dtype=torch.int32)
count=torch.zeros(1,device='cuda',dtype=torch.int32)
sem=Filter(0,1,0,0,1,1,0)
def check(label):
    required,written=i(),i()
    extract(handle,positions.data_ptr(),pools.data_ptr(),count.data_ptr(),2000000,1,cfg['voxel_size']*.75,stream,c.byref(required),c.byref(written))
    compute(handle,output.data_ptr(),c.byref(sem),stream)
    torch.cuda.synchronize()
    assert written.value>1000,(label,written.value)
    xyz=positions[:written.value].cpu().numpy()
    tabletop=(np.abs(xyz[:,0]-table['center'][0])<.1)&(np.abs(xyz[:,1]-table['center'][1])<.1)
    assert tabletop.any() and np.min(np.abs(xyz[tabletop,2]-table_top))<.005
    def sample(p):
        index=np.floor((np.asarray(p)-cfg['origin'])/cfg['esdf_voxel_size']+np.asarray(shape)/2).astype(int)
        return float(output[index[0],index[1],index[2]])
    table_distance,above=sample([.34,-.24,table_top+.01]),sample([.34,-.24,table_top+.20])
    assert abs(table_distance)<.05 and above>.1,(table_distance,above)
    # The relocated post must be present in the robot-excluded planning ESDF.
    for post in (box for box in obstacles['cuboids'] if box['name'] != 'calibrated_table'):
        x,y,_=post['center']
        bottom=post['center'][2]-post['dimensions'][2]/2
        top=post['center'][2]+post['dimensions'][2]/2
        for z in (bottom+.25*(top-bottom),bottom+.75*(top-bottom)):
            assert sample([x,y,z])<.035,(label,x,y,z)
        assert sample([x+.20,y,(bottom+top)/2])>.08,(label,x,y)
        assert sample([x,y,top+.10])>.06,(label,x,y,'post extends above camera')
    # Check the old position only when the moved post is well separated from it.
    if all(np.linalg.norm(np.asarray(box['center'][:2])-[.005,-.70])>.20
           for box in obstacles['cuboids'] if box['name']!='calibrated_table'):
        assert sample([.005,-.70,.60])>.10,(label,'old post remains')
    print(label,written.value,'surface voxels',table_distance,above,flush=True)
check('initial')
n=cfg['num_cameras']; h,w=cfg['image_height'],cfg['image_width']
depth=torch.zeros((n,h,w),device='cuda'); rgb=torch.zeros((n,h,w,3),device='cuda',dtype=torch.uint8)
k=torch.tensor([[[300,0,w/2],[0,300,h/2],[0,0,1]]]*n,device='cuda',dtype=torch.float32)
p=torch.zeros((n,3),device='cuda'); q=torch.tensor([[1.,0,0,0]]*n,device='cuda')
frame=Frame(depth.data_ptr(),rgb.data_ptr(),k.data_ptr(),p.data_ptr(),q.data_ptr(),0,stream)
for _ in range(10): integrate(handle,c.byref(frame))
check('after ten empty integrations/decay')
reset(handle,stream); check('after reset')
lib.scenefields_mapper_destroy.argtypes=[ptr]; lib.scenefields_mapper_destroy(handle)
