# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project static cuboids over recorded RGB; no camera or robot commands."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from robot_pipeline.stereo_geometry import rectification

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--rig',type=Path,required=True)
parser.add_argument('--captures',type=Path,required=True)
parser.add_argument('--factory-directory',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
rig=json.loads(args.rig.read_text())
scene=json.loads(Path(__file__).with_name('static_obstacles.json').read_text())
corners=np.array(list(itertools.product([-.5,.5],repeat=3)))
edges=[(a,b) for a in range(8) for b in range(a+1,8) if np.count_nonzero(corners[a]!=corners[b])==1]
faces=[[i for i in range(8) if corners[i,axis]==side] for axis in range(3) for side in (-.5,.5)]
colors=[(255,195,40),(255,110,30),(40,200,255)]
fig,axes=plt.subplots(1,2,figsize=(18,7))
for view,(serial,world) in enumerate(zip(rig['camera_serials'],rig['world_from_camera_cv'])):
    file=sorted((args.captures/f'cam{view}').glob('*.npz'))[0]
    with np.load(file) as data:
        assert str(data['camera_serial'].item())==serial
        rgb=data['left_rgb'].copy(); k=data['intrinsics']
    high,low=rectification(args.factory_directory/f'SN{serial}.conf','HD'),rectification(args.factory_directory/f'SN{serial}.conf','VGA')
    correction=np.eye(4); correction[:3,:3]=high[3]@low[3].T
    transform=correction@np.linalg.inv(np.asarray(world))
    def project(p):
        uv=p@k.T
        return np.clip(np.rint(uv[:2]/uv[2]),-100000,100000).astype(int)
    def clip_near(poly):
        result=[]
        for a,b in zip(poly,poly[1:]+poly[:1]):
            if a[2]>=.03: result.append(a)
            if (a[2]>=.03)!=(b[2]>=.03):
                result.append(a+(.03-a[2])/(b[2]-a[2])*(b-a))
        return result
    for index,obstacle in enumerate(scene['cuboids']):
        xyz=corners*np.array(obstacle['dimensions'])+obstacle['center']
        camera=xyz@transform[:3,:3].T+transform[:3,3]
        color=colors[index]
        if index: # Solid translucent posts; table outline only.
            mask=np.zeros(rgb.shape[:2],np.uint8)
            for face in faces:
                poly=clip_near([camera[j] for j in [face[0],face[1],face[3],face[2]]])
                if len(poly)>=3:
                    cv2.fillConvexPoly(mask,np.array([project(p) for p in poly]),255)
            rgb[mask>0]=(rgb[mask>0]*.7+np.array(color)*.3).astype(np.uint8)
        for a,b in edges:
            p,q=camera[a].copy(),camera[b].copy()
            if max(p[2],q[2])<.03: continue
            if p[2]<.03: p=p+(.03-p[2])/(q[2]-p[2])*(q-p)
            if q[2]<.03: q=q+(.03-q[2])/(p[2]-q[2])*(p-q)
            cv2.line(rgb,tuple(project(p)),tuple(project(q)),color,3,cv2.LINE_AA)
    axes[view].imshow(rgb); axes[view].axis('off'); axes[view].set_title(f'Camera {view+1} • {serial}')
fig.suptitle('Static obstacle preview • orange: tripod at Y = −70 cm\nPost: X = −2–3 cm, Z = 0–120 cm • yellow: existing table\nX-ray overlay; not depth-occluded. The tall post may extend outside the image.',fontsize=13)
fig.tight_layout(); args.output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(args.output,dpi=150)
