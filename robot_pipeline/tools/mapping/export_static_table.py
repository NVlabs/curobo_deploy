# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stamp robot-base static obstacles with SceneFields and export a native static seed."""
import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--artifacts', type=Path, required=True)
parser.add_argument('--deployment-json', type=Path, required=True,
                    help='Deployment manifest providing the applied camera pose for the tripod')
parser.add_argument('--output', type=Path, help='Static seed destination (default: artifacts/static_table.tsdf)')
parser.add_argument('--obstacles-output', type=Path, help='Save resolved robot-base cuboids')
from robot_pipeline.paths import CUROBO_ROOT, SCENEFIELDS_ROOT

parser.add_argument('--scenefields-root', type=Path, default=SCENEFIELDS_ROOT)
parser.add_argument('--curobo-root', type=Path, default=CUROBO_ROOT)
args = parser.parse_args()
root = args.scenefields_root.resolve()
sys.path.insert(0, str(args.curobo_root.resolve()))
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location('mapper_export', root/'cpp_runtime/mapper/tools/export_mapper_aot.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
config = json.loads((args.artifacts/'mapper_aot_manifest.json').read_text())['config']
config['feature_integration_kernel'] = 'grouped'
cfg, temporary = module.make_integrator(config)
del temporary
cfg.enable_static = True
from curobo._src.geom.data.data_scene import SceneData
from curobo._src.geom.types import Cuboid
from curobo._src.types.device_cfg import DeviceCfg
from scenefields.mapper._src.mapper.integrator_esdf import BlockSparseESDFIntegrator

integrator = BlockSparseESDFIntegrator(cfg)
obstacles = json.loads(Path(__file__).with_name('static_obstacles.json').read_text())
from robot_pipeline.transforms import camera_static_obstacles

deployment = json.loads(args.deployment_json.read_text())
obstacles = camera_static_obstacles(obstacles, deployment['cameras'])
assert obstacles['frame'] == 'robot_base'
scene = SceneData.create_cache(num_envs=1, device_cfg=DeviceCfg(device=torch.device('cuda:0')), cuboid_cache=len(obstacles['cuboids']))
for obstacle in obstacles['cuboids']:
    scene.add_obstacle(Cuboid(name=obstacle['name'], pose=[*obstacle['center'],1,0,0,0], dims=obstacle['dimensions']), env_idx=0)
integrator.update_static_obstacles(scene)
data = integrator._tsdf.data
n = int(data.num_allocated.item())
assert n > 0 and int(data.allocation_failures.item()) == 0
arrays = [data.hash_table, data.block_coords[:n*3], data.block_to_hash_slot[:n],
          data.static_block_sums[:n], data.static_block_data[:n], data.block_grid_rgb[:n]]
arrays = [v.cpu().contiguous().numpy() for v in arrays]
header = [config['hash_capacity'],config['max_blocks'],config['block_size'],n,
          *config['grid_shape'],config['color_grid_voxels']]
destination = args.output or args.artifacts/'static_table.tsdf'
temporary_seed = destination.with_suffix(destination.suffix + '.tmp')
with temporary_seed.open('wb') as f:
    f.write(b'STTSDF01')
    f.write(struct.pack('<8i',*header))
    f.write(struct.pack('<5f',config['voxel_size'],config['truncation_distance'],*config['origin']))
    for array in arrays:
        f.write(array.tobytes())
temporary_seed.replace(destination)
if args.obstacles_output:
    args.obstacles_output.write_text(json.dumps(obstacles, indent=2) + '\n')
print(f'Static scene: {len(obstacles["cuboids"])} cuboids, {n} blocks, {destination}', flush=True)
