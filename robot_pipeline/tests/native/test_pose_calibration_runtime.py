# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline native registration and optional PyTorch-reference qualification.

Set CUROBO_CALIBRATION_MODULE to the built _calibration extension and
CUROBO_CALIBRATION_KERNELS to target-exported kernels. No camera/controller is used.
"""
import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture(scope='module')
def native():
    path = os.environ.get('CUROBO_CALIBRATION_MODULE')
    kernels = os.environ.get('CUROBO_CALIBRATION_KERNELS')
    if not path or not kernels:
        pytest.skip('Native calibration extension and target kernels are required')
    spec = importlib.util.spec_from_file_location('_calibration', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, str(Path(kernels).resolve())


@pytest.fixture(scope='module')
def scene():
    vertices, triangles = [], []
    for box in range(3):
        offset = len(vertices)
        for i in range(8):
            vertices.append([.21*box + (.12 if i & 1 else 0),
                             .06*box + (.09 if i & 2 else 0),
                             .17*box + (.19+.03*box if i & 4 else 0)])
        faces = [(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),
                 (2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)]
        triangles.extend([[index+offset for index in face] for face in faces])
    vertices = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(triangles, dtype=np.int32)
    rng = np.random.default_rng(42)
    faces = vertices[triangles]
    areas = np.linalg.norm(np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0]), axis=1)
    selected = faces[rng.choice(len(faces), 3500, p=areas/areas.sum())]
    uv = rng.random((3500,2), dtype=np.float32)
    uv[uv.sum(axis=1)>1] = 1-uv[uv.sum(axis=1)>1]
    points = selected[:,0]+uv[:,:1]*(selected[:,1]-selected[:,0])+uv[:,1:]*(selected[:,2]-selected[:,0])
    angle = np.float32(.23)
    c,s = np.cos(angle),np.sin(angle)
    truth = np.array([[c,-s,0,.3],[s,c,0,-.2],[0,0,1,1.2],[0,0,0,1]], dtype=np.float32)
    observed = np.ascontiguousarray(points@truth[:3,:3].T+truth[:3,3])
    seed = truth.copy(); seed[:3,3] += np.array([.008,-.006,.009], dtype=np.float32)
    return vertices,triangles,observed,truth,seed


class BlockDevelopmentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch','warp','curobo','scenefields'):
            raise AssertionError('Native runtime imported a development dependency: '+fullname)


@pytest.mark.parametrize('seeded', [False,True])
def test_registration_without_development_imports(native, scene, seeded):
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    blocker = BlockDevelopmentImports();sys.meta_path.insert(0,blocker)
    try:
        detector = module.PoseCalibration(kernels)
        result = detector.detect(vertices,triangles,observed,seed if seeded else None)
    finally:
        sys.meta_path.remove(blocker)
    assert result.success, result.error
    np.testing.assert_allclose(result.camera_from_base,truth,atol=3e-4,rtol=0)
    assert result.surface_rms < 1e-4
    assert result.valid_ratio > .5
    assert result.surface_iterations == 10


def test_noisy_partial_observation(native, scene):
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    rng = np.random.default_rng(5)
    noisy = observed + rng.normal(0,.0005,observed.shape).astype(np.float32)
    # Missing samples and far-away depth contamination must not drag the fit.
    noisy = np.concatenate([noisy[::2],np.full((50,3),10,dtype=np.float32)])
    result = module.PoseCalibration(kernels).detect(vertices,triangles,noisy,seed)
    assert result.success, result.error
    np.testing.assert_allclose(result.camera_from_base,truth,atol=.003,rtol=0)
    assert result.surface_rms < .002


def test_invalid_inputs_and_no_overlap(native, scene):
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    detector = module.PoseCalibration(kernels)
    for invalid in (np.zeros((4,4),dtype=np.float32), np.full((4,4),np.nan,dtype=np.float32)):
        with pytest.raises(ValueError):detector.detect(vertices,triangles,observed,invalid)
    bad = triangles.copy();bad[0,0] = len(vertices)
    with pytest.raises(ValueError):detector.detect(vertices,bad,observed,seed)
    with pytest.raises(ValueError):detector.detect(vertices,triangles,observed[:9],seed)
    with pytest.raises(ValueError):detector.detect(np.zeros_like(vertices),triangles,observed,seed)
    far = seed.copy();far[0,3] = 10
    result = detector.detect(vertices,triangles,observed,far)
    assert not result.success and result.error
    augmented = np.concatenate([observed,np.full((1,3),np.nan,dtype=np.float32)])
    result = detector.detect(vertices,triangles,augmented,seed)
    assert result.success
    config = module.PoseCalibrationConfig();config.minimum_valid_ratio = 2
    with pytest.raises(ValueError):module.PoseCalibration(kernels,config)


def test_surface_refinement_can_recover_beyond_fine_icp_radius(native, scene):
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    seed = truth.copy();seed[2,3] += .04
    result = module.PoseCalibration(kernels).detect(vertices,triangles,observed,seed)
    assert result.success, result.error
    np.testing.assert_allclose(result.camera_from_base,truth,atol=.001,rtol=0)


def test_target_and_warp_version_validation(native, tmp_path):
    module,kernels = native
    original = (Path(kernels)/'pose_calibration.meta').read_text().splitlines()
    altered = original.copy();altered[2] = '10'
    (tmp_path/'pose_calibration.meta').write_text('\n'.join(altered)+'\n')
    with pytest.raises(ValueError,match='target GPU'):
        module.PoseCalibration(str(tmp_path))
    altered = original.copy();altered[1] = '0.0.0'
    (tmp_path/'pose_calibration.meta').write_text('\n'.join(altered)+'\n')
    with pytest.raises(ValueError,match='Warp versions'):
        module.PoseCalibration(str(tmp_path))


def test_original_pytorch_surface_refiner_parity(native, scene):
    if os.environ.get('CUROBO_CALIBRATION_REFERENCE') != '1':
        pytest.skip('Set CUROBO_CALIBRATION_REFERENCE=1 in the development environment')
    import torch
    import trimesh
    import warp as wp
    from curobo.perception import RobotMesh,SDFPoseDetector,SDFDetectorCfg
    from curobo.types import Pose,DeviceCfg
    wp.init()
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    rng = np.random.default_rng(9)
    observed = observed + rng.normal(0,.0005,observed.shape).astype(np.float32)
    config = module.PoseCalibrationConfig();config.refine_surface = False
    icp = module.PoseCalibration(kernels,config).detect(vertices,triangles,observed,seed)
    assert icp.success
    result = module.PoseCalibration(kernels).detect(vertices,triangles,observed,seed)
    mesh = RobotMesh.from_trimesh(trimesh.Trimesh(vertices,triangles,process=False))
    reference = SDFPoseDetector(mesh,SDFDetectorCfg(max_iterations=10,inner_iterations=2,
        n_points=len(observed),convergence_threshold=0,rotation_convergence_threshold=0,
        device_cfg=DeviceCfg(device=torch.device('cuda:0'))))
    # Graph warmup/candidate evaluation must not mutate the initial statistics.
    points_gpu = torch.as_tensor(observed,device='cuda')
    initial_pose = Pose.from_matrix(torch.as_tensor(icp.camera_from_base,device='cuda')[None])
    initial = reference._setup_refinement(points_gpu,initial_pose)
    snapshots = [value.clone() for value in (initial.best_JtJ,initial.best_Jtr,
                                            initial.best_sum_sq,initial.best_n_valid)]
    reference._evaluate_at_pose(points_gpu,len(observed),initial.best_position+.01,
                                initial.best_quaternion)
    for snapshot,value in zip(snapshots,(initial.best_JtJ,initial.best_Jtr,
                                        initial.best_sum_sq,initial.best_n_valid)):
        assert torch.equal(snapshot,value)
    original = reference.detect_from_points(torch.as_tensor(observed,device='cuda'),
        initial_pose=Pose.from_matrix(torch.as_tensor(icp.camera_from_base,device='cuda')[None]))
    expected = original.pose.get_matrix().squeeze(0).cpu().numpy()
    np.testing.assert_allclose(result.camera_from_base,expected,atol=2e-4,rtol=0)
    assert abs(result.surface_rms-original.alignment_error) < 1e-5


def test_original_pytorch_icp_parity(native, scene):
    if os.environ.get('CUROBO_CALIBRATION_REFERENCE') != '1':
        pytest.skip('Set CUROBO_CALIBRATION_REFERENCE=1 in the development environment')
    import torch
    import trimesh
    import warp as wp
    from curobo.perception import RobotMesh,PoseDetector,DetectorCfg
    from curobo.types import Pose
    wp.init()
    module,kernels = native
    vertices,triangles,observed,truth,seed = scene
    config = module.PoseCalibrationConfig();config.refine_surface = False
    actual = module.PoseCalibration(kernels,config).detect(vertices,triangles,observed,seed)
    torch.manual_seed(7)
    mesh = RobotMesh.from_trimesh(trimesh.Trimesh(vertices,triangles,process=False))
    original = PoseDetector(mesh,DetectorCfg()).detect_from_points(
        torch.as_tensor(observed,device='cuda'),torch.empty(0,device='cuda'),
        initial_pose=Pose.from_matrix(torch.as_tensor(seed,device='cuda')[None]))
    expected = original.pose.get_matrix().squeeze(0).cpu().numpy()
    # Independent area-weighted mesh samples and resampling generators differ.
    # Compare the recovered pose, rather than requiring identical random draws.
    assert actual.success
    np.testing.assert_allclose(actual.camera_from_base,truth,atol=.003,rtol=0)
    np.testing.assert_allclose(actual.camera_from_base,expected,atol=.003,rtol=0)
