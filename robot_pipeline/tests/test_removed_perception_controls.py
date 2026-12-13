# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The supported deployment surface contains only object/robot perception."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_native_controls_and_runtime_do_not_expose_removed_tasks():
    from robot_pipeline._deployment import PerceptionSettings, ViewSettings
    from robot_pipeline._native_runtime import NativeRuntime

    from robot_pipeline import _native_runtime
    assert not hasattr(_native_runtime, 'NativeBatchedPerceptionRuntime')
    assert not hasattr(_native_runtime, 'NativeMultiviewRuntime')
    for key in ('bin_score', 'bin_mask', 'held_score', 'held_mask'):
        assert not hasattr(PerceptionSettings(), key)
    for key in ('show_bins', 'show_held'):
        assert not hasattr(ViewSettings(), key)
    assert not hasattr(NativeRuntime, 'set_held_prior')
    assert not hasattr(NativeRuntime, 'set_object_bin_duplicate_filter')


def test_default_native_configuration_uses_supported_thresholds_only():
    from robot_pipeline._deployment import PerceptionSettings

    settings = PerceptionSettings()
    assert 0 <= settings.object_score <= 1
    assert 0 <= settings.robot_score <= 1
    assert not any(key.startswith(('bin_', 'held_')) for key in dir(settings))


@pytest.mark.parametrize('spec', [
    {'assets': {'held_engine': 'unused'}, 'cameras': [{}]},
    {'assets': {}, 'policy': {'bin_score': .5}, 'cameras': [{}]},
    {'assets': {}, 'cameras': [{}], 'regions': [[], []]},
])
def test_packager_rejects_removed_models_and_region_layout_before_copying(tmp_path, spec):
    path = Path(__file__).parents[1] / 'tools/robot/package_native_bundle.py'
    module_spec = importlib.util.spec_from_file_location('bundle_packager', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    destination = tmp_path / 'bundle'
    with pytest.raises(ValueError):
        module.package(spec, destination)
    assert not destination.exists()


@pytest.mark.parametrize('depth_source', ['foundation_stereo', 'fast_foundation_stereo'])
def test_packager_rejects_depth_backends_not_supported_by_native_loader(tmp_path, depth_source):
    path = Path(__file__).parents[1] / 'tools/robot/package_native_bundle.py'
    spec = importlib.util.spec_from_file_location('depth_packager', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / 'bundle'
    with pytest.raises(ValueError, match='neural stereo depth'):
        module.package(dict(assets={}, regions=[[]], cameras=[{}], depth_source=depth_source), destination)
    assert not destination.exists()


def test_packager_defaults_to_native_scene_fields_depth_contract(tmp_path):
    import numpy as np

    path = Path(__file__).parents[1] / 'tools/robot/package_native_bundle.py'
    module_spec = importlib.util.spec_from_file_location('default_depth_packager', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    # This checks packaging and metadata only; the native loader qualifies geometry.
    geometry = tmp_path / 'geometry.bin'
    geometry.write_bytes(b'geometry fixture')
    geometry.with_suffix('.json').write_text('{}')
    volume = tmp_path / 'volume.bin'
    np.array([[-.1, -.1, -.1], [.1, .1, .1]], dtype='<f4').tofile(volume)
    source = dict(identity='default-depth', gpu_arch=120, tensorrt_version='test',
                  drop_robot_from_tool=np.eye(4).reshape(-1).tolist(), initial_joints=[0.] * 7,
                  regions=[[0, 0, 0, 1, 0, 1, 1, 0, 1]],
                  cameras=[dict(identity='fixture', device='unused', rectification=str(geometry),
                                robot_from_camera=np.eye(4).reshape(-1).tolist())],
                  controller_socket='unused', policy={},
                  assets=dict(held_geometry=str(geometry), grasp_volume=str(volume)))
    from scenefields.perception import (
        BUNDLE_FORMAT,
        PERCEPTION_PLUGIN_LIBRARY,
        engine_filenames,
    )
    directory=tmp_path/'perception';directory.mkdir()
    files={}
    for name in (*engine_filenames(1),PERCEPTION_PLUGIN_LIBRARY):
        value=b'fixture';(directory/name).write_bytes(value)
        files[name]=dict(bytes=len(value))
    metadata = dict(
        format=BUNDLE_FORMAT,
        robot='yam',
        files=files,
    )
    (directory/'manifest.json').write_text(json.dumps(metadata))
    source['assets']['perception']=str(directory)
    output = module.package(source, tmp_path / 'packaged')
    manifest = json.loads((output / 'deployment.json').read_text())
    assert manifest['schema'] == 'robot_deploy.deployment/4'
    assert manifest['depth_source'] == 'nn'
    assert manifest['contract']['width'] == 1280 and manifest['contract']['height'] == 720
    assert 'perception' in manifest['assets']
    assert not {'segmentation','stereo'} & manifest['assets'].keys()
    # Replay export must retain the native grid, without resizing recordings.
    import struct
    capture = tmp_path / 'capture.npz'
    np.savez(capture, left_rgb=np.zeros((1, 720, 1280, 3), np.uint8),
             right_rgb=np.zeros((1, 720, 1280, 3), np.uint8),
             robot_joint_positions=np.zeros((1, 7)), capture_timestamp_ns=np.zeros(1, np.uint64))
    source['replay'] = [str(capture)]
    replay = module.package(source, tmp_path / 'replay_bundle')
    assert struct.unpack('<4I', (replay / 'replay.bin').read_bytes()[8:24]) == (1, 1280, 720, 1)
