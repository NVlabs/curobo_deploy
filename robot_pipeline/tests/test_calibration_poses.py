# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests only; no controller connection or camera access."""
import json

import numpy as np
import pytest
from robot_pipeline.calibration_poses import (
    PoseSession,
    fit_shared_transform,
    robot_identity,
)


def test_capture_requires_confirmation(tmp_path):
    session = PoseSession(tmp_path, "19283046", "robot")
    with pytest.raises(ValueError, match="Confirm"):
        session.capture(np.zeros(7), np.zeros((100, 3)), 20, confirmed=False)
    assert not session.path.exists()


def test_reuse_targets_not_old_observations(tmp_path):
    session = PoseSession(tmp_path, "19283046", "robot")
    session.capture(np.zeros(7), np.ones((100, 3)), 20, confirmed=True)
    loaded = PoseSession(tmp_path, "19283046", "robot")
    assert len(loaded.poses) == 1
    assert not loaded.observations
    assert loaded.run_id != session.run_id
    loaded.capture(np.zeros(7), np.ones((100, 3)), 20, confirmed=True, target=0)
    assert len(loaded.poses) == 1
    with np.load(tmp_path / loaded.run_id / "pose_000.npz") as record:
        np.testing.assert_array_equal(record["measured_joints"], np.zeros(7))


def test_duplicate_target_mismatch_and_bad_observations(tmp_path):
    session = PoseSession(tmp_path, "19283046", "robot")
    session.capture(np.zeros(7), np.ones((100, 3)), 20, confirmed=True)
    with pytest.raises(ValueError, match="similar"):
        session.capture(np.zeros(7), np.ones((100, 3)), 20, confirmed=True)
    with pytest.raises(ValueError, match="saved target"):
        session.capture(np.ones(7), np.ones((100, 3)), 20, confirmed=True, target=0)
    with pytest.raises(ValueError, match="Invalid filtered"):
        session.capture(np.ones(7), np.full((100, 3), np.nan), 20, confirmed=True)


@pytest.mark.parametrize("serial,identity", [("other", "robot"), ("19283046", "new")])
def test_contract_mismatch(tmp_path, serial, identity):
    PoseSession(tmp_path, "19283046", "robot").capture(
        np.zeros(7), np.ones((100, 3)), 20, confirmed=True)
    with pytest.raises(ValueError, match="contract mismatch"):
        PoseSession(tmp_path, serial, identity)


def test_unconfirmed_library_rejected(tmp_path):
    session = PoseSession(tmp_path, "19283046", "robot")
    session.capture(np.zeros(7), np.ones((100, 3)), 20, confirmed=True)
    payload = json.loads(session.path.read_text())
    payload["poses"][0]["confirmation"] = "automatic"
    session.path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unconfirmed"):
        PoseSession(tmp_path, "19283046", "robot")


def test_identity_changes_with_urdf(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("first")
    config = tmp_path / "robot.yml"
    config.write_text(f"kinematics:\n  urdf_path: {urdf}\n")
    before = robot_identity(config)
    urdf.write_text("changed")
    assert before != robot_identity(config)


@pytest.mark.parametrize("pose_count", [1, 2, 3])
def test_shared_transform_recovery(pose_count):
    pytest.importorskip("scipy")
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(10)
    surfaces = []
    observations = []
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_rotvec([.2, -.1, .3]).as_matrix()
    truth[:3, 3] = [.4, -.2, 1.2]
    for pose in range(pose_count):
        # A non-symmetric ellipsoid constrains a rigid transform at each pose.
        unit = rng.normal(size=(4000, 3))
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        scale = np.array([.2, .3, .45])
        vertices = unit * scale + [pose * .15, 0, 0]
        normals = unit / scale
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        surfaces.append((vertices, normals))
        observations.append(vertices @ truth[:3, :3].T + truth[:3, 3])
    initial = truth.copy()
    initial[:3, 3] += [.008, -.008, .01]
    fitted, errors, _ = fit_shared_transform(observations, surfaces, initial)
    np.testing.assert_allclose(fitted, truth, atol=1e-4)
    assert max(errors) < 1e-4


def test_requires_nonempty_observations():
    pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="at least one observation"):
        fit_shared_transform([], [], np.eye(4))


def test_requires_matching_robot_surface_for_each_observation():
    pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="matching robot surface"):
        fit_shared_transform([np.ones((100, 3))], [], np.eye(4))


def test_explicit_resume_preserves_observations_and_prior_provenance(tmp_path):
    session = PoseSession(tmp_path, "14717848", "robot", observation_contract="model")
    session.capture(np.zeros(7, np.float32), np.ones((100, 3), np.float32), 10,
        confirmed=True, capture_settings={"robot_sphere_prior": True, "depth": "scenefields_neural_filtered"})
    resumed = PoseSession(tmp_path, "14717848", "robot", resume_observations=True,
                          observation_contract="model")
    assert resumed.run_id == session.run_id and len(resumed.observations) == 1
    assert resumed.observation_metadata[0]["robot_sphere_prior"] is True
    with pytest.raises(ValueError, match="different model"):
        PoseSession(tmp_path, "14717848", "robot", resume_observations=True, observation_contract="other")


def test_clear_buffer_preserves_archive_and_never_reloads_old_samples(tmp_path):
    session = PoseSession(tmp_path, "14717848", "robot")
    session.capture(np.zeros(7, np.float32), np.ones((100, 3), np.float32), 10, confirmed=True)
    old_run = session.run_id
    session.clear()
    assert not session.poses and not session.observations and session.run_id != old_run
    assert list(tmp_path.glob("poses.archived.*.json"))
    assert (tmp_path / old_run / "pose_000.npz").exists()
    assert not PoseSession(tmp_path, "14717848", "robot", resume_observations=True).observations
