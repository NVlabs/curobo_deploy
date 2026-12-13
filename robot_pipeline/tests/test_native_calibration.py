# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline geometry, capture, registration and apply checks; no physical devices."""

import json
import struct
import time
from types import SimpleNamespace

import numpy as np
import pytest
from robot_pipeline.native_calibration import (
    CalibrationSession,
    RobotSurface,
    filter_observation,
    robot_points,
    stationary_feedback,
)


def visual_fixture(path):
    def name(f, value):
        encoded = value.encode()
        f.write(struct.pack("<I", len(encoded)) + encoded)

    with path.open("wb") as f:
        f.write(b"VIZROB2\0" + struct.pack("<4I", 2, 6, 2, 2))
        name(f, "kinematics")
        for n in ["moving", "base"]:
            name(f, n)
        np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2]],
            dtype="<f4",
        ).tofile(f)
        np.array([[0, 1, 2], [3, 4, 5]], dtype="<u4").tofile(f)
        np.array([0, 0, 0, 1, 1, 1], dtype="<u4").tofile(f)
        np.zeros((6, 4), dtype=np.uint8).tofile(f)


def test_surface_uses_named_link_mapping_and_wxyz_fk(tmp_path):
    p = tmp_path / "robot.vizrobot"
    visual_fixture(p)
    surface = RobotSurface(p, ["base", "moving", "unused"], samples=1000)
    points, normals = surface.at(
        [[10, 0, 0], [0, 3, 0], [0, 0, 0]],
        [[1, 0, 0, 0], [2**-0.5, 0, 0, 2**-0.5], [1, 0, 0, 0]],
    )
    assert set(surface.links) == {0, 1}
    base = surface.links == 0
    moving = surface.links == 1
    np.testing.assert_allclose(points[base, 2], 2)
    assert np.all(points[base, 0] >= 10)
    assert np.all(points[moving, 0] <= 1e-8) and np.all(points[moving, 1] >= 3)
    np.testing.assert_allclose(
        normals, np.tile([0, 0, 1], (len(normals), 1)), atol=1e-6
    )
    with pytest.raises(ValueError, match="FK rotation"):
        surface.at(np.zeros((3, 3)), np.zeros((3, 4)))


def feedback():
    return SimpleNamespace(
        status=lambda: SimpleNamespace(
            error="",
            pending=False,
            feedback=SimpleNamespace(
                sample_ns=time.monotonic_ns(),
                accepted=5,
                applied=5,
                state=1,
                fault=0,
                position=np.zeros(7),
                velocity=np.zeros(7),
            ),
        )
    )


def test_stationary_feedback_rejects_motion_stale_and_unacknowledged():
    client = feedback()
    np.testing.assert_array_equal(stationary_feedback(client), np.zeros(7))
    for field, value in [
        ("sample_ns", 0),
        ("state", 2),
        ("fault", 1),
        ("velocity", np.ones(7)),
        ("applied", 4),
    ]:
        state = client.status()
        setattr(state.feedback, field, value)
        with pytest.raises(ValueError):
            stationary_feedback(SimpleNamespace(status=lambda: state))


def test_unprojection_excludes_invalid_depth_and_mask_edges():
    depth = np.ones((10, 10), dtype=np.float32)
    probability = np.ones_like(depth)
    depth[5, 5] = np.nan
    points = robot_points(
        depth, probability, dict(fx=10, fy=10, cx=5, cy=5), maximum=1000
    )
    assert len(points) < 64 and np.isfinite(points).all()
    assert np.all(points[:, 2] == 1)
    assert not np.any(np.all(points[:, :2] == 0, axis=1))


def test_capture_reads_feedback_without_motion_commands(tmp_path):
    session = CalibrationSession.__new__(CalibrationSession)
    session.client = feedback()
    session.root = tmp_path
    session.bundle = tmp_path / "bundle"
    session.directory = tmp_path / "calibration"
    session.camera = dict(device="/dev/fake", rectification="camera.bin")
    session.manifest = dict(source=dict(fps=60))
    session.seed = np.eye(4, dtype=np.float32)
    session.meshes = []
    session.joints = []
    session.robot_score = 0.5
    session.mask_threshold = 0.5
    session.mask_dilation = 0
    session.global_fit = False
    session.opened = False
    session.paths = []
    session.observations = []
    session.surfaces = []
    session.observation_quality = []
    session.contract = {"fixture": True}
    session.candidate = "stale"

    class Runner:
        calibration = dict(fx=700, fy=700, cx=640, cy=360)

        def open_camera(self, device, *, calibration_map, fps):
            assert device == "/dev/fake" and fps == 60

        def set_robot_mask_dilation(self, radius):
            assert radius == 0

        def reset_depth_history(self):
            pass

        def capture(self, **kwargs):
            assert kwargs["robot_joints"].shape == (7,)
            return dict(
                capture_timestamp_monotonic=True,
                capture_timestamp_ns=time.monotonic_ns(),
            )

        def download_cuda_outputs(self, names):
            return dict(
                depth_m=np.ones((1, 1, 720, 1280), dtype=np.float32),
                robot_mask_fullres_probabilities=np.ones((1, 1, 720, 1280)),
                robot_scores=np.array([0.9]),
                robot_link_positions=np.zeros((2, 3)),
                robot_link_quaternions=np.tile([1, 0, 0, 0], (2, 1)),
                left_rgb=np.zeros((720, 1280, 3), dtype=np.uint8),
            )

    session.runner = Runner()
    xy = np.stack(
        np.meshgrid(np.linspace(-1, 1, 50), np.linspace(-0.6, 0.6, 40)), axis=-1
    ).reshape(-1, 2)
    plane = np.column_stack((xy, np.ones(len(xy))))
    session.surface = SimpleNamespace(
        at=lambda *a: (plane, np.tile([0, 0, 1], (len(plane), 1))),
        mesh_at=lambda *a: plane.astype(np.float32),
    )
    frames, count = session.capture(frames=5)
    assert frames == 5 and count == 5000 and session.candidate is None
    assert (
        len(session.observations) == 1 and (session.directory / "session.json").exists()
    )
    session.robot_score = 0.99
    with pytest.raises(
        ValueError, match="Robot detection score 0.900 is below threshold 0.990"
    ):
        session.capture(frames=5)
    assert len(session.observations) == 1


def test_fit_requires_review_and_preserves_previous_calibration(tmp_path):
    rng = np.random.default_rng(3)
    normal = rng.normal(size=(3000, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    surface = normal * np.array([0.2, 0.14, 0.1])
    normals = normal / np.array([0.2, 0.14, 0.1])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    truth = np.eye(4)
    truth[:3, 3] = [0.2, -0.1, 1.0]
    observed = surface + truth[:3, 3]
    session = CalibrationSession.__new__(CalibrationSession)
    session.directory = tmp_path / "state/calibration"
    session.root = tmp_path / "release"
    session.camera = dict(identity="camera")
    session.seed = truth.copy()
    session.seed[:3, 3] += [0.005, -0.005, 0.003]
    session.global_fit = False
    session.meshes = []
    session.observations = [observed]
    session.surfaces = [(surface, normals)]
    session.observation_quality = []
    session.candidate = None
    path = session.root / "bundle/deployment.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            dict(
                cameras=[
                    dict(
                        identity="camera",
                        robot_from_camera=np.linalg.inv(session.seed)
                        .reshape(-1)
                        .tolist(),
                    )
                ]
            )
        )
    )
    original = path.read_bytes()
    errors = session.fit()
    assert max(errors) < 0.001 and path.read_bytes() == original
    np.testing.assert_allclose(session.seed, truth, atol=0.001)
    with pytest.raises(ValueError, match="visually confirm"):
        session.apply(False)
    assert path.read_bytes() == original
    session.apply(True)
    saved = json.loads((session.directory / "camera_from_robot.json").read_text())
    assert saved["validation"] == "operator_visually_confirmed"
    np.testing.assert_allclose(saved["camera_from_base"], truth, atol=0.001)
    assert list(session.directory.glob("previous-*.json")) and session.candidate is None


@pytest.mark.parametrize(
    "global_fit,native_rms,shared_error,success,accepted",
    [
        (True, 0.08, 0.09, True, True),
        (False, 0.08, 0.01, True, True),
        (False, 0.01, 0.09, True, True),
        (True, np.nan, 0.01, True, False),
        (True, 0.01, np.nan, True, False),
        (True, 0.08, 0.09, False, False),
    ],
)
def test_large_finite_error_allows_candidate_and_reviewed_save(
    tmp_path, monkeypatch, global_fit, native_rms, shared_error, success, accepted
):
    import sys

    import robot_pipeline.native_calibration as calibration

    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = 1
    result = SimpleNamespace(
        success=success, surface_rms=native_rms, error="",
        camera_from_base=transform, valid_ratio=1.0, icp_mean_distance=0.08,
    )
    seeds = []

    def detect(*args):
        seeds.append(args[-1])
        return result

    monkeypatch.setitem(
        sys.modules, "robot_pipeline._calibration",
        SimpleNamespace(PoseCalibration=lambda _: SimpleNamespace(detect=detect)),
    )
    monkeypatch.setattr(
        calibration, "fit_shared_transform",
        lambda *args: (transform, [shared_error], 1),
    )
    session = CalibrationSession.__new__(CalibrationSession)
    session.root = session.directory = tmp_path
    session.camera = dict(identity="camera")
    session.global_fit = global_fit
    session.seed = np.eye(4, dtype=np.float32)
    session.meshes = [np.zeros((3, 3), dtype=np.float32)]
    session.surface = SimpleNamespace(faces=np.array([[0, 1, 2]]))
    session.observations = [np.zeros((50, 3), dtype=np.float32)]
    session.surfaces = []
    session.observation_quality = []
    session.candidate = None
    if accepted:
        assert session.fit() == [shared_error]
        np.testing.assert_array_equal(session.display_transform, transform)
        np.testing.assert_array_equal(session.seed, transform)
        assert session.candidate["validation"] == "candidate_visual_inspection_required"
        assert session.candidate["native_registration"]["global_initialization"] == global_fit
        candidate = json.loads((tmp_path / "candidate.json").read_text())
        assert candidate["alignment_errors_m"] == [shared_error]
        assert candidate["native_registration"]["surface_rms_m"] == native_rms
        with pytest.raises(ValueError, match="visually confirm"):
            session.apply(False)
        bundle = tmp_path / "bundle/deployment.json"
        bundle.parent.mkdir()
        bundle.write_text(json.dumps(dict(cameras=[dict(
            identity="camera", robot_from_camera=np.eye(4).reshape(-1).tolist()
        )])))
        session.apply(True)
        saved = json.loads((tmp_path / "camera_from_robot.json").read_text())
        assert saved["alignment_errors_m"] == [shared_error]
        assert saved["native_registration"]["surface_rms_m"] == native_rms
        assert saved["validation"] == "operator_visually_confirmed"
    else:
        with pytest.raises(ValueError):
            session.fit()
        assert session.candidate is None
        assert not (tmp_path / "candidate.json").exists()
    assert (seeds[0] is None) == global_fit


def test_geometric_filter_rejects_background_and_requires_majority_overlap():
    rng = np.random.default_rng(1)
    surface = rng.normal(size=(2000, 3)) * 0.1
    normals = np.tile([0, 0, 1], (len(surface), 1))
    good = surface + np.array([0, 0, 1.0])
    points = np.concatenate((good, np.ones((500, 3)) * 4))
    seed = np.eye(4)
    seed[2, 3] = 1.0
    filtered, quality = filter_observation(points, (surface, normals), seed)
    assert len(filtered) == 2000 and quality["retained_fraction"] == 0.8
    with pytest.raises(ValueError, match="approximate existing calibration"):
        filter_observation(
            np.concatenate((good, np.ones((3000, 3)) * 4)), (surface, normals), seed
        )


def test_segmentation_starts_from_working_operator_settings_then_camera_preferences(
    tmp_path,
):
    from robot_pipeline.native_calibration import segmentation_settings

    (tmp_path / "viewer_settings.json").write_text(
        json.dumps(
            dict(
                values=dict(
                    robot_score_threshold=0.21,
                    robot_mask_threshold=0.06,
                    robot_mask_dilation_px=16,
                )
            )
        )
    )
    assert segmentation_settings(tmp_path, "camera") == dict(
        robot_score=0.21, mask_threshold=0.06, mask_dilation=16
    )
    path = tmp_path / "calibration/segmentation_settings.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            dict(
                camera_serial="camera",
                robot_score=0.3,
                mask_threshold=0.1,
                mask_dilation=8,
            )
        )
    )
    assert segmentation_settings(tmp_path, "camera") == dict(
        robot_score=0.3, mask_threshold=0.1, mask_dilation=8
    )
    assert segmentation_settings(tmp_path, "other-camera")["robot_score"] == 0.21


def test_open_camera_reapplies_bundled_image_settings_before_capture(
    tmp_path, monkeypatch
):
    import sys

    events = []
    monkeypatch.setitem(
        sys.modules,
        "robot_pipeline._native_runtime",
        SimpleNamespace(
            set_camera_controls=lambda device, settings: events.append(
                ("settings", device, settings)
            )
        ),
    )
    session = CalibrationSession.__new__(CalibrationSession)
    session.opened = False
    session.bundle = tmp_path
    session.camera = dict(
        device="/dev/test",
        rectification="map.bin",
        camera_settings=dict(brightness=6, contrast=4),
    )
    session.manifest = dict(source=dict(fps=60))
    session.runner = SimpleNamespace(
        open_camera=lambda *a, **kw: events.append(("open", a, kw))
    )
    session.open_camera()
    assert events[0] == ("settings", "/dev/test", dict(brightness=6, contrast=4))
    assert events[1][0] == "open" and session.opened
