# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise operator intent and display leases without opening cameras or a robot."""
import copy
import json
import sys
from types import SimpleNamespace as NS

import pytest
from robot_pipeline.native_ui import (
    IDENTITY,
    NativeOperatorControls,
    NativeRenderer,
    NativeViewControls,
)


class Perception:
    def __init__(self):
        self.__dict__.update(object_score=.38, robot_score=.09, object_mask=.42, robot_mask=.03,
                             robot_dilation=11,
                             decay=.569, minimum_weight=1.61, tracker_memory=45, selected_tracker_memory=300,
                             tracker_center_distance=.03, tracker_reacquire_distance=.2, tracker_similarity=.7,
                             hq_only=True, hq_held=False, hq_model=0)


class Planning:
    def __init__(self):
        self.__dict__.update(denoiser=0, candidates=100, minimum_attachment_points=5, minimum_points_in_volume=1, approach_offset=-.15,
                             lift_offset=-.15, grasp_score=-1., selection_radius=.1, refine=True, record_stereo=False)


class Speeds:
    def __init__(self):
        self.arm, self.grasp_insertion = .5, .8


class Viewer:
    """Only methods used by this UI; no broad no-op fallback hiding API mistakes."""
    def __init__(self):
        self.values, self.buttons, self.calls, self.polygons = {}, set(), [], {}
        self.pose_event = self.axis_event = None

    def configure_ui_section(self, *a): pass
    def set_ui_defaults(self, values): self.values.update(values)
    def add_ui_checkbox(self, key, label, value, **k): self._register(key, value)
    def add_ui_combo(self, key, label, choices, value, **k): self._register(key, value)
    def add_ui_slider_int(self, key, label, lo, hi, step, value, **k): self._register(key, value)
    add_ui_slider_float = add_ui_slider_int
    def add_ui_button(self, key, *a, **k): self._register(key, None)
    def add_ui_text(self, key, label, value, **k): self._register(key, value)
    def _register(self, key, value):
        assert key not in self.values, f"Duplicate UI registration: {key}"
        self.values[key] = value
    def ui_checkbox(self, key): return self.values[key]
    ui_int = ui_float = ui_combo = ui_checkbox
    def ui_values(self): return {k: v for k, v in self.values.items() if isinstance(v, (int, float))}
    def set_ui_checkbox(self, key, value): self.values[key] = value
    set_ui_int = set_ui_float = set_ui_text = set_ui_checkbox
    def consume_ui_button(self, key):
        assert key in self.values
        hit = key in self.buttons
        self.buttons.discard(key)
        return hit
    def set_world_bounds(self, *a): pass
    def set_world_bounds_visible(self, *a): pass
    def set_mask_alpha(self, *a): pass
    def clear_robot_trajectory(self): self.calls.append(("clear_trajectory",))
    def clear_selected(self): pass
    def poll_pose_marker(self):
        event, self.pose_event = self.pose_event, None
        return event
    def set_pose_marker(self, pose, **k): self.calls.append(("pose", tuple(pose)))
    def clear_pose_marker(self): pass
    def poll_axis_marker(self):
        event, self.axis_event = self.axis_event, None
        return event
    def set_axis_marker(self, *a): pass
    def clear_axis_marker(self): pass
    def update_detection_scene(self, *a):
        self.calls.append(("detections", a[-1]))
        return {"objects": [{"source_index": 1, "track_id": 37, "class_id": 0}]}
    def clear_point_cloud(self): self.calls.append(("clear_cloud",))
    def set_image(self, image): self.calls.append(("image", image))
    def set_mask(self, mask, **options): self.calls.append(("mask", mask, options))
    def set_robot_joint_state(self, state): self.calls.append(("robot_state", state))
    def set_scored_mesh_instances(self, *args): self.calls.append(("grasp_instances", *args))
    def set_status_label(self, position, text): self.calls.append(("status_label", position, text))
    def set_robot_joint_trajectory(self, trajectory): self.calls.append(("trajectory", trajectory))
    def play_robot_trajectory(self, phase_dt, steps): self.calls.append(("play", phase_dt, steps))
    def set_boxes_2d(self, boxes, colors): self.calls.append(("boxes", boxes, colors))
    def clear_image(self): self.calls.append(("clear_image",))
    def clear_mask(self): self.calls.append(("clear_mask",))
    def clear_boxes_2d(self): self.calls.append(("clear_boxes",))
    def set_sparse_voxels(self, *a): self.calls.append(("voxels",))
    def clear_sparse_voxels(self): self.calls.append(("clear_voxels",))
    def set_esdf_slice(self, *a): self.calls.append(("slice",))
    def clear_esdf_slice(self): pass
    def clear_robot_spheres(self): pass
    def set_robot_spheres(self, *a): self.calls.append(("spheres",))


class Owner:
    def __init__(self): self.calls = []
    def set_perception(self, *a): self.calls.append(("perception", *a))
    def set_planning(self, *a): self.calls.append(("planning", *a))
    def set_speeds(self, *a): self.calls.append(("speeds", *a))
    def set_view(self, view): self.calls.append(("view", view))
    def prepare_pick(self, object_id): self.calls.append(("prepare", object_id)); return 17
    def prepare_home(self): self.calls.append(("prepare_home",)); return 18
    def prepare_pose(self, *a): self.calls.append(("pose", *a)); return 19
    def execute(self, *a): self.calls.append(("execute", *a))
    def start_auto(self): self.calls.append(("auto",))
    def go_home(self): self.calls.append(("home",))
    def stop(self): self.calls.append(("stop",))
    def reset_fault(self): self.calls.append(("reset_fault",))
    def clear_plan(self): self.calls.append(("clear",))
    def clear_attachment(self): self.calls.append(("detach",))
    def set_gripper(self, closed): self.calls.append(("gripper", closed))
    def refresh_depth(self): self.calls.append(("refresh",))
    def capture_stereo(self): self.calls.append(("stereo",))
    def set_task_recording(self, enabled): self.calls.append(("task_recording", enabled))
    def set_drop_pose(self, *a): self.calls.append(("drop", *a))


@pytest.fixture
def ui(tmp_path, monkeypatch):
    from robot_pipeline import viewer_settings
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"values": {"task_auto": 1, "foundation": 1, "run": 0, "task_stereo_record": 1, "raw_stereo_record": 1, "record_data": 1, "record_viewer": 1, "show_pose_target": 1,
                                           "object_score_threshold": .38, "robot_score_threshold": .09,
                                           "object_mask_threshold": .42, "robot_mask_threshold": .03}}))
    monkeypatch.setattr(viewer_settings, "SETTINGS_PATH", path)
    monkeypatch.setitem(sys.modules, "robot_pipeline._deployment", NS(PerceptionSettings=Perception,
                          PlanningSettings=Planning, ViewSettings=NS, ExecutionSpeeds=Speeds))
    status = NS(perception=Perception(), planning=Planning(), speeds=Speeds(), esdf_shape=(16, 20, 24),
                view=NS(mode=5, probability_class=0, slice_axis=2, slice_range=.23), camera_count=1,
                volume_origin=(0., 0., .5), volume_dimensions=(1., 1., 1.), tool_pose=IDENTITY, drop_pose=IDENTITY,
                active=False, automatic=False, error="", pending_plan=0, ready=True, phase="observing", foundation_stereo=False,
                detection_regions=[[0., 0., 0., 1., 0., 1., 1., 0., 1.]] * 2,
                run_record=str(tmp_path / "run.jsonl"), last_stereo_capture="",
                controller=NS(feedback=None, error=""), measured_joints=[0.] * 7)
    viewer, owner = Viewer(), Owner()
    controls = NativeViewControls(viewer, status, {"grasp_ddpm": "unused"})
    regions = NS(save=lambda rows: owner.calls.append(("save_regions", rows)), drawing=False)
    operator = NativeOperatorControls(viewer, owner, controls, regions, status)
    return viewer, owner, controls, operator, status


def click(ui, key):
    v, d, c, o, s = ui
    v.buttons.add(key)
    return o.tick(s, s.detection_regions)


def test_startup_keeps_motion_and_depth_explicit_and_preserves_thresholds(ui):
    v, d, c, o, s = ui
    assert not v.ui_checkbox("task_auto")
    assert not {"foundation", "grasp_denoiser", "hq_held", "hq_depth_model", "perception", "planning_apply", "mapping_apply", "speeds"} & v.values.keys()
    assert not {"task_stereo_record", "raw_stereo_record", "video_start", "video_stop"} & v.values.keys()
    assert not v.ui_checkbox("record_data") and not v.ui_checkbox("record_viewer")
    assert v.ui_checkbox("run")
    assert not v.ui_checkbox("point_cloud_visible")
    assert v.ui_checkbox("mapping_visible") and v.ui_checkbox("show_robot_mesh")
    assert c.perception().object_mask == .42 and c.perception().robot_score == .09
    assert {"mapping_reset", "esdf_visible", "plan_pose_target", "drop_plan", "task_open_gripper",
            "point_stride", "tracker_feature_similarity", "grasp_model", "capture_stereo"} <= v.values.keys()
    assert o.tick(s, s.detection_regions) is None and d.calls == []
    v.values["task_auto"] = True
    assert o.tick(s, s.detection_regions) is None and d.calls == []
    click(ui, "task_start")
    assert d.calls == [("auto",)]


def test_record_data_toggles_stereo_and_attachment_capture_together(ui, monkeypatch):
    from robot_pipeline import raw_stereo_video
    instances = []
    class Video:
        def __init__(self, owner, directory, *, calibration_dir, fps):
            self.directory, self.error, self.fps = directory, None, fps
            self.frames, self.dropped = 7, 2
            self.alive, self.stopped, self.joined = True, False, False
            self._thread = NS(is_alive=lambda: self.alive)
            instances.append(self)
        def stop(self): self.stopped = True
        def join(self): self.joined, self.alive = True, False
    monkeypatch.setattr(raw_stereo_video, "RawStereoVideo", Video)
    v, d, c, o, s = ui
    s.active, s.pending_plan = True, 17
    v.values["raw_stereo_rate"] = 2
    v.values["record_data"] = True
    o.record_raw_stereo(s)
    first = instances[0]
    assert first.fps == 60 and d.calls == [("task_recording", True)]
    assert not v.values["record_viewer"] and o.video is None
    viewer_video = o.video = NS()
    v.values["record_viewer"] = True
    v.values["raw_stereo_rate"] = 1
    o.record_raw_stereo(s)
    assert first.fps == 60
    assert o.raw_stereo is first and "Recording 7 stereo pairs + task data" in v.values["raw_stereo_status"]
    v.values["record_data"] = False
    o.record_raw_stereo(s)
    assert first.stopped and not first.joined and "Flushing" in v.values["raw_stereo_status"]
    assert d.calls[-1] == ("task_recording", False)
    v.values["record_data"] = True
    o.record_raw_stereo(s)
    assert len(instances) == 1  # Cannot restart until the old queue is drained.
    first.alive = False
    o.record_raw_stereo(s)
    assert len(instances) == 2
    second = instances[1]
    assert second.fps == 30
    second.error, second.alive = "Disk full", False
    o.record_raw_stereo(s)
    assert not v.values["record_data"] and "Disk full" in v.values["raw_stereo_status"]
    assert d.calls == [("task_recording", True), ("task_recording", False)] * 2
    assert s.active and s.pending_plan == 17
    assert v.values["record_viewer"] and o.video is viewer_video


def test_data_start_failure_rolls_back_attachment_capture(ui, monkeypatch):
    from robot_pipeline import raw_stereo_video
    def fail(*args, **kwargs):
        raise OSError("Encoder unavailable")
    monkeypatch.setattr(raw_stereo_video, "RawStereoVideo", fail)
    v, d, c, o, s = ui
    s.active, s.pending_plan = True, 17
    v.values["record_data"] = True
    o.record_raw_stereo(s)
    assert d.calls == [("task_recording", True), ("task_recording", False)]
    assert s.pending_plan == 17 and s.active
    assert not v.values["record_data"] and not o.task_recording_enabled
    assert "Encoder unavailable" in v.values["raw_stereo_status"]


def test_viewer_recording_is_independent_and_flushes_asynchronously(ui, monkeypatch):
    from robot_pipeline import run_video
    instances = []
    class Video:
        def __init__(self, directory):
            self.directory, self.error = directory, None
            self.frames, self.dropped = 0, 0
            self.alive, self.stopped, self.joined = True, False, False
            self._thread = NS(is_alive=lambda: self.alive)
            instances.append(self)
        def capture(self, capture): self.frames += 1
        def stop(self, reason): self.stopped = True
        def join(self): self.joined, self.alive = True, False
    monkeypatch.setattr(run_video, "RunVideo", Video)
    v, d, c, o, s = ui
    v.values["record_viewer"] = True
    o.record_video(s)
    first = instances[0]
    assert first.frames == 1 and not v.values["record_data"] and not d.calls
    data = NS(error=None, frames=7, dropped=0, fps=30, directory="data")
    o.raw_stereo, o.task_recording_enabled = data, True
    v.values["record_data"] = True
    v.values["record_viewer"] = False
    o.record_video(s)
    assert first.stopped and not first.joined and "Flushing" in v.values["task_video_status"]
    v.values["record_viewer"] = True
    o.record_video(s)
    assert len(instances) == 1
    first.alive = False
    o.record_video(s)
    assert len(instances) == 2
    second = instances[1]
    second.error, second.alive = "Viewer resized", False
    o.record_video(s)
    o.record_video(s)
    assert not v.values["record_viewer"] and "Viewer resized" in v.values["task_video_status"]
    assert v.values["record_data"] and o.raw_stereo is data and o.task_recording_enabled
    assert not d.calls


def test_prepare_execute_and_stop_discard_simultaneous_commands(ui):
    v, d, c, o, s = ui
    v.values["object"] = 12
    click(ui, "prepare")
    assert d.calls == [("prepare", 12)] and not s.pending_plan
    s.pending_plan = 17
    click(ui, "execute")
    assert d.calls[-1] == ("execute", 17)
    o.pending_perception = (False, s.detection_regions, s.perception)
    v.buttons.update({"stop", "task_start", "task_open_gripper", "prepare"})
    assert o.tick(s, s.detection_regions) == "stop"
    assert d.calls[-1] == ("stop",) and not v.buttons
    assert o.pending_perception is None
    o.tick(s, s.detection_regions)
    assert d.calls[-1] == ("stop",)


@pytest.mark.parametrize("button,expected", [("task_open_gripper", ("gripper", False)),
    ("task_close_gripper", ("gripper", True)), ("task_clear_spheres", ("detach",)),
    ("release_payload", ("detach",)), ("capture_stereo", ("stereo",)),
    ("plan_home", ("prepare_home",)), ("home", ("home",)), ("clear_motion_plan", ("clear",)),
    ("task_abort", ("stop",)), ("task_reset_fault", ("reset_fault",))])
def test_actions_dispatch_to_native_owner(ui, button, expected):
    click(ui, button)
    assert ui[1].calls[-1] == expected


def test_fault_reset_discards_simultaneous_motion_and_auto(ui):
    v, d, c, o, s = ui
    v.values["task_auto"] = True
    o.plan_token, o.plan_kind, o.play_requested = 17, "home", True
    v.buttons.update({"task_reset_fault", "execute", "task_start", "home", "task_open_gripper"})
    assert o.tick(s, s.detection_regions) == "reset_fault"
    assert d.calls == [("reset_fault",)] and not v.buttons
    assert not v.values["task_auto"] and not o.plan_token and not o.play_requested
    o.tick(s, s.detection_regions)
    assert d.calls == [("reset_fault",)]


def test_stop_has_priority_over_fault_reset(ui):
    v, d, c, o, s = ui
    v.buttons.update({"stop", "task_reset_fault", "home"})
    assert o.tick(s, s.detection_regions) == "stop"
    assert d.calls == [("stop",)] and not v.buttons


def apply_live(ui, rows=None):
    v, d, c, o, s = ui
    o.restore_stage = None
    rows = s.detection_regions if rows is None else rows
    o.apply_live_edits(s, rows)
    o.live_changed -= .2
    return o.apply_live_edits(s, rows)


def test_planning_changes_apply_live_with_ddpm_only(ui):
    v, d, c, o, s = ui
    v.values["motion_grasp_candidates"] = 24
    assert apply_live(ui)
    applied = d.calls[-1][1]
    assert applied.candidates == 24 and applied.denoiser == 0
    s.planning = applied
    assert not o.apply_live_edits(s, s.detection_regions)
    click(ui, "prepare")
    assert d.calls[-1][0] == "prepare"


def test_drop_teaching_save_preview_and_stale_marker_send(ui):
    v, d, c, o, s = ui
    candidate = list(IDENTITY)
    candidate[3] = .3
    s.tool_pose = candidate
    click(ui, "drop_current")
    assert o.drop == tuple(candidate) and not d.calls
    click(ui, "drop_save")
    assert d.calls[-1] == ("drop", tuple(candidate))
    click(ui, "drop_plan")
    assert d.calls[-1] == ("pose", tuple(candidate), True)
    s.pending_plan = 19
    click(ui, "drop_send")
    assert d.calls[-1] == ("execute", 19)
    v.pose_event = tuple(IDENTITY)
    o.markers(s)
    with pytest.raises(ValueError, match="Plan the edited"):
        click(ui, "drop_send")
    assert d.calls[-1] == ("clear",)
    with pytest.raises(ValueError, match="Target changed"):
        click(ui, "execute")
    assert d.calls[-1] == ("clear",)


def test_pose_target_starts_hidden_and_drop_edits_stay_local_until_saved(ui):
    v, d, c, o, s = ui
    assert not v.ui_checkbox("show_pose_target")
    o.markers(s)
    assert not any(call[0] == "pose" for call in v.calls)
    v.values["drop_edit"] = True
    o.markers(s)
    assert v.calls[-1] == ("pose", tuple(s.drop_pose))
    candidate = list(s.drop_pose)
    candidate[3] += .05
    v.pose_event = tuple(candidate)
    o.markers(s)
    assert o.drop == tuple(candidate) and s.drop_pose != o.drop
    assert not d.calls
    click(ui, "drop_save")
    assert d.calls == [("drop", tuple(candidate))]


def test_only_acknowledged_settings_are_persisted(ui):
    v, d, c, o, s = ui
    v.values["object_score_threshold"] = .81
    v.values["motion_grasp_candidates"] = 24
    apply_live(ui)
    o.acknowledge(s)
    assert o.pending_perception is not None and not any(a[0] == "save_regions" for a in d.calls)
    c.save(s)
    saved = json.loads(c.path.read_text())["values"]
    assert saved["object_score_threshold"] == .38 and saved["motion_grasp_candidates"] == 100
    s.perception = copy.deepcopy(d.calls[0][2])
    o.acknowledge(s)
    assert o.pending_perception is None and d.calls[-1][0] == "save_regions"
    c.last_save = 0
    c.save(s)
    assert json.loads(c.path.read_text())["values"]["object_score_threshold"] == .81


def test_startup_restores_native_planning_and_speeds_after_perception_ack(ui):
    v, d, c, o, s = ui
    v.values.update(motion_grasp_candidates=24, arm=.32, insertion=.61)
    assert not o.restore_settings(s, s.detection_regions)
    assert [a[0] for a in d.calls] == ["perception"]
    assert not o.restore_settings(s, s.detection_regions)  # Wait for the acknowledgement.
    o.acknowledge(s)
    assert not o.restore_settings(s, s.detection_regions)
    assert d.calls[-1][0] == "planning" and d.calls[-1][1].candidates == 24
    s.planning = copy.deepcopy(d.calls[-1][1])
    assert not o.restore_settings(s, s.detection_regions) and not o.restored
    assert d.calls[-1][0] == "speeds" and d.calls[-1][1].arm == .32
    s.speeds = copy.deepcopy(d.calls[-1][1])
    assert o.restore_settings(s, s.detection_regions) and o.restored
    assert not any(call[0] in ("execute", "auto", "home", "gripper") for call in d.calls)


def test_region_edits_and_detection_sliders_apply_live_after_drawing(ui):
    v, d, c, o, s = ui
    rows = copy.deepcopy(s.detection_regions)
    rows[0] = [1., .2, .2, .8, .2, .8, .8, .2, .8]
    v.values["object_score_threshold"] = .9
    o.regions.drawing = True
    apply_live(ui, rows)
    assert d.calls == []
    o.regions.drawing = False
    s.active = True
    o.apply_live_edits(s, rows)
    assert d.calls == []
    s.active = False
    o.apply_live_edits(s, rows)
    assert d.calls[-1][0] == "perception" and d.calls[-1][2].object_score == .9
    o.acknowledge(s)
    assert o.pending_perception is not None
    s.detection_regions, s.perception = rows, copy.deepcopy(d.calls[-1][2])
    o.acknowledge(s)
    assert o.pending_perception is None and d.calls[-1] == ("save_regions", rows)


def test_live_edits_coalesce_and_wait_for_motion_and_ack(ui):
    v, d, c, o, s = ui
    o.restore_stage = None
    v.values["motion_grasp_candidates"] = 24
    o.apply_live_edits(s, s.detection_regions)
    assert not d.calls
    v.values["motion_grasp_candidates"] = 25
    o.apply_live_edits(s, s.detection_regions)
    assert not d.calls
    o.live_changed -= .2
    s.active = True
    o.apply_live_edits(s, s.detection_regions)
    assert not d.calls
    s.active = False
    o.apply_live_edits(s, s.detection_regions)
    assert len(d.calls) == 1 and d.calls[0][1].candidates == 25
    o.apply_live_edits(s, s.detection_regions)
    assert len(d.calls) == 1
    s.planning = copy.deepcopy(d.calls[0][1])
    assert not o.apply_live_edits(s, s.detection_regions)
    v.values["arm"] = .3
    apply_live(ui)
    assert d.calls[-1][0] == "speeds" and d.calls[-1][1].arm == .3


def test_bins_removed_and_settings_round_trip_including_last_camera_edit(ui):
    v, d, c, o, s = ui
    assert not {"bin_score_threshold", "bin_mask_threshold", "show_bins"} & v.values.keys()
    c.saved.update(bin_score_threshold=.8, bin_mask_threshold=.7, show_bins=True)
    v.values.update(mask_alpha=.37, show_robot_spheres=True, show_region=False, **{"@camera_yaw": 1.3})
    c.save(s, force=True)
    # Force also catches an edit made within the one-second periodic save window.
    v.values["@camera_yaw"] = 1.4
    c.save(s, force=True)
    saved = json.loads(c.path.read_text())["values"]
    assert not {"bin_score_threshold", "bin_mask_threshold", "show_bins"} & saved.keys()
    assert not {"task_auto", "foundation", "show_pose_target"} & saved.keys()
    assert saved["show_region"] is False
    reopened = Viewer()
    NativeViewControls(reopened, s, {"grasp_ddpm": "unused"})
    assert reopened.values["@camera_yaw"] == 1.4
    assert reopened.values["mask_alpha"] == .37 and reopened.values["show_robot_spheres"]


def tensor(shape, dtype="float32"):
    import math

    import numpy as np
    return {"ptr": 4096, "shape": shape, "dtype": dtype, "nbytes": math.prod(shape) * np.dtype(dtype).itemsize}


def test_renderer_handles_batched_shapes_rotated_image_and_display_controls(ui, tmp_path):
    v, d, c, o, s = ui
    shapes = {"rgb": ((1, 720, 1280, 3), "uint8"), "depth": ((1, 720, 1280), "float32"),
              "boxes": ((1, 2, 4), "float32"), "scores": ((1, 2), "float32"),
              "valid": ((1, 2), "int32"), "classes": ((1, 2), "int32"), "tracks": ((1, 2), "int32"),
              "roi": ((1, 2, 8, 8), "float32"), "robot_score": ((1, 1), "float32"),
              "robot_probability": ((1, 720, 1280), "float32")}
    visual = {k: tensor(*spec) for k, spec in shapes.items()}
    buffers = {"visual": visual, "images": [{"rgba_clockwise": tensor((1280, 720, 4), "uint8"),
                "mask_clockwise": tensor((1280, 720), "uint32"), "boxes_clockwise": tensor((4, 4)),
                "boxes_rgba": tensor((4, 4), "uint8")}], "voxels": tensor((1, 4)), "voxel_rgba": tensor((1, 4), "uint8"),
                "slice_voxels": tensor((1, 4)), "slice_rgba": tensor((1, 4), "uint8")}
    lease = NS(buffers=lambda: buffers)
    renderer = NativeRenderer(v, [{"robot_from_camera": IDENTITY}], tmp_path, {}, [[400., 0., 336., 0., 400., 188., 0., 0., 1.]])
    v.values["point_cloud_visible"] = False
    renderer.render(lease, 0, s, c, o)
    options = next(a[1] for a in v.calls if a[0] == "detections")
    assert options["object_score_threshold"] == .38 and options["robot_mask_threshold"] == .03
    # The native rotated inset owns the image, mask, and 2D boxes. Updating the
    # unrotated detector inset too used to resize textures twice per frame.
    assert options["update_image"] is False
    assert "show_bins" not in options
    assert "bin_score_threshold" not in options and "held_score_threshold" not in options
    image = next(a[1] for a in v.calls if a[0] == "image")
    assert image.owner is lease and image.__cuda_array_interface__["shape"] == (1280, 720, 4)
    assert next(a[2] for a in v.calls if a[0] == "mask") == dict(robot_label=1, label_offset=2)
    assert ("clear_cloud",) in v.calls
    assert renderer.resolve_box(0, 1) == 37 and renderer.resolve_box(0, 0) is None
    assert renderer.resolve_box(0, 2) is None
    v.calls.clear()
    v.values["show_masks"] = False
    v.values["draw_2d_boxes"] = False
    v.values["mapping_visible"] = False
    renderer.render(lease, 0, s, c, o)
    assert {a[0] for a in v.calls} >= {"clear_mask", "clear_boxes", "clear_voxels"}
    c.update_view(d)
    assert d.calls[-1][0] == "view" and d.calls[-1][1].mode == 5


def test_new_plan_automatically_plays_once_with_native_phase_timing(ui, tmp_path):
    v, d, c, o, s = ui
    buffers = {"visual": {}, "images": [{"rgba_clockwise": tensor((1280, 720, 4), "uint8"),
        "mask_clockwise": tensor((1280, 720), "uint32"), "boxes_clockwise": tensor((4, 4)),
        "boxes_rgba": tensor((4, 4), "uint8")}], "voxels": tensor((0, 4)),
        "slice_voxels": tensor((0, 4)), "preview_joints": tensor((16, 7)),
        "preview_generation": 3, "preview_phase_dt": [.02, .05, .01, .03]}
    renderer = NativeRenderer(v, [{"robot_from_camera": IDENTITY}], tmp_path, {}, [[400., 0., 336., 0., 400., 188., 0., 0., 1.]])
    renderer.robot_loaded = True
    renderer.telemetry = NS(update=lambda feedback: None)
    s.pending_plan = 17
    lease = NS(buffers=lambda: buffers)
    renderer.render(lease, 0, s, c, o)
    assert [a[0] for a in v.calls if a[0] in ("trajectory", "play")] == ["trajectory", "play"]
    assert next(a for a in v.calls if a[0] == "play") == ("play", [.02, .05, .01, .03], 4)
    v.calls.clear()
    renderer.render(lease, 0, s, c, o)
    assert not any(a[0] in ("trajectory", "play") for a in v.calls)
    assert not any(a[0] in ("image", "robot_state", "detections") for a in v.calls)
    s.phase = "close"
    renderer.render(lease, 0, s, c, o)
    assert ("status_label", (0., 0., .5), "Closing gripper") in v.calls
    assert not any(a[0] in ("image", "robot_state", "detections") for a in v.calls)
    s.phase = "error"
    renderer.render(lease, 0, s, c, o)
    assert ("status_label", (0., 0., .5), "Robot stopped — check controls") in v.calls
    s.phase = "observing"
    # Feedback updates independently of a new camera lease.
    s.controller.feedback = NS(position=[.1] * 7, fault=0)
    renderer.render(lease, 0, s, c, o)
    assert any(a[0] == "robot_state" for a in v.calls)
    assert not any(a[0] in ("image", "detections") for a in v.calls)
    o.play_requested = True
    renderer.render(lease, 0, s, c, o)
    assert ("play", [.02, .05, .01, .03], 4) in v.calls
    v.calls.clear()
    v.values["task_show_preview"] = False
    renderer.render(lease, 0, s, c, o)
    assert ("clear_trajectory",) in v.calls
    assert not any(a[0] == "play" for a in v.calls)


def test_auto_grasp_display_candidates_selected_then_cleared(ui, tmp_path):
    v, d, c, o, s = ui
    shapes = {"rgb": ((1, 720, 1280, 3), "uint8"), "depth": ((1, 720, 1280), "float32"),
              "boxes": ((1, 2, 4), "float32"), "scores": ((1, 2), "float32"),
              "valid": ((1, 2), "int32"), "classes": ((1, 2), "int32"), "tracks": ((1, 2), "int32"),
              "roi": ((1, 2, 8, 8), "float32"), "robot_score": ((1, 1), "float32"),
              "robot_probability": ((1, 720, 1280), "float32")}
    visual = {key: tensor(*spec) for key, spec in shapes.items()}
    visual.update(grasp_transforms=tensor((12, 4, 4)), grasp_scores=tensor((12,)))
    buffers = {"visual": visual,
        "images": [{"rgba_clockwise": tensor((1280, 720, 4), "uint8"),
        "mask_clockwise": tensor((1280, 720), "uint32"), "boxes_clockwise": tensor((4, 4)),
        "boxes_rgba": tensor((4, 4), "uint8")}], "voxels": tensor((0, 4)),
        "slice_voxels": tensor((0, 4)), "preview_joints": tensor((0, 7)), "preview_generation": 1}
    renderer = NativeRenderer(v, [{"robot_from_camera": IDENTITY}], tmp_path, {}, [[400., 0., 336., 0., 400., 188., 0., 0., 1.]])
    renderer.mesh_loaded = True
    s.automatic = True
    v.values["show_gripper_mesh"] = False
    v.values["num_grasps"] = 9
    lease = NS(buffers=lambda: buffers)
    renderer.render(lease, 0, s, c, o)
    assert next(x for x in v.calls if x[0] == "grasp_instances")[4] == 9
    v.calls.clear()
    visual.update(grasp_transforms=tensor((1, 4, 4)), grasp_scores=tensor((1,)))
    buffers["preview_generation"] += 1
    renderer.render(lease, 0, s, c, o)
    assert next(x for x in v.calls if x[0] == "grasp_instances")[4] == 1
    v.calls.clear()
    del visual["grasp_transforms"], visual["grasp_scores"]
    buffers["preview_generation"] += 1
    renderer.render(lease, 0, s, c, o)
    assert next(x for x in v.calls if x[0] == "grasp_instances")[4] == 0


def test_previous_viewer_slider_preferences_are_restored(ui):
    v, d, c, o, s = ui
    c.path.write_text(json.dumps({"values": {"task_speed_scale": .35, "task_grasp_insertion_scale": .65,
        "motion_candidates": 24, "visible_grasps": 17, "instance_selection_radius": .18,
        "selected_tracker_memory_frames": 1500, "tracker_reacquire_distance": .8}}))
    reopened = NativeViewControls(Viewer(), s, {"grasp_ddpm": "unused"})
    assert reopened.viewer.ui_float("arm") == .35 and reopened.viewer.ui_float("insertion") == .65
    assert reopened.planning().candidates == 24 and reopened.planning().selection_radius == .18
    assert reopened.viewer.ui_int("num_grasps") == 17
    assert reopened.perception().selected_tracker_memory == 1500 and reopened.perception().tracker_reacquire_distance == .8


def test_video_stop_leaves_ui_responsive_until_shutdown(ui):
    v, d, c, o, s = ui
    stopped, joined = [], []
    video = NS(error=None, stop=stopped.append, join=lambda: joined.append(True), _thread=NS(is_alive=lambda: True))
    o.video = video
    v.values["record_viewer"] = False
    o.record_video(s)
    assert stopped == ["operator_stop"] and not joined and o.video is None
    v.buttons.add("stop")
    o.tick(s, s.detection_regions)
    assert d.calls[-1] == ("stop",)
    o.stop_video("viewer_closed", wait=True)
    assert joined == [True]


def test_occupancy_threshold_applies_and_persists_acknowledged_value(ui):
    v, d, c, o, s = ui
    assert v.values["minimum_points_in_volume"] == 1
    v.values["minimum_points_in_volume"] = 0
    o.tick(s, s.detection_regions)
    assert not d.calls
    apply_live(ui)
    assert d.calls[-1][1].minimum_points_in_volume == 0
    s.planning.minimum_points_in_volume = 0
    c.last_save = 0
    c.save(s)
    assert json.loads(c.path.read_text())["values"]["minimum_points_in_volume"] == 0


def test_live_float32_ack_does_not_reapply_or_block_next_edit(ui):
    import struct
    v, d, c, o, s = ui
    v.values["object_score_threshold"] = .81
    rows = copy.deepcopy(s.detection_regions)
    rows[0] = [1., .2, .2, .8, .2, .8, .8, .2, .8]
    apply_live(ui, rows)
    rounded = lambda x: struct.unpack("f", struct.pack("f", x))[0]
    s.perception = copy.deepcopy(d.calls[-1][2])
    s.perception.object_score = rounded(.81)
    s.detection_regions = [[rounded(x) for x in row] for row in rows]
    o.acknowledge(s)
    assert not o.apply_live_edits(s, rows)
    assert len([call for call in d.calls if call[0] == "perception"]) == 1
    v.values["arm"] = .3
    apply_live(ui, rows)
    s.speeds = copy.deepcopy(d.calls[-1][1]); s.speeds.arm = rounded(.3)
    assert not o.apply_live_edits(s, rows)
