# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator actions, transactions and stale results; never opens robot hardware."""
import json
from copy import deepcopy

import pytest
from robot_pipeline.cli.deploy import DetectionRegionControl
from robot_pipeline.operator_ui import OperatorWorkspace
from test_native_ui import ui as ui  # Re-export the shared pytest fixture.


@pytest.fixture
def workspace(ui, tmp_path, monkeypatch):
    v, d, c, op, s = ui
    v.enabled, v.visible, v.polygons, v.drawing = {}, {}, {}, False
    v.set_ui_profile = lambda value: setattr(v, "profile", value)
    v.set_image_focus = lambda value: setattr(v, "image_focus", value)
    v.set_ui_enabled = lambda key, value: v.enabled.update({key: value})
    v.set_ui_visible = lambda key, value: v.visible.update({key: value})
    v.set_activity_cards = lambda values: setattr(v, "cards", values)
    v.clear_robot_target = lambda: v.calls.append(("clear_target",))
    v.set_robot_target_joint_state = lambda joints: v.calls.append(("target", tuple(joints)))
    v.cancel_image_region = lambda: setattr(v, "drawing", False)
    v.begin_image_region = lambda key: setattr(v, "drawing", True)
    v.image_region_editing = lambda: v.drawing
    v.set_image_regions_visible = lambda visible: None
    v.add_image_region = lambda key, *args: v.polygons.update({key: [[0, 0], [1, 0], [1, 1], [0, 1]]})
    v.set_image_region = lambda key, points: v.polygons.update({key: deepcopy(points)})
    v.image_region = lambda key: deepcopy(v.polygons[key])
    monkeypatch.setattr("robot_pipeline.viewer_defaults.REGION_DEFAULTS_PATH", tmp_path / "regions.json")
    monkeypatch.setattr("robot_pipeline.paths.STATE_ROOT", tmp_path)
    regions = DetectionRegionControl(v, [{"identity": "operator-test-camera"}], s.detection_regions[:1])
    op.regions, op.restore_stage = regions, None
    s.detection_regions = deepcopy(regions.rows)
    s.__dict__.update(planning_active=False, pose_preview_token=0, pose_preview_valid=False,
                      pose_preview_joints=[0.] * 7, pose_preview_error="", perception_calls=42,
                      mapping_calls=40, esdf_calls=43, grasp_calls=2, planning_calls=5, ik_calls=0)
    d.preview_pose = lambda pose: (d.calls.append(("ik", tuple(pose))) or 24 + sum(call[0] == "ik" for call in d.calls))
    d.prepare_random_pick = lambda: (d.calls.append(("random",)) or 27)
    d.finish_auto = lambda: d.calls.append(("finish_auto",))
    w = OperatorWorkspace(v, d, op, regions)
    return w, v, d, op, s, tmp_path


def click(workspace, key):
    w, v, d, op, s, _ = workspace
    v.buttons.add(key)
    return w.tick(s)


def valid_drop(workspace):
    w, v, d, op, s, _ = workspace
    click(workspace, "op_drop")
    s.pose_preview_token, s.pose_preview_valid = w.ik_token, True
    w.tick(s)


def test_initial_operator_view_and_debug_toggle_preserve_running_task(workspace):
    w, v, d, op, s, _ = workspace
    w.tick(s)
    assert v.profile == "Operator" and not v.image_focus and not d.calls
    s.active = True
    v.set_ui_checkbox("debug_view", True)
    w.tick(s)
    assert v.profile == "" and s.active and not d.calls
    v.set_ui_checkbox("debug_view", False)
    w.tick(s)
    assert v.profile == "Operator" and s.active and not d.calls


def test_region_drafts_do_not_apply_and_cancel_restores_polygon(workspace):
    w, v, d, op, s, _ = workspace
    original = deepcopy(s.detection_regions)
    click(workspace, "op_region")
    assert v.profile == "Region editor" and v.image_focus
    v.polygons["objects_region"][0] = [.2, .2]
    assert op.regions.tick(0) == original
    w.tick(s)
    assert not d.calls
    click(workspace, "op_region_cancel")
    assert op.regions.rows == original and not v.image_focus
    assert v.profile == "Operator" and not d.calls


def test_save_region_waits_for_native_ack_and_persists(workspace):
    w, v, d, op, s, root = workspace
    click(workspace, "op_region")
    v.polygons["objects_region"][0] = [.2, .2]
    op.regions.tick(0)
    click(workspace, "op_region_save")
    assert d.calls[-1][0] == "perception" and w.saving == "region"
    assert not (root / "regions.json").exists()
    s.detection_regions = deepcopy(w.region_candidate)
    op.acknowledge(s)
    w.tick(s)
    assert w.editor is None and (root / "regions.json").exists()
    assert json.loads((root / "regions.json").read_text())["operator-test-camera"]["enabled"]


def test_drop_editor_uses_ik_without_motion_and_defaults_to_base_arrows(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    assert [call[0] for call in d.calls] == ["ik"]
    assert op.marker_world_axes and not op.marker_rotation_enabled
    assert v.enabled["op_drop_save"]
    w.render(s)
    assert v.calls[-1][0] == "target"
    assert "Valid pose" == v.values["op_drop_validity"]


def test_stale_ik_ghost_is_hidden_during_drag(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    op.drop = tuple(x + .01 if i == 3 else x for i, x in enumerate(op.drop))
    w.render(s)
    assert v.calls[-1] == ("clear_target",)
    w.ik_time = 0
    w.tick(s)
    assert len([c for c in d.calls if c[0] == "ik"]) == 2
    assert not v.enabled["op_drop_save"]


def test_invalid_ik_disables_save(workspace):
    w, v, d, op, s, _ = workspace
    click(workspace, "op_drop")
    s.pose_preview_token, s.pose_preview_valid = w.ik_token, False
    w.tick(s)
    assert not v.enabled["op_drop_save"]
    assert v.values["op_drop_validity"] == "Unreachable or in collision"


def test_save_drop_plans_first_and_waits_for_disk_commit(workspace):
    w, v, d, op, s, root = workspace
    valid_drop(workspace)
    click(workspace, "op_drop_save")
    assert d.calls[-1] == ("pose", tuple(op.drop), True)
    assert not any(call[0] == "drop" for call in d.calls)
    s.pending_plan, s.phase = w.save_token, "prepared"
    w.tick(s)
    assert d.calls[-1] == ("drop", w.save_pose)
    assert w.saving == "drop"
    s.drop_pose, s.phase = w.save_pose, "observing"
    w.tick(s)
    assert w.editor == "drop"  # Disk writer has not acknowledged yet.
    target = root / "robot/operator_drop_pose.json"
    target.parent.mkdir()
    target.write_text(json.dumps({"robot_from_tool": list(w.save_pose)}))
    w.tick(s)
    assert w.editor is None and w.message == "Drop pose saved."
    assert not any(call[0] in ("execute", "home", "gripper", "auto") for call in d.calls)


def test_failed_drop_validation_preserves_previous_pose(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    old = tuple(s.drop_pose)
    click(workspace, "op_drop_save")
    s.phase, s.error = "error", "No collision-checked path"
    w.tick(s)
    assert w.editor == "drop" and w.saving is None
    assert "Move the marker and try again" in w.message
    assert tuple(s.drop_pose) == old and not any(call[0] == "drop" for call in d.calls)


def test_changed_pose_cannot_be_saved_by_a_stale_planning_result(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    click(workspace, "op_drop_save")
    op.drop = tuple(x + .1 if i == 3 else x for i, x in enumerate(op.drop))
    s.pending_plan, s.phase = w.save_token, "prepared"
    w.tick(s)
    assert not any(call[0] == "drop" for call in d.calls)
    assert w.editor == "drop" and w.saving is None


@pytest.mark.parametrize("prior", [None, "stop", "reset_fault", "operator_stop"])
def test_stop_cancels_pending_one_shot_before_execution(workspace, prior):
    w, v, d, op, s, _ = workspace
    w.single_token = s.pending_plan = 27
    if prior is None:
        v.buttons.add("op_stop")
    w.tick(s, prior)
    assert w.single_token == 0
    assert not any(call[0] == "execute" for call in d.calls)


def test_stop_wins_over_simultaneous_save(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    v.buttons.update(("op_stop", "op_drop_save"))
    w.tick(s)
    assert d.calls[-1] == ("stop",)
    assert not any(call[0] in ("pose", "drop") for call in d.calls)
    assert w.editor is None


def test_one_random_pick_executes_exactly_once(workspace):
    w, v, d, op, s, _ = workspace
    click(workspace, "op_pick")
    assert d.calls == [("random",)]
    s.pending_plan, s.phase = w.single_token, "prepared"
    w.tick(s)
    w.tick(s)
    assert d.calls == [("random",), ("execute", 27)]


def test_random_pick_remains_pending_through_native_planning_retries(workspace):
    w, v, d, op, s, _ = workspace
    click(workspace, "op_pick")
    s.single_pick = s.busy = True
    s.phase = "retrying_plan"
    for _ in range(10):
        w.tick(s)
    assert w.single_token == 27 and d.calls == [("random",)]
    assert not v.enabled["op_pick"] and not v.enabled["op_auto"]
    assert "until the object is dropped" in v.values["op_message"]
    s.pending_plan, s.phase = 27, "prepared"
    w.tick(s)
    s.pending_plan, s.phase = 0, "retrying_plan"
    for _ in range(10):
        w.tick(s)
    assert d.calls == [("random",), ("execute", 27)]
    assert not v.enabled["op_home"] and not v.enabled["op_open"]
    s.single_pick = s.busy = False
    s.phase = "observing"
    w.tick(s)
    assert v.enabled["op_pick"] and not s.automatic


def test_stop_auto_requests_finish_instead_of_immediate_hold(workspace):
    w, v, d, op, s, _ = workspace
    s.automatic = s.active = True
    click(workspace, "op_finish_auto")
    assert d.calls == [("finish_auto",)] and w.auto_finishing
    assert not v.visible["op_auto"] and v.visible["op_finish_auto"]


def test_counters_are_native_values_and_editor_does_not_reset_them(workspace):
    w, v, d, op, s, _ = workspace
    w.tick(s)
    expected = deepcopy(v.cards)
    assert "42" in v.cards[0][1] and "40" in v.cards[0][1] and "43" in v.cards[0][1]
    assert "2" in v.cards[1][1] and "5" in v.cards[2][1]
    click(workspace, "op_region")
    assert v.cards == expected


def test_fault_disables_operator_motion(workspace):
    from types import SimpleNamespace
    w, v, d, op, s, _ = workspace
    s.controller.feedback = SimpleNamespace(state=5, fault=14)
    w.tick(s)
    assert not v.enabled["op_pick"] and not v.enabled["op_home"] and not v.enabled["op_open"]


def test_cancelled_ik_retries_from_a_fresh_scene(workspace):
    w, v, d, op, s, _ = workspace
    click(workspace, "op_drop")
    previous = w.ik_token
    s.pose_preview_token = previous
    s.pose_preview_valid = False
    s.pose_preview_error = "Scene changed during IK preview"
    w.ik_time = 0
    w.tick(s)
    assert w.ik_token > previous
    assert not v.enabled["op_drop_save"]


def test_save_retry_ignores_the_status_from_before_submission(workspace):
    w, v, d, op, s, _ = workspace
    valid_drop(workspace)
    s.phase, s.error = "error", "Scene changed during validation. Try saving again."
    click(workspace, "op_drop_save")
    assert w.saving == "validate"
    assert d.calls[-1][0] == "pose"


def test_controls_reenable_after_acknowledged_stop(workspace):
    w, v, d, op, s, _ = workspace
    s.phase, s.busy = "stopped", False
    w.tick(s)
    assert v.enabled["op_home"] and v.enabled["op_pick"]
    s.busy = True
    w.tick(s)
    assert not v.enabled["op_home"] and not v.enabled["op_pick"]
