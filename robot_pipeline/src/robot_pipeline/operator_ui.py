# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused operator workspace over the existing native deployment and renderer."""
import json
import time
from copy import deepcopy
from pathlib import Path

from .native_ui import robot_status_text, same_regions


class OperatorWorkspace:
    BUTTONS = ("op_pick", "op_auto", "op_finish_auto", "op_home", "op_open", "op_close",
               "op_region", "op_drop", "op_redraw", "op_region_save", "op_region_cancel",
               "op_current", "op_drop_save", "op_drop_cancel", "op_stop")

    def __init__(self, viewer, deployment, operator, regions):
        self.viewer, self.deployment, self.operator, self.regions = viewer, deployment, operator, regions
        self.editor = None
        self.message = ""
        self.single_token = self.ik_token = self.save_token = 0
        self.ik_pose = self.save_pose = None
        self.ik_time = 0.
        self.saving = None
        self.auto_finishing = False
        viewer.add_ui_checkbox("debug_view", "Debug view", False)
        for section, profile, order in (("Operator actions", "Operator", 0), ("Setup", "Operator", 10),
                                         ("Detection Region", "Region editor", 0),
                                         ("Drop Pose", "Drop editor", 0), ("Safety", "Safety", 1000)):
            viewer.configure_ui_section(section, profile, order, True)
        viewer.add_ui_text("op_status", "", "Starting…", section="Operator actions")
        for key, label, section in (
            ("op_pick", "Pick One Random Object", "Operator actions"),
            ("op_auto", "Start Auto", "Operator actions"),
            ("op_finish_auto", "Stop Auto after this cycle", "Operator actions"),
            ("op_home", "Go Home", "Operator actions"),
            ("op_open", "Open Gripper", "Operator actions"),
            ("op_close", "Close Gripper", "Operator actions"),
            ("op_region", "Detection Region", "Setup"), ("op_drop", "Drop Pose", "Setup"),
            ("op_redraw", "Redraw Region", "Detection Region"),
            ("op_region_save", "Save Region", "Detection Region"),
            ("op_region_cancel", "Cancel", "Detection Region"),
            ("op_current", "Use Current Pose", "Drop Pose"),
            ("op_drop_save", "Save Drop Pose", "Drop Pose"), ("op_drop_cancel", "Cancel", "Drop Pose"),
            ("op_stop", "Stop / Hold", "Safety"),
        ):
            viewer.add_ui_button(key, label, section=section)
        viewer.add_ui_text("op_region_hint", "", "Drag the corners to define where objects can be picked.\nRedraw: click vertices, then Enter to close.", section="Detection Region")
        viewer.add_ui_text("op_drop_hint", "", "Drag an arrow to move the drop pose.\nRed: X · Green: Y · Blue: Z.\nThe ghost is a preview; the robot stays still.", section="Drop Pose")
        viewer.add_ui_checkbox("op_rotate", "Show rotation handles", False, section="Drop Pose")
        viewer.add_ui_text("op_drop_validity", "", "Move the marker to preview reachability.", section="Drop Pose")
        viewer.add_ui_text("op_message", "", "", section="Safety")
        self._layout()

    @property
    def debug(self):
        return bool(self.viewer.ui_checkbox("debug_view"))

    def _layout(self):
        profile = "" if self.debug else {None: "Operator", "region": "Region editor", "drop": "Drop editor"}[self.editor]
        self.viewer.set_ui_profile(profile)
        self.viewer.configure_ui_section("Recording", "Task" if self.debug else "Operator", 20, True)
        self.viewer.set_image_focus(self.editor == "region")
        self.operator.compact_drop = self.editor == "drop"
        self.operator.compact_mode = not self.debug
        self.operator.marker_world_axes = self.editor == "drop"
        self.operator.marker_rotation_enabled = self.editor != "drop" or self.viewer.ui_checkbox("op_rotate")

    def _finish_editor(self):
        self.viewer.cancel_image_region()
        self.viewer.set_ui_checkbox("drop_edit", False)
        self.viewer.set_ui_checkbox("show_pose_target", False)
        self.viewer.clear_pose_marker()
        self.viewer.clear_robot_target()
        if hasattr(self, "saved_image_visibility"):
            self.viewer.set_ui_checkbox("show_2d_image", self.saved_image_visibility)
        self.editor = self.saving = None
        self.save_token = self.ik_token = 0
        self.ik_pose = self.save_pose = None
        self._layout()

    def _cancel(self):
        if self.editor == "region":
            self.regions.cancel_edit()
        elif self.editor == "drop":
            self.operator.drop = self.original_drop
            self.operator.plan_kind = None
        self._finish_editor()

    @staticmethod
    def idle(status):
        feedback = status.controller.feedback
        controller_ok = not status.controller.error and (feedback is None or (feedback.state == 1 and not feedback.fault))
        return (controller_ok and status.ready and not status.active and not status.automatic and
                not status.planning_active and not getattr(status, "busy", False))

    def tick(self, status, prior_action=None):
        v, d, op = self.viewer, self.deployment, self.operator
        clicked = {key: v.consume_ui_button(key) for key in self.BUTTONS}
        submitted = False
        # Stop has priority over every simultaneous click and pending callback.
        if clicked["op_stop"] or prior_action in ("stop", "reset_fault", "operator_stop"):
            if clicked["op_stop"] or prior_action == "operator_stop":
                d.stop()
            self.single_token = self.save_token = self.ik_token = 0
            self.auto_finishing = False
            op.plan_token, op.plan_kind = 0, None
            op.pending_perception = None
            if self.editor:
                self._cancel()
            self.message = "Hold requested."
            return "stop"
        self._layout()
        if not self.debug and self.editor != "drop":
            v.clear_pose_marker()
        idle = self.idle(status) and op.restored and op.pending_perception is None
        if clicked["op_region"] and idle:
            self.editor = "region"
            self.saved_image_visibility = v.ui_checkbox("show_2d_image")
            v.set_ui_checkbox("show_2d_image", True)
            self.regions.begin_edit()
            v.set_image_regions_visible(True)
            self.message = ""
            self._layout()
        elif clicked["op_drop"] and idle:
            self.editor = "drop"
            self.saved_image_visibility = v.ui_checkbox("show_2d_image")
            v.set_ui_checkbox("show_2d_image", False)
            self.original_drop = tuple(status.drop_pose)
            op.drop = self.original_drop
            op.plan_kind = None
            v.set_ui_checkbox("drop_edit", True)
            v.set_ui_checkbox("op_rotate", False)
            self.message = ""
            self._layout()
        elif clicked["op_region_cancel"] and self.editor == "region" and not self.saving:
            self._cancel()
        elif clicked["op_drop_cancel"] and self.editor == "drop" and not self.saving:
            self._cancel()
        elif clicked["op_redraw"] and self.editor == "region" and not self.saving:
            v.begin_image_region("objects_region")
            v.set_ui_checkbox("restrict_region", True)
        elif clicked["op_region_save"] and self.editor == "region" and idle:
            if self.regions.drawing:
                raise ValueError("Finish the polygon with Enter before saving.")
            self.region_candidate = deepcopy(self.regions.rows)
            self.region_candidate[self.regions.camera][0] = 1.
            settings = op.controls.perception()
            d.set_perception(self.region_candidate, settings)
            op.pending_perception = (self.region_candidate, settings)
            self.saving = "region"
            submitted = True
            self.message = "Saving region…"
        elif clicked["op_current"] and self.editor == "drop" and idle:
            op.drop = tuple(status.tool_pose)
            self.ik_pose = None
        elif clicked["op_drop_save"] and self.editor == "drop" and idle and not self.saving:
            self.save_pose = tuple(op.drop)
            self.save_token = d.prepare_pose(self.save_pose, True)
            op.plan_token, op.plan_kind = self.save_token, "drop"
            self.saving = "validate"
            submitted = True
            self.message = "Validating drop pose…"
            v.clear_pose_marker()
        elif clicked["op_pick"] and idle and not self.editor:
            self.single_token = d.prepare_random_pick()
            submitted = True
            op.plan_token, op.plan_kind = self.single_token, "pick"
            self.message = "Preparing one random object…"
        elif clicked["op_auto"] and idle and not self.editor:
            d.start_auto()
            self.auto_finishing = False
            self.message = ""
        elif clicked["op_finish_auto"] and status.automatic and not self.auto_finishing:
            d.finish_auto()
            self.auto_finishing = True
            self.message = "Finishing this cycle, then returning home."
        elif clicked["op_home"] and idle:
            d.go_home()
            self.message = ""
        elif clicked["op_open"] and idle:
            d.set_gripper(False)
        elif clicked["op_close"] and idle:
            d.set_gripper(True)

        # This status snapshot predates commands submitted above. Never mistake
        # an earlier failure or an unchanged value for the new acknowledgement.
        if submitted:
            v.set_ui_text("op_message", self.message)
            return "operator"

        if self.single_token and status.pending_plan == self.single_token and not status.planning_active:
            token, self.single_token = self.single_token, 0
            d.execute(token)
            self.message = ""
            return "execute_one"
        if self.single_token and status.phase == "error" and status.error and not status.planning_active and not getattr(status, "busy", False):
            self.single_token = 0
            self.message = status.error
        if self.saving == "region" and status.ready and same_regions(self.region_candidate, status.detection_regions):
            self.regions.commit_edit(self.region_candidate)
            self._finish_editor()
            self.message = "Detection region saved."
        elif self.saving == "region" and status.error and status.phase == "error":
            self.saving = None
            op.pending_perception = None
            self.message = "Could not apply the region. " + status.error
        elif self.saving == "validate":
            v.clear_pose_marker()
            if status.pending_plan == self.save_token and not status.planning_active:
                # Only this exact, unchanged candidate may be committed.
                if tuple(op.drop) != self.save_pose:
                    self.saving = None
                    self.message = "Pose changed. Save again to validate it."
                else:
                    d.set_drop_pose(self.save_pose)
                    self.saving = "drop"
                    self.message = "Saving drop pose…"
            elif status.phase == "error" and status.error and not status.planning_active and not getattr(status, "busy", False):
                self.saving = None
                self.message = status.error if "Scene changed" in status.error else "Cannot plan safely to this pose. Move the marker and try again."
        elif self.saving == "drop" and tuple(status.drop_pose) == self.save_pose and status.phase == "observing" and self._drop_persisted(status):
            self._finish_editor()
            self.message = "Drop pose saved."
        elif self.saving == "drop" and status.error:
            self.saving = None
            self.message = "Could not save the drop pose. " + status.error

        # One asynchronous native IK request at a time, coalesced while dragging.
        pose = tuple(op.drop)
        pending_ik = self.ik_token and status.pose_preview_token != self.ik_token
        if (self.ik_token and status.pose_preview_token == self.ik_token and
                not status.pose_preview_valid and "Scene changed" in status.pose_preview_error):
            self.ik_pose = None
        if pending_ik and status.phase == "error" and not status.planning_active:
            self.ik_token = 0
            pending_ik = False
            self.message = status.error
        if self.editor == "drop" and not self.saving and idle and not pending_ik and pose != self.ik_pose and time.monotonic() - self.ik_time > .12:
            self.ik_token = d.preview_pose(pose)
            self.ik_pose, self.ik_time = pose, time.monotonic()
        if self.editor == "drop":
            current = status.pose_preview_token == self.ik_token and self.ik_pose == pose and bool(self.ik_token)
            text = "Valid pose" if current and status.pose_preview_valid else "Unreachable or in collision" if current else "Checking reachability…"
            v.set_ui_text("op_drop_validity", text)
        v.set_ui_text("op_status", robot_status_text(status, op.plan_kind))
        v.set_ui_text("op_message", status.error or
                      ("Retrying until the object is dropped. Stop / Hold cancels."
                       if getattr(status, "single_pick", False) else self.message))
        v.set_ui_enabled("debug_view", self.editor is None)
        for key in ("op_pick", "op_auto", "op_home", "op_open", "op_close", "op_region", "op_drop"):
            v.set_ui_enabled(key, idle and self.editor is None and not self.single_token)
        v.set_ui_enabled("op_finish_auto", status.automatic and not self.auto_finishing)
        v.set_ui_visible("op_auto", not status.automatic)
        v.set_ui_visible("op_finish_auto", status.automatic)
        for key in ("op_current", "op_rotate", "op_drop_cancel", "op_region_cancel", "op_redraw"):
            v.set_ui_enabled(key, not self.saving)
        v.set_ui_enabled("op_region_save", idle and not self.saving and not self.regions.drawing)
        v.set_ui_enabled("op_drop_save", idle and not self.saving and status.pose_preview_token == self.ik_token and status.pose_preview_valid and self.ik_pose == pose)
        v.set_activity_cards([
            ("SceneFields", f"Perception {status.perception_calls:,}\nMap {status.mapping_calls:,} · ESDF {status.esdf_calls:,}"),
            ("GraspGenX", f"{status.grasp_calls:,} grasp generations"),
            ("cuRobo", f"{status.planning_calls:,} plans · {status.ik_calls:,} IK previews"),
        ])
        return "operator" if any(clicked.values()) else None

    def render(self, status):
        self.viewer.set_world_bounds_visible(self.debug and self.viewer.ui_checkbox("mapping_bounds"))
        if not self.debug:
            self.viewer.clear_robot_spheres()
        if self.editor == "drop" and self.ik_token and status.pose_preview_token == self.ik_token and status.pose_preview_valid and self.ik_pose == tuple(self.operator.drop):
            import numpy as np
            joints = tuple(status.pose_preview_joints)
            if joints != getattr(self, "rendered_ghost", None):
                self.viewer.set_robot_target_joint_state(np.asarray(joints, dtype=np.float32))
                self.rendered_ghost = joints
        else:
            self.viewer.clear_robot_target()
            self.rendered_ghost = None

    def _drop_persisted(self, status):
        from .paths import STATE_ROOT
        paths = (STATE_ROOT / "robot/operator_drop_pose.json", Path(status.run_record).parent / "operator_drop_pose.json")
        for path in paths:
            try:
                payload = json.loads(path.read_text())
                if tuple(payload["robot_from_tool"]) == self.save_pose:
                    return True
            except (OSError, ValueError, KeyError):
                continue
        return False
