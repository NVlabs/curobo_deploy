# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator controls and rendering for the native deployment owner.

This module reads immutable display leases and sends explicit native requests.
Perception, collision checking, retiming, attachment and robot commands stay in C++.
"""
import json
import math
import time
from pathlib import Path

from .raw_stereo_video import RECORDING_RATES

PERCEPTION_FIELDS = {
    "object_score_threshold": "object_score",
    "robot_score_threshold": "robot_score",
    "object_mask_threshold": "object_mask",
    "robot_mask_threshold": "robot_mask",
    "robot_mask_dilation_px": "robot_dilation", "mapping_decay_factor": "decay",
    "mapping_minimum_tsdf_weight": "minimum_weight", "tracker_memory_frames": "tracker_memory",
    "tracker_selected_memory_frames": "selected_tracker_memory", "tracker_center_gate": "tracker_center_distance",
    "tracker_reacquire_gate": "tracker_reacquire_distance", "tracker_feature_similarity": "tracker_similarity",
}
PLANNING_FIELDS = {
    "motion_grasp_candidates": "candidates",
    "motion_approach_offset": "approach_offset", "motion_lift_offset": "lift_offset",
    "grasp_score": "grasp_score",
    "selection_radius": "selection_radius", "task_min_attachment_points": "minimum_attachment_points",
    "minimum_points_in_volume": "minimum_points_in_volume",
}
SAVED_KEYS = {

    "tracker_selected_memory_frames": "selected_tracker_memory_frames", "tracker_center_gate": "tracker_center_distance",
    "tracker_reacquire_gate": "tracker_reacquire_distance", "selection_radius": "instance_selection_radius",
    "num_grasps": "visible_grasps", "grasp_score": "grasp_score_threshold", "motion_grasp_candidates": "motion_candidates",
    "motion_refine_phases": "motion_double_pass", "task_min_attachment_points": "task_minimum_grasp_points",
    "task_show_preview": "task_preview", "point_cloud_visible": "show_point_cloud", "arm": "task_speed_scale",
    "insertion": "task_grasp_insertion_scale",
}
# Recording, acquisition pause and automatic operation always start explicitly.
TRANSIENT_KEYS = {"task_auto", "task_stereo_record", "raw_stereo_record", "record_data", "record_viewer",
                  "run", "drop_edit", "show_pose_target"}
IDENTITY = (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.)


def same_settings(a, b, fields):
    return all(abs(getattr(a, field) - getattr(b, field)) < 1.e-6 for field in fields.values())


def same_regions(a, b):
    return len(a) == len(b) and all(len(x) == len(y) and all(abs(u - v) < 1.e-6 for u, v in zip(x, y))
                                   for x, y in zip(a, b))


class NativeViewControls:
    def __init__(self, viewer, status, assets=None):
        from .viewer_settings import SETTINGS_PATH
        self.viewer, self.shape, self.status = viewer, status.esdf_shape, status
        self.path, self.assets = SETTINGS_PATH, assets or {}
        self.saved = json.loads(self.path.read_text()).get("values", {}) if self.path.exists() else {}
        for key in ("foundation", "grasp_denoiser", "hq_held", "hq_depth_only", "hq_depth_model",
                    "task_hq_held", "task_hq_only", "task_hq_model", "motion_refine_phases", "motion_double_pass"):
            self.saved.pop(key, None)
        self.kinds = {}
        self.last_view = None
        self.last_save = 0.
        viewer.set_ui_defaults({k: v for k, v in self.saved.items() if k.startswith("@camera_")})
        sections = (("Operate", "Operate", 0), ("GraspGenX", "Operate", 10), ("Motion", "Operate", 20),
                    ("Drop pose setup", "Task", -10), ("Task", "Task", 0), ("Recording", "Task", 20),
                    ("Detections", "Detect", 100), ("Masks", "Detect", 110), ("Tracking", "Detect", 130), ("View", "View", 200), ("Robot", "View", 210),
                    ("Point cloud", "View", 220), ("Map", "View", 300), ("ESDF", "View", 310))
        for section, tab, order in sections:
            viewer.configure_ui_section(section, tab, order, True)
        for label, prefix in (("Object", "object"), ("Robot", "robot"), ):
            self.slider(prefix + "_score_threshold", label + " detection score", 0., 1., .01,
                        getattr(status.perception, prefix + "_score"), "Detections")
            self.slider(prefix + "_mask_threshold", label + " mask probability", 0., 1., .01,
                        getattr(status.perception, prefix + "_mask"), "Masks")
        self.slider("robot_mask_dilation_px", "Robot mask dilation (px)", 0, 16, 1, status.perception.robot_dilation, "Detections", integer=True)
        self.check("suppress_robot_overlap_objects", "Suppress objects overlapping robot", True, "Detections")
        self.slider("max_object_robot_overlap", "Maximum robot overlap", 0., 1., .01, .3, "Detections")
        self.check("show_masks", "Show detection masks", True, "Masks")
        self.slider("mask_alpha", "RGB mask / box opacity", 0., 1., .01, .5, "Masks")
        for key, label, lo, hi, step, default, integer in (
                ("tracker_memory_frames", "Track memory (frames)", 0, 300, 1, status.perception.tracker_memory, True),
                ("tracker_selected_memory_frames", "Selected track memory (frames)", 0, 1800, 5, status.perception.selected_tracker_memory, True),
                ("tracker_center_gate", "Center match gate (m)", .01, .40, .01, status.perception.tracker_center_distance, False),
                ("tracker_reacquire_gate", "Maximum reacquisition gate (m)", .05, 1.5, .05, status.perception.tracker_reacquire_distance, False),
                ("tracker_feature_similarity", "Feature similarity", .5, .99, .01, status.perception.tracker_similarity, False)):
            self.slider(key, label, lo, hi, step, default, "Tracking", integer=integer)
        for key, label, default in (("run", "Run perception", True), ("show_2d_image", "Show RGB image", True),
                                    ("draw_2d_boxes", "Draw 2D boxes", True), ("draw_3d_boxes", "Draw 3D boxes", True),
                                    ("show_3d_labels", "Show 3D labels", True), ("show_objects", "Show objects", True),
                                    ("show_robot", "Show robot mask", True),
                                     ("semantic_view", "Semantic point colors", False),
                                    ("color_by_camera", "Color points by camera", False), ("show_selected_track_only", "Show selected object only", False)):
            self.check(key, label, default, "View")
        for camera in range(status.camera_count):
            self.check(f"camera{camera}_visible", f"Camera {camera + 1} point cloud", True, "View")
        self.check("point_cloud_visible", "Show point clouds", False, "Point cloud")
        self.slider("point_stride", "Point stride", 1, 8, 1, 2, "Point cloud", integer=True)
        self.slider("point_size", "Point size", 1., 12., .25, 2., "Point cloud")
        self.slider("depth_min", "Minimum depth (m)", .1, 4., .05, .1, "Point cloud")
        self.slider("depth_max", "Maximum depth (m)", 1., 20., .1, 4., "Point cloud")
        self.check("show_robot_mesh", "Show robot model", True, "Robot")
        self.check("show_robot_spheres", "Show robot collision spheres", False, "Robot")
        for key, label, default in (("mapping_enabled", "Integrate live map", True), ("mapping_visible", "Show TSDF map", True),
                                    ("mapping_bounds", "Show TSDF bounds", True)):
            self.check(key, label, default, "Map")
        self.combo("mapping_display_mode", "TSDF colors", ["RGB", "Semantic class", "Class probability", "Uncertainty", "Instances", "Instances + RGB"], status.view.mode, "Map")
        self.combo("mapping_probability_class", "Probability class", ["Environment", "Robot", "Object"], status.view.probability_class, "Map")
        self.slider("mapping_decay_factor", "TSDF decay factor", .01, 1., .001, status.perception.decay, "Map")
        self.slider("mapping_minimum_tsdf_weight", "Minimum TSDF weight", .01, 5., .01, status.perception.minimum_weight, "Map")
        self.button("mapping_reset", "Reset map while idle", "Map")
        self.check("esdf_visible", "Show ESDF slice", False, "ESDF")
        self.combo("esdf_axis", "Slice axis", ["X", "Y", "Z"], status.view.slice_axis, "ESDF")
        self.slider("esdf_position", "Slice position (%)", 0, 100, 1, 50, "ESDF", integer=True)
        self.slider("esdf_distance_range", "Distance color range (m)", .03, .5, .01, status.view.slice_range, "ESDF")
        viewer.add_ui_text("esdf_help", "", "Drag the slice marker; red occupied, yellow surface, blue free.", section="ESDF")
        viewer.add_ui_text("grasp_model", "Grasp model", "DDPM (20 steps)", section="GraspGenX")
        self.slider("selection_radius", "Selection radius (m)", .005, .5, .005, status.planning.selection_radius, "GraspGenX")
        self.slider("num_grasps", "Visible grasps", 1, 50, 1, 10, "GraspGenX", integer=True)
        self.slider("grasp_score", "Minimum grasp score", -1., 1., .01, status.planning.grasp_score, "GraspGenX")
        self.slider("minimum_points_in_volume", "Minimum object points in grasp volume", 0, 3500, 1,
                    status.planning.minimum_points_in_volume, "GraspGenX", integer=True)
        self.check("show_gripper_mesh", "Show grasp poses", False, "GraspGenX")
        self.button("regenerate_grasps", "Regenerate selected object grasps and plan", "GraspGenX")
        self.button("clear_selection", "Clear selection", "GraspGenX")
        self.slider("motion_grasp_candidates", "Grasp candidates", 1, 100, 1, status.planning.candidates, "Motion", integer=True)
        self.slider("motion_approach_offset", "Approach offset (m)", -.30, -.03, .005, status.planning.approach_offset, "Motion")
        self.slider("motion_lift_offset", "Lift offset (m)", -.30, -.03, .005, status.planning.lift_offset, "Motion")
        self.check("show_motion_trajectory", "Show trajectory", True, "Motion")
        self.check("show_pose_target", "Show 6-DoF target", False, "Motion")
        for key, label in (("plan_pose_target", "Plan to pose target"),
                           ("plan_best_grasp", "Plan best reachable grasp"), ("plan_home", "Plan home"),
                           ("play_motion_plan", "Play plan preview"), ("release_payload", "Clear attached spheres"),
                           ("reset_pose_target", "Reset pose target"), ("clear_motion_plan", "Clear plan")):
            self.button(key, label, "Motion")
        self.check("task_auto", "Automatic mode", False, "Task")
        self.check("task_show_preview", "Show task trajectory preview", True, "Task")
        self.slider("arm", "Arm speed", .05, 1., .01, status.speeds.arm, "Task")
        self.slider("insertion", "Insertion / lift multiplier", .05, 1., .01, status.speeds.grasp_insertion, "Task")
        self.slider("task_min_attachment_points", "Minimum attachment points", 1, 200, 1, status.planning.minimum_attachment_points, "Task", integer=True)
        for key, label in (("task_start", "Start"), ("task_abort", "Abort / hold"), ("stop", "Stop"),
                           ("home", "Go home"), ("task_clear_spheres", "Clear attached spheres"),
                           ("task_reset_fault", "Reset protective stop (hold only)"), ("task_open_gripper", "Open gripper"), ("task_close_gripper", "Close gripper")):
            self.button(key, label, "Task")
        self.check("drop_edit", "Edit / show drop pose", False, "Drop pose setup")
        viewer.add_ui_text("task_active_speed", "Execution speed", f"{status.speeds.arm:.2f}x", section="Task")
        for key, label in (("drop_current", "Use current gripper pose"), ("drop_plan", "Plan drop pose"),
                           ("drop_send", "Send previewed drop move"), ("drop_save", "Save drop pose")):
            self.button(key, label, "Drop pose setup")
        self.slider("drop_preview", "Preview time (%)", 0., 100., .1, 100., "Drop pose setup")
        viewer.add_ui_text("drop_status", "Drop pose", "Saved native drop pose", section="Drop pose setup")
        self.check("record_data", "Record data", False, "Recording")
        self.combo("raw_stereo_rate", "Data frame rate",
                   [f"{fps} fps" for fps in RECORDING_RATES], 1, "Recording")
        viewer.add_ui_text("raw_stereo_status", "Data", "Off", section="Recording")
        self.check("record_viewer", "Record viewer", False, "Recording")
        viewer.add_ui_text("task_video_status", "Viewer", "Off", section="Recording")
        self.button("capture_stereo", "Capture data snapshot", "Map")
        viewer.add_ui_text("stereo_status", "Last data snapshot", "Off", section="Map")
        for key, label, value in (("status", "Deployment", "Starting"), ("latency", "RGB -> planning ESDF", "Waiting"),
                                  ("objects", "Available object IDs", ""), ("selected_object", "Selected object", "None"),
                                  ("selection_help", "", "Click an object to prepare; Execute starts motion.")):
            viewer.add_ui_text(key, label, value, section="Operate")
        self.slider("object", "Object ID", 0, 100000, 1, 0, "Operate", integer=True)
        self.button("prepare", "Prepare selected object", "Operate")
        self.button("execute", "Execute prepared plan", "Operate")
        origin, size = status.volume_origin, status.volume_dimensions
        viewer.set_world_bounds(tuple(o - d / 2 for o, d in zip(origin, size)), tuple(o + d / 2 for o, d in zip(origin, size)))

    def value(self, key, default, saved_key=None):
        if key in TRANSIENT_KEYS:
            return default
        saved_key = saved_key or SAVED_KEYS.get(key)
        value = self.saved.get(key, self.saved.get(saved_key, default))
        return value if isinstance(value, (bool, int, float)) and math.isfinite(value) else default

    def slider(self, key, label, lo, hi, step, default, section, integer=False, saved_key=None):
        value = min(hi, max(lo, self.value(key, default, saved_key)))
        self.kinds[key] = "int" if integer else "float"
        add = self.viewer.add_ui_slider_int if integer else self.viewer.add_ui_slider_float
        add(key, label, lo, hi, step, int(value) if integer else float(value), section=section)

    def check(self, key, label, default, section):
        self.kinds[key] = "bool"
        self.viewer.add_ui_checkbox(key, label, bool(self.value(key, default)), section=section)

    def combo(self, key, label, options, default, section):
        self.kinds[key] = "combo"
        self.viewer.add_ui_combo(key, label, options, min(len(options) - 1, max(0, int(self.value(key, default)))), section=section)

    def button(self, key, label, section):
        self.viewer.add_ui_button(key, label, section=section)

    def read(self, key):
        return {"bool": self.viewer.ui_checkbox, "int": self.viewer.ui_int,
                "float": self.viewer.ui_float, "combo": self.viewer.ui_combo}[self.kinds[key]](key)

    def settings(self, kind, fields):
        result = kind()
        for key, field in fields.items():
            setattr(result, field, self.read(key))
        return result

    def perception(self):
        from ._deployment import PerceptionSettings
        return self.settings(PerceptionSettings, PERCEPTION_FIELDS)

    def planning(self):
        from ._deployment import PlanningSettings
        result = self.settings(PlanningSettings, PLANNING_FIELDS)
        result.denoiser = 0
        return result

    def update_view(self, deployment):
        from ._deployment import ViewSettings
        v = self.viewer
        settings = ViewSettings()
        for field, key in (("mode", "mapping_display_mode"), ("probability_class", "mapping_probability_class"),
                           ("integrate", "mapping_enabled"), ("slice_axis", "esdf_axis"), ("slice_range", "esdf_distance_range"),
                           ("run", "run"), ("show_objects", "show_objects"),
                           ("show_robot", "show_robot"), ):
            setattr(settings, field, self.read(key))

        settings.slice_index = round(v.ui_int("esdf_position") * (self.shape[settings.slice_axis] - 1) / 100)
        values = tuple(getattr(settings, k) for k in ("mode", "probability_class", "integrate", "slice_axis", "slice_index", "slice_range", "run", "show_objects",  "show_robot", ))
        if values != self.last_view:
            deployment.set_view(settings)
            self.last_view = values
        v.set_mask_alpha(v.ui_float("mask_alpha"))
        v.set_world_bounds_visible(v.ui_checkbox("mapping_bounds"))

    def save(self, status, *, force=False, writer=None):
        if not force and time.monotonic() - self.last_save < 1.:
            return
        self.last_save = time.monotonic()
        saved = {k: v for k, v in self.saved.items() if k not in TRANSIENT_KEYS and
                 (k in self.kinds or k.startswith("@camera_"))}
        saved.update({k: self.read(k) for k in self.kinds if k not in TRANSIENT_KEYS})
        # Persist native acknowledgements for controls which alter planning or mapping.
        for fields, applied in ((PERCEPTION_FIELDS, status.perception), (PLANNING_FIELDS, status.planning)):
            saved.update({key: getattr(applied, field) for key, field in fields.items() if key not in TRANSIENT_KEYS})
        saved.update(arm=status.speeds.arm, insertion=status.speeds.grasp_insertion)
        saved.update({old: saved[key] for key, old in SAVED_KEYS.items() if key in saved})
        saved.update({k: v for k, v in self.viewer.ui_values().items() if k.startswith("@camera_") or k == "show_region"})
        if saved != self.saved:
            content = json.dumps({"values": saved}, indent=2, allow_nan=False) + "\n"
            if writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_suffix(".native.tmp")
                temporary.write_text(content)
                temporary.replace(self.path)
            else:
                writer(self.path, content)
            self.saved = saved


class NativeOperatorControls:
    STOP_BUTTONS = ("stop", "task_abort")
    BUTTONS = ("task_reset_fault", "mapping_reset", "prepare", "execute",
               "task_start", "home", "plan_home", "plan_pose_target", "plan_best_grasp", "regenerate_grasps",
               "clear_selection", "clear_motion_plan", "release_payload", "task_clear_spheres", "task_open_gripper",
               "task_close_gripper", "capture_stereo", "drop_current", "drop_plan", "drop_send",
               "drop_save", "reset_pose_target", "play_motion_plan")

    def __init__(self, viewer, deployment, controls, regions, status):
        self.viewer, self.deployment, self.controls, self.regions = viewer, deployment, controls, regions
        self.pose = tuple(status.tool_pose)
        self.pose_initialized = status.ready
        self.drop = tuple(status.drop_pose)
        self.pending_perception = None
        self.plan_token = 0
        self.plan_kind = None
        self.video = None
        self.finished_videos = []
        self.video_message = "Off"
        self.raw_stereo = None
        self.finished_stereo = []
        self.raw_stereo_message = "Off"
        self.task_recording_enabled = False
        self.play_requested = False
        self.restore_stage = "perception"
        self.live_values = None
        self.live_changed = 0.
        self.live_pending = None

    @property
    def restored(self):
        return self.restore_stage is None

    def restore_settings(self, status, rows):
        """Restore acknowledged configuration in order; never start a robot action."""
        if self.restored:
            return True
        if not status.ready or status.active or status.phase != "observing" or self.pending_perception:
            return False
        if self.restore_stage == "perception":
            if self.regions.drawing:
                return False
            settings = self.controls.perception()
            self.deployment.set_perception(rows, settings)
            self.pending_perception = ([list(row) for row in rows], settings)
            self.restore_stage = "planning"
            return False
        if self.restore_stage == "planning":
            settings = self.controls.planning()
            if not same_settings(settings, status.planning, PLANNING_FIELDS):
                self.deployment.set_planning(settings)
                self.restore_stage = "planning_ack"
                return False
            self.restore_stage = "planning_ack"
        if not same_settings(self.controls.planning(), status.planning, PLANNING_FIELDS):
            return False
        from ._deployment import ExecutionSpeeds
        speeds = ExecutionSpeeds()
        speeds.arm = self.viewer.ui_float("arm")
        speeds.grasp_insertion = self.viewer.ui_float("insertion")
        if abs(speeds.arm - status.speeds.arm) > 1.e-6 or abs(speeds.grasp_insertion - status.speeds.grasp_insertion) > 1.e-6:
            self.deployment.set_speeds(speeds)
            self.restore_stage = "speeds_ack"
            return False
        self.restore_stage = None
        return True

    def apply_live_edits(self, status, rows):
        """Coalesce slider/polygon edits; commit one group at an idle boundary."""
        perception, planning = self.controls.perception(), self.controls.planning()
        from ._deployment import ExecutionSpeeds
        speeds = ExecutionSpeeds()
        speeds.arm, speeds.grasp_insertion = self.viewer.ui_float("arm"), self.viewer.ui_float("insertion")
        values = lambda obj, fields: tuple(getattr(obj, f) for f in fields.values())
        speed_values = lambda obj: (obj.arm, obj.grasp_insertion)
        regions = tuple(tuple(row) for row in rows)
        desired = (values(perception, PERCEPTION_FIELDS), values(planning, PLANNING_FIELDS), speed_values(speeds), regions)
        actual = (values(status.perception, PERCEPTION_FIELDS), values(status.planning, PLANNING_FIELDS),
                  speed_values(status.speeds), tuple(tuple(row) for row in status.detection_regions))
        now = time.monotonic()
        if desired != self.live_values:
            self.live_values, self.live_changed = desired, now
        if self.live_pending is not None:
            index, target = self.live_pending
            acknowledged = (not self.pending_perception if index == 0 else
                            same_settings(target, status.planning, PLANNING_FIELDS) if index == 1 else
                            all(abs(a-b) <= 1.e-6 for a, b in zip(speed_values(target), actual[2])))
            if not acknowledged:
                return True
            self.live_pending = None
        changed = (not same_settings(perception, status.perception, PERCEPTION_FIELDS) or
                   not same_settings(planning, status.planning, PLANNING_FIELDS) or
                   any(abs(a-b) > 1.e-6 for a, b in zip(desired[2], actual[2])) or not same_regions(rows, status.detection_regions))
        if not changed:
            return False
        if (not self.restored or not status.ready or status.active or getattr(status, "single_pick", False) or
                getattr(status, "planning_active", False) or self.pending_perception or self.regions.drawing or
                status.phase not in ("observing", "prepared", "stopped", "aborted", "idle", "error", "auto_retry", "executing") or
                getattr(status.controller, "pending", 0) or status.controller.error or
                getattr(status.controller, "payload_mass_kg", 0) > 0 or now - self.live_changed < .15):
            return True
        try:
            if not same_settings(perception, status.perception, PERCEPTION_FIELDS) or not same_regions(rows, status.detection_regions):
                self.deployment.set_perception(rows, perception)
                self.pending_perception = ([list(row) for row in rows], perception)
                self.live_pending = (0, perception)
            elif not same_settings(planning, status.planning, PLANNING_FIELDS):
                self.deployment.set_planning(planning)
                self.live_pending = (1, planning)
            else:
                self.deployment.set_speeds(speeds)
                self.live_pending = (2, speeds)
        except RuntimeError as error:
            # Status may precede a new automatic planning admission by a frame.
            if str(error) not in ("Deployment must be idle", "Fresh acknowledged fault-free Holding required"):
                raise
            return True
        self.plan_token, self.plan_kind, self.play_requested = 0, None, False
        self.viewer.clear_robot_trajectory()
        return True

    def tick(self, status, rows):
        v, d = self.viewer, self.deployment
        # Consume every button once: Stop discards simultaneous commands.
        clicked = {key: v.consume_ui_button(key) for key in self.STOP_BUTTONS + self.BUTTONS}
        if any(clicked[key] for key in self.STOP_BUTTONS):
            d.stop()
            self.pending_perception = None
            self.live_pending = None
            self.plan_token, self.plan_kind, self.play_requested = 0, None, False
            v.clear_robot_trajectory()
            return "stop"
        if clicked["task_reset_fault"]:
            self.pending_perception = None
            self.live_pending = None
            self.plan_token, self.plan_kind, self.play_requested = 0, None, False
            v.clear_robot_trajectory()
            v.set_ui_checkbox("task_auto", False)
            d.reset_fault()
            return "reset_fault"
        self.markers(status)
        action = next((key for key in self.BUTTONS if clicked[key]), None)
        if action == "mapping_reset":
            if self.regions.drawing:
                raise ValueError("Finish or cancel the detection polygon before resetting the map")
            settings = self.controls.perception()
            d.set_perception(rows, settings)
            self.pending_perception = ([list(row) for row in rows], settings)
            self.plan_kind = None
        elif action in ("prepare", "plan_best_grasp", "regenerate_grasps"):
            self.prepare_pick(v.ui_int("object"), status)
        elif action == "execute":
            self.require_current_target(status)
            d.execute(status.pending_plan)
        elif action == "task_start":
            if v.ui_checkbox("task_auto"):
                self.require_applied(status)
                d.start_auto()
            else:
                if not status.pending_plan:
                    raise ValueError("Prepare a plan before starting a manual task")
                self.require_current_target(status)
                d.execute(status.pending_plan)
        elif action == "home":
            d.go_home()
        elif action == "plan_home":
            self.plan_token, self.plan_kind = d.prepare_home(), "home"
        elif action == "plan_pose_target":
            self.plan_token, self.plan_kind = d.prepare_pose(self.pose), "pose"
        elif action in ("clear_selection", "clear_motion_plan"):
            d.clear_plan()
            self.plan_kind = None
            v.clear_robot_trajectory()
            if action == "clear_selection":
                v.clear_selected()
                v.set_ui_text("selected_object", "None")
        elif action in ("release_payload", "task_clear_spheres"):
            d.clear_attachment()
        elif action in ("task_open_gripper", "task_close_gripper"):
            d.set_gripper(action == "task_close_gripper")
        elif action == "capture_stereo":
            d.capture_stereo()
        elif action == "drop_current":
            if not status.ready or status.active:
                raise ValueError("Use current pose while the deployment is idle and ready")
            self.drop = tuple(status.tool_pose)
            v.set_ui_checkbox("drop_edit", True)
        elif action == "drop_plan":
            self.plan_token, self.plan_kind = d.prepare_pose(self.drop, True), "drop"
        elif action == "drop_send":
            if self.plan_kind != "drop" or not self.plan_token or self.plan_token != status.pending_plan:
                raise ValueError("Plan the edited drop pose before sending its move")
            d.execute(self.plan_token)
        elif action == "drop_save":
            d.set_drop_pose(self.drop)
        elif action == "reset_pose_target":
            self.pose = tuple(status.tool_pose)
            v.set_ui_checkbox("show_pose_target", True)
        elif action == "play_motion_plan":
            if not status.pending_plan:
                raise ValueError("Prepare a plan before playing its preview")
            self.play_requested = True
        return action

    def require_applied(self, status):
        if not same_settings(self.controls.planning(), status.planning, PLANNING_FIELDS):
            raise ValueError("Wait for the edited grasp and motion settings to finish updating")

    def require_current_target(self, status):
        if status.pending_plan == self.plan_token and self.plan_token and self.plan_kind is None:
            raise ValueError("Target changed; prepare a new plan before execution")

    def prepare_pick(self, object_id, status):
        self.require_applied(status)
        self.plan_token, self.plan_kind = self.deployment.prepare_pick(object_id), "pick"
        self.viewer.set_ui_int("object", object_id)
        self.viewer.set_ui_text("selected_object", str(object_id))

    def acknowledge(self, status):
        if not self.pending_perception or not status.ready:
            return
        rows, settings = self.pending_perception
        actual = status.detection_regions
        if (same_settings(settings, status.perception, PERCEPTION_FIELDS) and
                same_regions(rows, actual)):
            self.regions.save(actual)
            self.pending_perception = None

    def markers(self, status):
        v = self.viewer
        if status.ready and not self.pose_initialized:
            self.pose = tuple(status.tool_pose)
            self.pose_initialized = True
        edited = v.poll_pose_marker()
        if edited:
            previous_kind = self.plan_kind
            if v.ui_checkbox("drop_edit"):
                self.drop = tuple(edited)
                # Moving the marker makes any earlier drop preview unsuitable for Send.
                self.plan_kind = None
            else:
                self.pose = tuple(edited)
                if self.plan_kind == "pose":
                    self.plan_kind = None
            if previous_kind in ("pose", "drop") and status.pending_plan and not status.active:
                self.deployment.clear_plan()
        if status.active or not status.ready:
            v.clear_pose_marker()
        elif v.ui_checkbox("drop_edit"):
            v.set_pose_marker(self.drop, size=.16, translation_step=.005, rotation_step_degrees=2.,
                              world_axes=getattr(self, "marker_world_axes", False),
                              rotation_enabled=getattr(self, "marker_rotation_enabled", True))
        elif v.ui_checkbox("show_pose_target"):
            v.set_pose_marker(self.pose, size=.16, translation_step=.005, rotation_step_degrees=2.)
        else:
            v.clear_pose_marker()
        v.set_ui_text("drop_status", "Editing candidate; Save commits it" if v.ui_checkbox("drop_edit") else "Saved native drop pose")
        if v.ui_checkbox("esdf_visible"):
            axis = v.ui_combo("esdf_axis")
            low = status.volume_origin[axis] - status.volume_dimensions[axis] / 2
            high = low + status.volume_dimensions[axis]
            moved = v.poll_axis_marker()
            if moved is not None:
                coordinate = moved[axis] if hasattr(moved, "__len__") else moved
                v.set_ui_int("esdf_position", round(min(1., max(0., (coordinate - low) / (high - low))) * 100))
            position = list(status.volume_origin)
            position[axis] = low + v.ui_int("esdf_position") * (high - low) / 100
            v.set_axis_marker(position, axis, low, high, (high - low) / max(1, status.esdf_shape[axis] - 1))
        else:
            v.clear_axis_marker()

    def stop_video(self, reason, *, wait=False):
        self.viewer.set_ui_checkbox("record_viewer", False)
        if self.video:
            self.video.stop(reason)
            self.finished_videos.append(self.video)
            self.video = None
        if wait:
            for video in self.finished_videos:
                video.join()
        self._reap_videos()

    def _reap_videos(self):
        for video in self.finished_videos:
            if not video._thread.is_alive():
                self.video_message = (f"ERROR: {video.error}" if video.error else
                    f"Saved {video.frames} frames: {video.directory}")
        self.finished_videos = [video for video in self.finished_videos if video._thread.is_alive()]

    def record_video(self, status, capture=None):
        self.record_raw_stereo(status)
        self.viewer.set_ui_text("stereo_status", status.last_stereo_capture or "Off")
        self._reap_videos()
        enabled = self.viewer.ui_checkbox("record_viewer")
        if self.video and (not enabled or self.video.error):
            self.stop_video("capture_error" if self.video.error else "operator_stop")
        elif enabled and self.video is None and not self.finished_videos:
            from .run_video import RunVideo
            try:
                self.video = RunVideo(Path(status.run_record).parent / ("viewer-" + str(time.time_ns())))
            except Exception as error:
                self.viewer.set_ui_checkbox("record_viewer", False)
                self.video_message = f"ERROR: {error}"
        if self.video:
            self.video.capture(capture or self.viewer)
            if self.video.error:
                self.stop_video("capture_error")
            message = (f"Recording {self.video.frames} frames; {self.video.dropped} skipped"
                       if self.video else "Flushing viewer recording")
        else:
            message = "Flushing viewer recording" if self.finished_videos else self.video_message
        self.viewer.set_ui_text("task_video_status", message)

    def stop_raw_stereo(self, *, wait=False):
        self.viewer.set_ui_checkbox("record_data", False)
        if self.task_recording_enabled:
            self.deployment.set_task_recording(False)
            self.task_recording_enabled = False
        if self.raw_stereo:
            video, self.raw_stereo = self.raw_stereo, None
            video.stop()
            self.finished_stereo.append(video)
        if wait:
            for video in self.finished_stereo:
                video.join()
        self._reap_raw_stereo()

    def record_raw_stereo(self, status):
        v = self.viewer
        self._reap_raw_stereo()
        enabled = v.ui_checkbox("record_data")
        if self.raw_stereo and (not enabled or self.raw_stereo.error):
            self.stop_raw_stereo()
        elif enabled and self.raw_stereo is None and not self.finished_stereo:
            from .paths import ZED_STATE
            from .raw_stereo_video import RawStereoVideo
            try:
                directory = Path(status.run_record).parent / ("stereo720-" + str(time.time_ns()))
                fps = RECORDING_RATES[self.controls.read("raw_stereo_rate")]
                self.deployment.set_task_recording(True)
                self.task_recording_enabled = True
                self.raw_stereo = RawStereoVideo(self.deployment, directory, calibration_dir=ZED_STATE, fps=fps)
            except Exception as error:
                self.stop_raw_stereo()
                self.raw_stereo_message = f"ERROR: {error}"
        if self.raw_stereo:
            video = self.raw_stereo
            text = f"Recording {video.frames} stereo pairs + task data at up to {video.fps} fps; {video.dropped} dropped: {video.directory}"
        elif self.finished_stereo:
            text = "Flushing data recording"
        else:
            text = self.raw_stereo_message
        v.set_ui_text("raw_stereo_status", text)

    def _reap_raw_stereo(self):
        # Reap stopped workers without stopping the current recording.
        for video in self.finished_stereo:
            if not video._thread.is_alive():
                self.raw_stereo_message = (f"ERROR: {video.error}" if video.error else
                    f"Saved {video.frames} pairs; {video.dropped} dropped: {video.directory}")
        self.finished_stereo = [v for v in self.finished_stereo if v._thread.is_alive()]


def robot_status_text(status, plan_kind):
    """Keep the old pick/place task wording on the native 3D robot badge."""
    if status.phase == "resetting_fault":
        return "Resetting protective stop"
    feedback = status.controller.feedback
    if feedback is not None and feedback.fault:
        return "Robot fault — check controls"
    if status.controller.error or status.phase == "hold_unconfirmed":
        return "Hold unconfirmed — check controls"
    if status.phase == "error" or (status.error and not status.active):
        return "Robot stopped — check controls"
    if status.phase in ("idle", "observing"):
        return "Looking for the next object" if status.automatic else "Ready"
    if status.phase == "preparing":
        return "Planning motion" if plan_kind in ("pose", "drop", "home") else "Planning grasp"
    if status.phase == "prepared":
        return "Ready to move" if plan_kind in ("pose", "drop", "home") else "Ready to pick"
    labels = {
        "starting": "Starting", "generate": "Generating grasps", "plan_grasp": "Planning grasp",
        "confirm": "Ready to pick", "open": "Opening gripper", "approach": "Approaching object",
        "insert": "Moving to grasp", "close": "Closing gripper", "lift": "Lifting object",
        "attach": "Checking grasp", "plan_transfer": "Planning drop", "transfer": "Moving to drop",
        "release": "Releasing object", "detach": "Object released", "plan_home": "Planning return home",
        "planning_home": "Planning return home", "home": "Returning home", "home_preview": "Home plan ready",
        "planning_pose": "Planning drop" if plan_kind == "drop" else "Planning motion",
        "executing": "Moving robot", "auto_retry": "Replanning with a fresh map",
        "retrying_plan": "Replanning with a fresh map", "stopping": "Stopping",
        "waiting_for_objects": "Waiting for an object",
        "stopped": "Stopped", "aborted": "Stopped",
    }
    return labels.get(status.phase, status.phase.replace("_", " ").capitalize())


class NativeRenderer:
    def __init__(self, viewer, cameras, root, assets, camera_intrinsics):
        self.viewer, self.cameras = viewer, cameras
        self.robot_loaded = "visual_robot" in assets
        self.mesh_loaded = False
        self.last_grasps = None
        self.preview_token = 0
        self.telemetry = None
        self.detection_tracks = {}
        self.detections_per_camera = 0
        if self.robot_loaded:
            viewer.load_robot(str(root / assets["visual_robot"]), trajectory_steps=400, trajectory_alpha=.12)
            from .joint_telemetry import JointTelemetryOverlay
            self.telemetry = JointTelemetryOverlay(viewer, root / assets["motion"])
        else:
            viewer.add_ui_text("robot_asset_status", "Robot preview", "Robot visual asset unavailable in this bundle", section="Robot")
        self.intrinsics = [(k[0], k[4], k[2], k[5]) for k in camera_intrinsics]
        self.transforms = [tuple(c["robot_from_camera"]) for c in cameras]

    def render(self, lease, camera, status, controls, operator):
        import numpy as np

        from .runtime import CudaBufferView
        v, buffers = self.viewer, lease.buffers()
        label = robot_status_text(status, operator.plan_kind)
        if getattr(operator, "compact_mode", False):
            label = ""
        if label != getattr(self, "status_text", None):
            # The native scene uses robot-base coordinates, as did the old
            # transformed (0, 0, 0.5) anchor. Tick independently of camera frames.
            v.set_status_label((0., 0., .5), label)
            self.status_text = label
        visual = buffers["visual"]
        wrap = lambda descriptor, shape=None: CudaBufferView(descriptor, 1, lease, shape)
        # GPU reconstruction and image staging follow new leased frames or
        # display controls; UI/telemetry/trajectory playback still tick at 60 Hz.
        values = tuple(sorted((k, repr(value)) for k, value in v.ui_values().items()
                              if not k.startswith("@camera_") and k not in {"status", "objects"}))
        key = (buffers.get("frame", id(lease)), buffers.get("preview_generation", 0),
               camera, getattr(status, "view_revision", 0), values)
        if key != getattr(self, "frame_key", None):
            if visual:
                capacity = math.prod(visual["scores"]["shape"])
                roi = visual["roi"]["shape"]
                shape = {"rgb": (720, 1280 * len(self.cameras), 3), "depth": (720, 1280 * len(self.cameras)),
                         "boxes": (capacity, 4), "scores": (capacity,), "valid": (capacity,), "classes": (capacity,),
                         "tracks": (capacity,), "roi": (capacity, roi[-2], roi[-1]), "robot_score": (1,),
                         "robot_probability": (720, 1280 * len(self.cameras)),
                           }
                options = {key: controls.read(key) for key in ("show_objects",  "show_selected_track_only",
                           "suppress_robot_overlap_objects", "draw_3d_boxes", "show_3d_labels", "semantic_view", "color_by_camera",
                           "max_object_robot_overlap", "mask_alpha", "depth_min", "depth_max", "point_size", "point_stride")}
                if getattr(operator, "compact_mode", False):
                    options.update(draw_3d_boxes=False, show_3d_labels=False)
                for key, field in PERCEPTION_FIELDS.items():
                    if key.endswith("_threshold"):
                        options[key] = getattr(buffers.get("perception", status.perception), field)
                options.update(camera_visibility=[v.ui_checkbox(f"camera{i}_visible") for i in range(len(self.cameras))],
                               focused_track_id=v.ui_int("object") if operator.plan_kind == "pick" else -1,
                               min_3d_box_points=5, update_image=False,
                                )
                if options["depth_max"] <= options["depth_min"]:
                    raise ValueError("Maximum depth must exceed minimum depth")
                keys = ("rgb", "depth", "boxes", "scores", "valid", "classes", "tracks", "roi", "robot_score",
                        "robot_probability",    )
                result = v.update_detection_scene(*(wrap(visual[key], shape[key]) for key in keys), self.intrinsics, self.transforms, options)
                self.detections_per_camera = capacity // len(self.cameras)
                self.detection_tracks = {item["source_index"]: item["track_id"] for item in result["objects"] if item["class_id"] == 0}
                if not v.ui_checkbox("point_cloud_visible"):
                    v.clear_point_cloud()
            image = buffers["images"][camera]
            if v.ui_checkbox("show_2d_image"):
                v.set_image(wrap(image["rgba_clockwise"]))
                if v.ui_checkbox("show_masks"):
                    v.set_mask(wrap(image["mask_clockwise"]), robot_label=1, label_offset=2)
                else:
                    v.clear_mask()
                if v.ui_checkbox("draw_2d_boxes"):
                    v.set_boxes_2d(wrap(image["boxes_clockwise"]), wrap(image["boxes_rgba"]))
                else:
                    v.clear_boxes_2d()
            else:
                v.clear_mask()
                v.clear_boxes_2d()
                v.clear_image()
            if v.ui_checkbox("mapping_visible") and buffers["voxels"]["shape"][0]:
                v.set_sparse_voxels(wrap(buffers["voxels"]), wrap(buffers["voxel_rgba"]))
            else:
                v.clear_sparse_voxels()
            if v.ui_checkbox("esdf_visible") and buffers["slice_voxels"]["shape"][0]:
                v.set_esdf_slice(wrap(buffers["slice_voxels"]), wrap(buffers["slice_rgba"]))
            else:
                v.clear_esdf_slice()
            if "mesh_vertices" in visual and not self.mesh_loaded:
                v.set_mesh_geometry(wrap(visual["mesh_vertices"]), wrap(visual["mesh_faces"]))
                self.mesh_loaded = True
            if self.mesh_loaded:
                if (status.automatic or v.ui_checkbox("show_gripper_mesh")) and "grasp_transforms" in visual:
                    self.last_grasps = (wrap(visual["grasp_transforms"]), wrap(visual["grasp_scores"]))
                    v.set_scored_mesh_instances(*self.last_grasps,
                        IDENTITY, min(v.ui_int("num_grasps"), visual["grasp_transforms"]["shape"][0]),
                        v.ui_float("grasp_score"))
                else:
                    # Keep mesh geometry so the next checkbox change can re-use it.
                    if "grasp_transforms" in visual:
                        v.set_scored_mesh_instances(wrap(visual["grasp_transforms"]), wrap(visual["grasp_scores"]), IDENTITY, 0, 1.)
                    elif self.last_grasps:
                        v.set_scored_mesh_instances(*self.last_grasps, IDENTITY, 0, 1.)
                    self.last_grasps = None
            if v.ui_checkbox("show_robot_spheres") and "robot_spheres" in visual:
                spheres = visual["robot_spheres"]
                v.set_robot_spheres(wrap(spheres, (math.prod(spheres["shape"]) // 4, 4)), IDENTITY)
            else:
                v.clear_robot_spheres()
            self.frame_key = key
        if self.robot_loaded:
            if v.ui_checkbox("show_robot_mesh"):
                if v.ui_checkbox("drop_edit") and status.pending_plan and operator.plan_kind == "drop" and not getattr(operator, "compact_drop", False):
                    joints = wrap(buffers["preview_joints"])
                    row = round(v.ui_float("drop_preview") * (buffers["preview_joints"]["shape"][0] - 1) / 100)
                    v.set_robot_joint_state(joints.row(row))
                    self.robot_joints = None
                else:
                    feedback = status.controller.feedback
                    joints = tuple(getattr(feedback, "position", status.measured_joints))
                    if joints != getattr(self, "robot_joints", None):
                        v.set_robot_joint_state(np.asarray(joints, dtype=np.float32))
                        self.robot_joints = joints
            else:
                v.clear_robot_state()
                self.robot_joints = None
            self.telemetry.update(status.controller.feedback)
            show_plan = bool((status.pending_plan or status.active or status.phase == "home_preview") and
                             v.ui_checkbox("show_motion_trajectory") and v.ui_checkbox("task_show_preview"))
            if show_plan and buffers["preview_joints"]["shape"][0]:
                if self.preview_token != buffers["preview_generation"]:
                    v.set_robot_joint_trajectory(wrap(buffers["preview_joints"]))
                    self.preview_token = buffers["preview_generation"]
                    operator.play_requested = True
                if operator.play_requested:
                    phase_dt = buffers["preview_phase_dt"]
                    v.play_robot_trajectory(phase_dt, buffers["preview_joints"]["shape"][0] // len(phase_dt))
                    operator.play_requested = False
            else:
                v.clear_robot_trajectory()
                self.preview_token = 0

    def resolve_box(self, camera, index):
        if index >= self.detections_per_camera:
            return None
        return self.detection_tracks.get(camera * self.detections_per_camera + index)
