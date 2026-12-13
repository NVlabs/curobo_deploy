# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live 3D calibration controls over the packaged native runtimes."""

import math
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from .native_calibration import CalibrationSession, stationary_feedback
from .native_calibration_motion import CalibrationMotion
from .runtime import CudaBufferView


class ReplayFeedback:
    """Read-only explicit joint fixture; never opens controller IPC."""

    def __init__(self, joints):
        self.joints = np.asarray(joints, dtype=np.float32)
        if self.joints.shape != (7,) or not np.isfinite(self.joints).all():
            raise ValueError("Replay requires seven explicit finite joint positions")

    def status(self):
        return SimpleNamespace(
            error="",
            pending=0,
            payload_mass_kg=0.0,
            feedback=SimpleNamespace(
                position=self.joints.copy(),
                command_position=self.joints.copy(),
                velocity=np.zeros(7),
                sample_ns=time.monotonic_ns(),
                state=1,
                fault=0,
                accepted=0,
                applied=0,
            ),
        )


class CalibrationControls:
    def __init__(self, viewer, joints, limits, *, replay=False):
        self.viewer, self.replay = viewer, replay
        self.message = (
            "Replay: no camera, controller connection or robot execution."
            if replay
            else "Ready. Review the segmentation, then save a stationary pose."
        )
        sections = [
            ("Robot segmentation", "Calibration", 0),
            ("Camera pose", "Calibration", 10),
            ("Saved captures", "Calibration", 20),
            ("Joint targets", "Motion", 0),
            ("Joint motion", "Motion", 10),
            ("Display", "View", 0),
        ]
        for section, tab, order in sections:
            viewer.configure_ui_section(section, tab, order, True)
        for key, label, lo, hi, step, value in (
            ("robot_score", "Robot detection threshold", 0.01, 1.0, 0.01, 0.5),
            ("robot_mask", "Robot mask threshold", 0.0, 1.0, 0.01, 0.5),
        ):
            viewer.add_ui_slider_float(
                key, label, lo, hi, step, value, section="Robot segmentation"
            )
        viewer.add_ui_slider_int(
            "robot_dilation",
            "Mask dilation (px)",
            0,
            16,
            1,
            0,
            section="Robot segmentation",
        )
        viewer.add_ui_text(
            "segmentation_status",
            "Live robot",
            "Waiting for a frame",
            section="Robot segmentation",
        )
        viewer.add_ui_checkbox(
            "robot_only",
            "Show robot depth points only",
            True,
            section="Robot segmentation",
        )
        viewer.add_ui_checkbox(
            "global_fit",
            "Find initial camera pose globally",
            False,
            section="Camera pose",
        )
        viewer.add_ui_text(
            "prior",
            "Sphere prior",
            "Uses fresh measured joints and the preview camera pose",
            section="Camera pose",
        )
        viewer.add_ui_button("capture", "Save Pose + Calibrate", section="Camera pose")
        viewer.add_ui_checkbox(
            "reviewed",
            "I reviewed the robot / depth alignment",
            False,
            section="Camera pose",
        )
        viewer.add_ui_button("apply", "Apply Calibration", section="Camera pose")
        viewer.add_ui_text(
            "fit", "Alignment", "No candidate fitted", section="Camera pose"
        )
        viewer.add_ui_text(
            "captures", "Buffer", "0 saved poses", section="Saved captures"
        )
        for key, label in [
            ("refit", "Refit Saved Poses"),
            ("load", "Load Saved Captures"),
            ("reset", "Reset Captures"),
        ]:
            viewer.add_ui_button(key, label, section="Saved captures")
        viewer.add_ui_text("measured", "Measured joints", "", section="Joint targets")
        for i in range(6):
            viewer.add_ui_slider_float(
                f"joint_{i}",
                f"Joint {i + 1} (rad)",
                limits["lower"][i],
                limits["upper"][i],
                0.01,
                float(np.clip(joints[i], limits["lower"][i], limits["upper"][i])),
                section="Joint targets",
            )
        viewer.add_ui_button(
            "use_measured", "Use Measured Joints", section="Joint targets"
        )
        viewer.add_ui_button(
            "next_pose", "Load Next Saved Pose", section="Joint targets"
        )
        viewer.add_ui_checkbox(
            "target_visible", "Show blue target robot", True, section="Joint targets"
        )
        viewer.add_ui_slider_float(
            "speed", "Speed scale", 0.1, 1.0, 0.05, 0.25, section="Joint motion"
        )
        for key, label in [
            ("plan", "Plan Joint Motion"),
            ("preview", "Replay Plan Preview"),
            ("execute", "Execute"),
        ]:
            viewer.add_ui_button(key, label, section="Joint motion")
        viewer.add_ui_text(
            "collision_scene",
            "",
            "Table + tripod post + robot self-collision. Keep other obstacles clear.",
            section="Joint motion",
        )
        viewer.add_ui_text(
            "motion", "Motion", "Plan and review before Execute", section="Joint motion"
        )
        viewer.add_ui_checkbox("show_rgb", "Show RGB image", True, section="Display")
        viewer.add_ui_checkbox(
            "show_cloud", "Show depth points", True, section="Display"
        )
        viewer.add_ui_checkbox(
            "show_static", "Show collision scene", False, section="Display"
        )
        viewer.add_ui_slider_float(
            "point_size", "Point size", 1.0, 10.0, 0.25, 3.0, section="Display"
        )
        viewer.add_ui_slider_int(
            "point_stride", "Point stride", 1, 8, 1, 2, section="Display"
        )
        # Unsectioned controls stay visible above every tab, including Motion.
        viewer.add_ui_button("stop", "Stop / Hold")
        viewer.add_ui_text("status", "Status", self.message)

    def targets(self):
        return np.asarray(
            [self.viewer.ui_float(f"joint_{i}") for i in range(6)], dtype=np.float32
        ), self.viewer.ui_float("speed")

    def configure_capture(self, session):
        session.robot_score = self.viewer.ui_float("robot_score")
        session.mask_threshold = self.viewer.ui_float("robot_mask")
        session.mask_dilation = self.viewer.ui_int("robot_dilation")
        session.global_fit = self.viewer.ui_checkbox("global_fit")

    def set_target(self, joints):
        for i in range(6):
            self.viewer.set_ui_float(f"joint_{i}", float(joints[i]))

    def refresh(self, session, motion, busy):
        v = self.viewer
        try:
            stationary_feedback(session.client)
            holding = not motion.executing
        except (RuntimeError, ValueError):
            holding = False
        ready = holding and not busy
        for key in (
            "capture",
            "refit",
            "reset",
            "load",
            "plan",
            "use_measured",
            "next_pose",
            "global_fit",
        ):
            enabled = ready
            if key == "capture":
                enabled = enabled and not self.replay
            if key in ("refit", "reset"):
                enabled = enabled and bool(session.observations)
            if key == "next_pose":
                enabled = enabled and bool(session.joints)
            v.set_ui_enabled(key, bool(enabled))
        target, speed = self.targets()
        matched = ready and motion.matches(target, speed)
        v.set_ui_enabled("execute", bool(matched and not self.replay))
        v.set_ui_enabled("preview", bool(matched))
        v.set_ui_enabled("reviewed", bool(ready and session.candidate is not None))
        v.set_ui_enabled(
            "apply",
            bool(
                ready
                and session.candidate is not None
                and v.ui_checkbox("reviewed")
                and not self.replay
            ),
        )
        v.set_ui_enabled("stop", bool(not self.replay and motion.executing))
        for key in (
            "robot_score",
            "robot_mask",
            "robot_dilation",
            "speed",
            *(f"joint_{i}" for i in range(6)),
        ):
            v.set_ui_enabled(key, bool(not busy and not motion.executing))
        v.set_ui_text("captures", f"{len(session.observations)} saved poses")
        v.set_ui_text("status", self.message)
        v.set_ui_text(
            "prior",
            "Disabled for global initialization"
            if session.global_fit
            else "Enabled from measured joints and the preview camera pose",
        )


class CalibrationRenderer:
    def __init__(self, viewer, session):
        self.viewer, self.session = viewer, session
        assets = session.manifest["assets"]
        viewer.load_robot(
            str(session.bundle / assets["visual_robot"]),
            trajectory_steps=400,
            trajectory_alpha=0.15,
        )
        self.outputs = None

    def render_frame(self, joints, controls, motion):
        v, s = self.viewer, self.session
        descriptors = s.runner.cuda_buffers["outputs"]
        count = math.prod(descriptors["object_scores"]["shape"])
        roi = descriptors["object_mask_roi_probabilities"]["shape"]
        keys = (
            "left_rgb",
            "depth_m",
            "object_mask_boxes_xyxy",
            "object_scores",
            "object_valid_int32",
            "object_class_ids",
            "object_track_ids",
            "object_mask_roi_probabilities",
            "robot_scores",
            "robot_mask_fullres_probabilities",
        )
        shapes = (
            (720, 1280, 3),
            (720, 1280),
            (count, 4),
            (count,),
            (count,),
            (count,),
            (count,),
            (count, roi[-2], roi[-1]),
            (1,),
            (720, 1280),
        )
        self.outputs = [
            CudaBufferView(descriptors[k], s.runner.cuda_stream, s.runner, shape)
            for k, shape in zip(keys, shapes)
        ]
        intrinsics = s.runner.calibration
        options = dict(
            show_objects=False,
            show_selected_track_only=False,
            suppress_robot_overlap_objects=False,
            draw_3d_boxes=False,
            show_3d_labels=False,
            semantic_view=False,
            object_score_threshold=0.5,
            robot_score_threshold=s.robot_score,
            object_mask_threshold=0.5,
            robot_mask_threshold=s.mask_threshold,
            max_object_robot_overlap=0.3,
            mask_alpha=0.45,
            depth_min=0.2,
            depth_max=4.0,
            point_size=v.ui_float("point_size"),
            point_stride=v.ui_int("point_stride"),
            focused_track_id=-1,
            color_by_camera=False,
            robot_points_only=v.ui_checkbox("robot_only"),
            camera_visibility=[True],
            min_3d_box_points=5,
            update_image=True,
        )
        result = v.update_detection_scene(
            *self.outputs,
            [(intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"])],
            [tuple(np.linalg.inv(s.display_transform).ravel())],
            options,
            stream=s.runner.cuda_stream,
        )
        score = float(
            np.max(s.runner.download_cuda_outputs(["robot_scores"])["robot_scores"])
        )
        v.set_ui_text(
            "segmentation_status",
            f"Score {score:.3f} · {result['stats']['robot_point_count']:,} depth points",
        )
        if not v.ui_checkbox("show_cloud"):
            v.clear_point_cloud()
        if not v.ui_checkbox("show_rgb"):
            v.clear_image()
            v.clear_mask()
            v.clear_boxes_2d()
        v.set_robot_joint_state(np.asarray(joints, dtype=np.float32))
        if v.ui_checkbox("target_visible"):
            target, _ = controls.targets()
            v.set_robot_target_joint_state(
                np.append(target, np.float32(joints[6])).astype(np.float32)
            )
        else:
            v.clear_robot_target()
        if v.ui_checkbox("show_static") and motion.runtime is not None:
            v.set_boxes_3d(
                motion.runtime.buffers["table_box"],
                motion.runtime.buffers["table_rgba"],
            )
        else:
            v.clear_boxes_3d()


def save_screenshot(viewer, path):
    from PIL import Image

    rgba = np.ascontiguousarray(viewer.capture_rgba(), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba).save(path)


def run(args):
    import robot_viz

    from ._controller_contract import joint_limits

    replay = args.replay is not None
    client = ReplayFeedback(args.replay_joints) if replay else None
    session = CalibrationSession(
        args.root, args.state, args.controller_socket, client=client
    )
    motion = CalibrationMotion(session)
    viewer = None
    future = None
    pool = ThreadPoolExecutor(max_workers=1)
    replay_data = None
    running = True
    count = 0
    last_error = None

    def quit_viewer(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, quit_viewer)
    signal.signal(signal.SIGTERM, quit_viewer)
    try:
        deadline = time.monotonic() + 2
        while True:
            try:
                q = stationary_feedback(session.client)
                break
            except ValueError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.02)
        if replay:
            with np.load(args.replay, allow_pickle=False) as data:
                replay_data = (data["left"].copy(), data["right"].copy())
            if replay_data[0].shape != replay_data[1].shape or replay_data[0].shape[
                1:
            ] != (720, 1280, 3):
                raise ValueError(
                    "Replay needs rectified RGB stereo pairs [N,720,1280,3]"
                )
        viewer = robot_viz.Viewer(
            width=1440,
            height=900,
            title="Camera Calibration — Replay" if replay else "Camera Calibration",
        )
        viewer.set_camera(0.2, -0.05, 0.25, 2.0, 0.75, 0.65)
        controls = CalibrationControls(viewer, q, dict(joint_limits()), replay=replay)
        viewer.set_ui_float("robot_score", session.robot_score)
        viewer.set_ui_float("robot_mask", session.mask_threshold)
        viewer.set_ui_int("robot_dilation", session.mask_dilation)
        renderer = CalibrationRenderer(viewer, session)
        pose_index = -1

        def start(action, label, done=None):
            nonlocal future
            if future is not None:
                return
            controls.message = label
            viewer.set_ui_checkbox("reviewed", False)
            future = (pool.submit(action), done)

        def play(plan):
            viewer.set_robot_joint_trajectory(
                plan.trajectory_positions, stream=motion.runtime.cuda_stream
            )
            viewer.play_robot_trajectory(
                list(plan.trajectory_dt), motion.runtime.trajectory_steps
            )
            viewer.set_ui_text("motion", "Preview ready. Execute sends only this plan.")

        def fitted(errors):
            controls.message = "Candidate ready. Review the robot mesh against the depth points, then confirm and apply."
            viewer.set_ui_text(
                "fit", f"RMS {max(errors) * 1000:.1f} mm across {len(errors)} poses"
            )

        while running and viewer.is_open() and (not args.frames or count < args.frames):
            begin = time.monotonic()
            try:
                controls.refresh(session, motion, future is not None)
                stopped = viewer.consume_ui_button("stop")
                if stopped and not replay:
                    motion.stop()
                    viewer.clear_robot_trajectory()
                    controls.message = "Stop / Hold requested"
                was_executing = motion.executing
                status = motion.poll()
                if was_executing and not motion.executing:
                    controls.message = "Motion complete. Wait for the robot to settle, then Save Pose + Calibrate."
                    viewer.set_ui_text("motion", "Motion complete")
                if status.error:
                    controls.message = status.error
                feedback = status.feedback
                if (
                    feedback is None
                    or not 0 <= time.monotonic_ns() - feedback.sample_ns <= 250000000
                    or not np.isfinite(feedback.position).all()
                ):
                    raise ValueError("Waiting for fresh measured joint feedback")
                q = np.asarray(feedback.position, dtype=np.float32)
                viewer.set_ui_text(
                    "measured",
                    "  ".join(f"{i + 1}: {value:.3f}" for i, value in enumerate(q[:6])),
                )
                target, speed = controls.targets()
                if (
                    future is None
                    and motion.plan is not None
                    and not motion.matches(target, speed)
                ):
                    motion.invalidate()
                    viewer.clear_robot_trajectory()
                    viewer.set_ui_text(
                        "motion", "Target or speed changed. Plan Joint Motion again."
                    )
                controls.refresh(session, motion, future is not None)
                if future is not None and future[0].done():
                    job, done = future
                    future = None
                    result = job.result()
                    if done:
                        done(result)
                if future is None and not stopped:
                    controls.configure_capture(session)
                    if viewer.consume_ui_button("use_measured"):
                        controls.set_target(q)
                    if viewer.consume_ui_button("next_pose") and session.joints:
                        pose_index = (pose_index + 1) % len(session.joints)
                        controls.set_target(session.joints[pose_index])
                    if viewer.consume_ui_button("plan"):
                        viewer.clear_robot_trajectory()
                        start(
                            lambda target=target.copy(), speed=speed: motion.preview(
                                target, speed
                            ),
                            "Planning a collision-checked joint move…",
                            play,
                        )
                    elif (
                        viewer.consume_ui_button("preview") and motion.plan is not None
                    ):
                        play(motion.plan)
                    elif viewer.consume_ui_button("execute") and not replay:
                        motion.execute(target, speed)
                        viewer.clear_robot_trajectory()
                        controls.message = "Executing the previewed joint motion"
                    elif viewer.consume_ui_button("capture") and not replay:

                        def capture_fit():
                            if motion.executing:
                                raise ValueError("Wait for motion completion")
                            session.capture()
                            return session.fit()

                        start(
                            capture_fit,
                            "Capturing stationary robot depth and fitting camera pose…",
                            fitted,
                        )
                    elif viewer.consume_ui_button("refit"):
                        start(session.fit, "Fitting the saved robot poses…", fitted)
                    elif viewer.consume_ui_button("load"):
                        start(
                            session.load_saved,
                            "Loading saved captures…",
                            lambda n: setattr(
                                controls,
                                "message",
                                f"Loaded {n} poses. Refit before applying.",
                            ),
                        )
                    elif viewer.consume_ui_button("reset"):
                        session.clear()
                        viewer.set_ui_checkbox("reviewed", False)
                        viewer.set_ui_text("fit", "No candidate fitted")
                        controls.message = (
                            "Capture buffer reset; existing files retained"
                        )
                    elif viewer.consume_ui_button("apply") and not replay:
                        stationary_feedback(session.client)
                        if motion.executing:
                            raise ValueError(
                                "Wait for motion completion before applying calibration"
                            )
                        session.apply(viewer.ui_checkbox("reviewed"))
                        viewer.set_ui_checkbox("reviewed", False)
                        controls.message = "Calibration applied and backed up. Close this window before opening Pick and Place."
                if future is None:
                    if replay:
                        index = count % len(replay_data[0])
                        k = session.runner.calibration
                        session.runner.set_robot_mask_dilation(session.mask_dilation)
                        session.runner.infer_rgb(
                            replay_data[0][index],
                            replay_data[1][index],
                            robot_joints=q,
                            camera_from_base=None
                            if session.global_fit
                            else session.display_transform,
                            intrinsics=np.asarray(
                                [k["fx"], k["fy"], k["cx"], k["cy"]], dtype=np.float32
                            ),
                        )
                    else:
                        session.frame(q)
                    renderer.render_frame(q, controls, motion)
            except (RuntimeError, ValueError, OSError, KeyError) as error:
                if viewer is None:
                    raise
                controls.message = str(error)
                viewer.set_ui_text("status", str(error))
                if str(error) != last_error:
                    print("Calibration:", error, flush=True)
                    last_error = str(error)
                if replay:
                    raise
            viewer.render(present=not args.no_present)
            count += 1
            if args.screenshot and args.frames and count == args.frames:
                save_screenshot(viewer, args.screenshot)
            remaining = 1 / 60 - (time.monotonic() - begin)
            if remaining > 0:
                time.sleep(remaining)
    finally:
        try:
            motion.close()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            if not replay:
                try:
                    session.save_segmentation_settings()
                except OSError as error:
                    print("Could not save segmentation settings:", error, flush=True)
            session.close()
            if viewer is not None:
                viewer.close()
    return 0
