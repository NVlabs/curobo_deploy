#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion-only Viz/OpenGL UI; connects to, but never starts, the YAM daemon."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root.parent))
sys.path.insert(0, str(_root / "python"))  # CMake install tree.

from yam_controller.motion_client import (
    GRIPPER_CLOSED_M,
    GRIPPER_OPEN_M,
    JOINT_NAMES,
    MAX_STATE_AGE_NS,
    SOFT_MAX,
    SOFT_MIN,
    STATE_NAMES,
    MotionClient,
    StateReceiver,
    fresh_state,
)
from yam_controller.yam_controller_client import YamControllerClient


class DevicePose:
    """Seven floats for Viz, without a PyTorch/CuPy runtime dependency.

    All uploads and Viz calls use the legacy default CUDA stream. Synchronize
    before overwriting or freeing an input that Viz may still be reading.
    """

    def __init__(self, *, trajectory: bool = False, shape=None, typestr="<f4", item_size=4):
        self.cuda = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so")
        self.cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.cuda.cudaFree.argtypes = [ctypes.c_void_p]
        self.cuda.cudaDeviceSynchronize.argtypes = []
        self.cuda.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.cuda.cudaGetErrorString.restype = ctypes.c_char_p
        self.pointer = ctypes.c_void_p()
        shape = shape or ((1, 7) if trajectory else (7,))
        self.nbytes = math.prod(shape) * item_size
        self._check(self.cuda.cudaMalloc(ctypes.byref(self.pointer), self.nbytes))
        self.__cuda_array_interface__ = {
            "shape": shape, "strides": None,
            "typestr": typestr, "data": (self.pointer.value, False), "version": 3,
        }

    def _check(self, result: int) -> None:
        if result:
            raise RuntimeError(self.cuda.cudaGetErrorString(result).decode())

    def upload(self, values) -> None:
        if len(values) != 7:
            raise ValueError("Expected seven robot joints")
        host = (ctypes.c_float * 7)(*values)
        self._check(self.cuda.cudaDeviceSynchronize())
        self._check(self.cuda.cudaMemcpy(self.pointer, host, 28, 1))  # HostToDevice

    def upload_image(self, rgba) -> None:
        if (rgba.shape != self.__cuda_array_interface__["shape"]
                or rgba.dtype.str != "|u1" or not rgba.flags.c_contiguous):
            raise ValueError("Expected contiguous uint8 RGBA preview")
        self._check(self.cuda.cudaDeviceSynchronize())
        self._check(self.cuda.cudaMemcpy(self.pointer, ctypes.c_void_p(rgba.ctypes.data), self.nbytes, 1))

    def close(self) -> None:
        if self.pointer.value:
            self._check(self.cuda.cudaDeviceSynchronize())
            self._check(self.cuda.cudaFree(self.pointer))
            self.pointer = ctypes.c_void_p()


def parse_args(argv=None, configure_parser=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-visual", type=Path, required=True,
                        help="YAM .vizrobot asset exported for this GPU; keep its adjacent *_curobo directory")
    parser.add_argument("--socket", default="/run/yam-controller/control.sock")
    parser.add_argument("--home-config", type=Path,
                        help="saved six-joint home JSON (default: home.json beside --robot-visual)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--enable-motion", action="store_true", help="allow explicit Send/Open/Close/Stop buttons")
    mode.add_argument("--preview", action="store_true", help="offline visual preview; no controller connection")
    parser.add_argument("--payload-mass-kg", type=float, default=0.0)
    parser.add_argument("--frames", type=int, default=0, help="exit after N frames (0: until window closes)")
    parser.add_argument("--screenshot", type=Path, help="save the final rendered frame; requires Pillow")
    if configure_parser:
        configure_parser(parser)
    args = parser.parse_args(argv)
    if not args.robot_visual.is_file():
        parser.error(f"robot visual not found: {args.robot_visual}")
    if args.frames < 0:
        parser.error("--frames must be non-negative")
    if args.screenshot and not args.frames:
        parser.error("--screenshot requires --frames")
    return args


def load_home(path: Path) -> tuple[float, ...]:
    """Load an explicit measured home; never infer or overwrite it on startup."""
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or data.get("version") != 1
            or data.get("joint_names") != list(JOINT_NAMES[:6]) or data.get("units") != "rad"):
        raise ValueError("Home must use version 1, joint1–joint6 order, and rad units")
    positions = data.get("position")
    if not isinstance(positions, list) or len(positions) != 6:
        raise ValueError("Home must contain exactly six arm positions")
    for joint, q in enumerate(positions):
        if (isinstance(q, bool) or not isinstance(q, (int, float))
                or not math.isfinite(q) or not SOFT_MIN[joint] <= q <= SOFT_MAX[joint]):
            raise ValueError(f"Home J{joint} must be finite and within soft limits")
    return tuple(float(q) for q in positions)


def apply_action(motion, state, sliders, buttons, speed_scale, duration_s=1.0,
                 *, home=None) -> None:
    """Button dispatch is independent of rendering and testable without CUDA."""
    if motion is None:
        raise ValueError("Offline preview; motion unavailable")
    if buttons["stop"]:
        motion.stop(state)
        return
    if sum(buttons.values()) != 1:
        raise ValueError("Multiple actions ignored; press one button at a time")
    if buttons.get("reset_fault"):
        motion.reset_fault(state)
        return
    fresh_state(state, time.monotonic_ns())
    if buttons.get("home"):
        if home is None:
            raise ValueError("Home unavailable; load a valid --home-config and restart viewer")
        # Use the same bounded command path; ignore unsent sliders and speed/time UI.
        target = tuple(home) + (state.command_position[6],)
        motion.send_target(state, target, 0.25, duration_s=1.0)
        return
    if buttons["open"] or buttons["close"]:
        from yam_controller.motion_client import GRIPPER_DURATION_S
        duration_s = GRIPPER_DURATION_S
        # Gripper buttons never execute unsent arm slider edits.
        target = state.command_position[:6] + (
            GRIPPER_OPEN_M if buttons["open"] else GRIPPER_CLOSED_M,)
    else:
        target = tuple(sliders) + (state.command_position[6],)
    motion.send_target(state, target, speed_scale, duration_s=duration_s)


def measured_joint_list(state, *, include_gripper=False) -> str:
    """Copy measured joints, never the commanded reference or unsent sliders."""
    if state is None:
        raise ValueError("No measured joint feedback available")
    positions = state.position
    if len(positions) != 7 or not all(math.isfinite(q) for q in positions):
        raise ValueError("Invalid measured joint positions")
    return "[" + ", ".join(f"{q:.6f}" for q in positions[:7 if include_gripper else 6]) + "]"


def copy_text(text: str) -> None:
    """Write the X11 desktop clipboard without starting another GUI toolkit."""
    executable = shutil.which("xclip")
    if executable is None:
        local = Path.home() / ".local/bin/xclip"
        if local.is_file():
            executable = str(local)
    if executable is None:
        raise RuntimeError("Copy requires xclip on PATH or in ~/.local/bin")
    # xclip's selection-owning child can retain stderr after its parent exits;
    # use a file, not a pipe whose EOF would block the viewer indefinitely.
    with tempfile.TemporaryFile() as errors:
        result = subprocess.run(
            [executable, "-selection", "clipboard"], input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL, stderr=errors, timeout=2, check=False,
        )
        if result.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read().decode("utf-8", errors="replace").strip()
                               or "Desktop clipboard unavailable")


def update_measured_joints(viewer, state, error, now_ns):
    copy_arm = viewer.consume_ui_button("copy_arm")
    copy_all = viewer.consume_ui_button("copy_all")
    try:
        arm = measured_joint_list(state)
    except ValueError as problem:
        viewer.set_ui_text("measured_array", "Unavailable")
        viewer.set_ui_text("measured_gripper", "Unavailable")
        viewer.set_ui_text("measured_freshness", str(problem))
        if copy_arm or copy_all:
            viewer.set_ui_text("copy_status", str(problem))
        return
    age_ns = now_ns - state.sample_monotonic_ns
    stale = bool(error) or not 0 <= age_ns <= MAX_STATE_AGE_NS
    freshness = f"LAST RECEIVED / STALE ({age_ns / 1e9:.1f} s old)" if stale else "Live measured feedback"
    viewer.set_ui_text("measured_array", arm)
    viewer.set_ui_text("measured_gripper", f"{state.position[6]:.6f}")
    viewer.set_ui_text("measured_freshness", freshness)
    if copy_arm or copy_all:
        try:
            text = measured_joint_list(state, include_gripper=copy_all)
            copy_text(text)
            label = "7 joints (last in m)" if copy_all else "J0-J5 (rad)"
            viewer.set_ui_text("copy_status", f"Copied {label}" + (" — STALE snapshot" if stale else ""))
        except (OSError, RuntimeError, subprocess.SubprocessError) as problem:
            viewer.set_ui_text("copy_status", f"Copy failed: {problem}")


def add_controls(viewer, initial, enabled: bool) -> None:
    for order, section in enumerate(("Controller", "Measured joints", "Home", "Joint targets", "Gripper")):
        viewer.configure_ui_section(section, "Motion", order, True)
    viewer.add_ui_text("mode", "Mode", "MOTION ENABLED" if enabled else "READ ONLY", section="Controller")
    viewer.add_ui_text("state", "State", "Waiting", section="Controller")
    viewer.add_ui_text("status", "Result", "No commands sent", section="Controller")
    viewer.add_ui_text("safety", "Safety", "No collision checking. Keep workspace clear.", section="Controller")
    viewer.add_ui_text("exit", "On close", "Move finishes and holds; motors stay enabled.", section="Controller")
    viewer.add_ui_button("stop", "Stop and hold (NOT emergency stop)", section="Controller")
    viewer.add_ui_button("reset_fault", "Reset protective stop (hold only)", section="Controller")
    viewer.add_ui_text("measured_array", "J0-J5 (rad)", "Unavailable", section="Measured joints")
    viewer.add_ui_text("measured_gripper", "Gripper (m)", "Unavailable", section="Measured joints")
    viewer.add_ui_text("measured_freshness", "Feedback", "Waiting", section="Measured joints")
    viewer.add_ui_button("copy_arm", "Copy J0-J5", section="Measured joints")
    viewer.add_ui_button("copy_all", "Copy all 7 (last is meters)", section="Measured joints")
    viewer.add_ui_text("copy_status", "Clipboard", "Python/JSON list; measured positions", section="Measured joints")
    viewer.add_ui_text("home_pose", "J0-J5 (rad)", "Unavailable", section="Home")
    viewer.add_ui_text("home_file", "Saved pose", "", section="Home")
    viewer.add_ui_text("home_policy", "Motion", "Scale 0.25; nominal 4 s; gripper unchanged; 0.5 rad/joint limit", section="Home")
    viewer.add_ui_button("home", "Go Home (0.25 speed)", section="Home")
    viewer.add_ui_text("legend", "Preview", "Solid: measured. Ghost: unsent target. Base frame.", section="Joint targets")
    viewer.add_ui_text("limit", "Move limit", "At most 0.5 rad per joint per Send", section="Joint targets")
    for joint in range(6):
        viewer.add_ui_slider_float(f"q{joint}", f"J{joint} / motor {joint + 1} (rad)",
                                   SOFT_MIN[joint], SOFT_MAX[joint], 0.005,
                                   min(max(initial[joint], SOFT_MIN[joint]), SOFT_MAX[joint]),
                                   section="Joint targets")
        viewer.add_ui_text(f"measured{joint}", "Measured / error", "", section="Joint targets")
    viewer.add_ui_slider_float("speed", "Speed scale", 0.1, 0.6, 0.05, 0.25, section="Joint targets")
    viewer.add_ui_slider_float("duration", "Move time at scale 1 (s)", 0.25, 4.0, 0.25, 1.0, section="Joint targets")
    viewer.add_ui_button("send", "Send joint targets", section="Joint targets")
    viewer.add_ui_text("gripper_state", "Position / motor torque", "", section="Gripper")
    viewer.add_ui_button("open", "Open (bounded: -0.035 m)", section="Gripper")
    viewer.add_ui_button("close", "Close (0 m)", section="Gripper")
    viewer.add_ui_text("force", "Contact", "Existing motor-effort limiter; no calibrated jaw-force control.", section="Gripper")


def run(args: argparse.Namespace, extension_factory=None) -> None:
    import robot_viz

    with ExitStack() as stack:
        receiver = None
        motion = None
        initial = (0.0, 0.8, 1.2, 0.0, 0.0, 0.0, 0.0)
        if not args.preview:
            client = stack.enter_context(YamControllerClient(args.socket, timeout_s=0.1))
            motion = MotionClient(client, enabled=args.enable_motion, payload_mass_kg=args.payload_mass_kg)
            receiver = StateReceiver(client)
            stack.callback(receiver.close)
            deadline = time.monotonic() + 3.0
            while True:
                state, error = receiver.snapshot()
                if error:
                    raise RuntimeError(error)
                if state is not None:
                    initial = state.command_position
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("No controller feedback within 3 seconds")
                time.sleep(0.01)

        measured_gpu = DevicePose()
        stack.callback(measured_gpu.close)
        target_gpu = DevicePose(trajectory=True)
        stack.callback(target_gpu.close)
        viewer = robot_viz.Viewer(width=1440, height=1000, title=getattr(args, "viewer_title", "YAM Motion"))
        stack.callback(viewer.close)
        viewer.load_robot(str(args.robot_visual.resolve()), trajectory_steps=1, trajectory_alpha=0.3)
        if tuple(viewer.robot_joint_names()) != JOINT_NAMES:
            raise RuntimeError(f"Robot asset must use ordered joints {JOINT_NAMES}; got {viewer.robot_joint_names()}")
        viewer.set_camera(0.0, 0.0, 0.3, 1.5, 0.8, 0.35)
        extension = extension_factory(viewer, receiver, args) if extension_factory else None
        if extension:
            stack.callback(extension.close)
        add_controls(viewer, initial, args.enable_motion)
        home_path = args.home_config or args.robot_visual.with_name("home.json")
        home = None
        viewer.set_ui_text("home_file", str(home_path))
        try:
            home = load_home(home_path)
            viewer.set_ui_text("home_pose", "[" + ", ".join(f"{q:.6f}" for q in home) + "]")
        except (OSError, ValueError) as problem:
            viewer.set_ui_text("home_pose", f"Unavailable: {problem}")
        if args.preview:
            viewer.set_ui_text("state", "Offline; no robot feedback")
            viewer.set_ui_text("legend", "Solid: example pose. Ghost: unsent target. Base frame.")
        measured_gpu.upload(initial)
        target_gpu.upload(initial)
        viewer.set_robot_joint_state(measured_gpu, stream=0)
        viewer.set_robot_joint_trajectory(target_gpu, stream=0)
        frames = 0
        last_measured = None
        last_target = None
        result = "Offline preview; no controller connected" if args.preview else motion.status
        while viewer.render():
            frame_start = time.monotonic()
            now_ns = time.monotonic_ns()
            state, error = receiver.snapshot() if receiver else (None, None)
            update_measured_joints(viewer, state, error, now_ns)
            if motion:
                motion.update(state, now_ns)
            measured = state.position if state else initial
            # Sending arm sliders must not change the gripper's commanded hold.
            target = tuple(viewer.ui_float(f"q{joint}") for joint in range(6)) + (
                state.command_position[6] if state else initial[6],)
            if measured != last_measured:
                measured_gpu.upload(measured)
                viewer.set_robot_joint_state(measured_gpu, stream=0)
                last_measured = measured
            if target != last_target:
                target_gpu.upload(target)
                viewer.set_robot_joint_trajectory(target_gpu, stream=0)
                last_target = target
            buttons = {key: viewer.consume_ui_button(key) for key in ("stop", "reset_fault", "send", "home", "open", "close")}
            if any(buttons.values()):
                try:
                    if error:
                        raise ValueError(error)
                    apply_action(motion, state, target[:6], buttons,
                                 viewer.ui_float("speed"), viewer.ui_float("duration"), home=home)
                    result = motion.status
                except (ValueError, OSError, RuntimeError) as problem:
                    result = str(problem)
                    if motion and isinstance(problem, (OSError, RuntimeError)):
                        motion.blocked = f"Command delivery unconfirmed: {problem}; inspect daemon"
            if state:
                state_name = STATE_NAMES[state.controller_state] if 0 <= state.controller_state < len(STATE_NAMES) else str(state.controller_state)
                age_ms = (now_ns - state.sample_monotonic_ns) / 1e6
                viewer.set_ui_text("state", f"{state_name}; fault {state.fault_code}; age {age_ms:.0f} ms; disable mask {state.disable_unconfirmed_mask}")
                for joint in range(6):
                    error_mrad = 1000 * (state.command_position[joint] - state.position[joint])
                    viewer.set_ui_text(f"measured{joint}", f"{state.position[joint]:+.3f} rad / {error_mrad:+.1f} mrad")
                viewer.set_ui_text("gripper_state", f"{state.position[6]:+.4f} m / {state.effort[6]:+.2f} Nm")
                try:
                    fresh_state(state, now_ns)
                except ValueError as problem:
                    error = error or str(problem)
            if motion and (motion.blocked or result.startswith(("Sent ", "Accepted ", "Executing "))):
                result = motion.blocked or motion.status
            viewer.set_ui_text("status", error or result)
            if extension:
                extension.update(viewer)
            frames += 1
            if args.frames and frames >= args.frames:
                if args.screenshot:
                    from PIL import Image
                    args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(viewer.capture_rgba()).save(args.screenshot)
                break
            time.sleep(max(0.0, 1.0 / 30.0 - (time.monotonic() - frame_start)))
    print("Viewer closed. No disable sent: the separate controller finishes its move and holds.")


def main() -> int:
    try:
        run(parse_args())
    except KeyboardInterrupt:
        print("Viewer interrupted. Controller remains independent; no motor disable requested.")
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"motion viewer: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
