#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline motion UI policy tests and integration with the explicitly fake daemon."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "yam_controller/tools"))

from controller_tools import stop_controller, wait_for_socket
from motion_viewer import (
    apply_action,
    copy_text,
    load_home,
    measured_joint_list,
    update_measured_joints,
)
from yam_controller.motion_client import (
    GRIPPER_OPEN_M,
    MotionClient,
    StateReceiver,
    fresh_state,
)
from yam_controller.yam_controller_client import (
    ControlMode,
    JointState,
    YamControllerClient,
)

EXECUTABLE = sys.argv.pop(1) if len(sys.argv) > 1 else None


def state_at(now_ns):
    return JointState(
        sequence=1, sample_monotonic_ns=now_ns,
        accepted_command_sequence=7, applied_command_sequence=7,
        position=(0.01,) * 6 + (0.0,), velocity=(0.0,) * 7, effort=(0.0,) * 7,
        command_position=(0.0,) * 7, command_velocity=(0.0,) * 7,
        command_effort=(0.0,) * 7, controller_state=1, active_control_mode=0,
        fault_code=0, command_age_ns=0,
    )


class RecordingClient:
    def __init__(self):
        self.commands = []

    def send_cubic_bspline(self, **command):
        self.commands.append(command)

    def send_sampled_trajectory(self, **command):
        self.commands.append(command)

    def send_fault_reset(self, **command):
        self.commands.append(command)


class FaultResetTest(unittest.TestCase):
    def test_acknowledged_reset_clears_local_block_without_motion(self):
        client = RecordingClient()
        motion = MotionClient(client, enabled=True)
        motion.blocked = "Controller stopped"
        state = replace(state_at(100), controller_state=5, fault_code=7)
        seq = motion.reset_fault(state, 101)
        self.assertEqual(client.commands, [{"sequence": seq, "generated_monotonic_ns": 101}])
        motion.update(state, 102)
        self.assertTrue(motion.reset_pending)
        motion.update(replace(state, controller_state=1, fault_code=0,
                              applied_command_sequence=seq), 103)
        self.assertFalse(motion.reset_pending)
        self.assertIsNone(motion.pending)
        self.assertIsNone(motion.blocked)
        self.assertEqual(len(client.commands), 1)

    def test_reset_is_explicit_fresh_soft_stop_only(self):
        for enabled, state, now in [
            (False, replace(state_at(100), controller_state=5, fault_code=7), 101),
            (True, state_at(100), 101),
            (True, replace(state_at(100), controller_state=6, fault_code=4), 101),
            (True, replace(state_at(100), controller_state=5, fault_code=7), 1_000_000_000),
        ]:
            client = RecordingClient()
            with self.assertRaises(ValueError):
                MotionClient(client, enabled=enabled).reset_fault(state, now)
            self.assertFalse(client.commands)

    def test_reset_timeout_does_not_retry(self):
        client = RecordingClient()
        motion = MotionClient(client, enabled=True)
        state = replace(state_at(100), controller_state=5, fault_code=7)
        motion.reset_fault(state, 101)
        motion.update(state, 1_000_000_102)
        self.assertFalse(motion.reset_pending)
        self.assertIn("Reset not applied", motion.blocked)
        self.assertEqual(len(client.commands), 1)


class JointCopyTest(unittest.TestCase):
    class Viewer:
        def __init__(self, *buttons):
            self.buttons = set(buttons)
            self.text = {}

        def consume_ui_button(self, key):
            clicked = key in self.buttons
            self.buttons.discard(key)
            return clicked

        def set_ui_text(self, key, value):
            self.text[key] = value

    def test_measured_not_commanded_arm_and_gripper_order(self):
        state = replace(state_at(100), position=(.1, -.2, .3, -.4, .5, -.6, -.035))
        self.assertEqual(measured_joint_list(state),
                         "[0.100000, -0.200000, 0.300000, -0.400000, 0.500000, -0.600000]")
        viewer = self.Viewer("copy_all")
        with patch("motion_viewer.copy_text") as copy:
            update_measured_joints(viewer, state, None, 101)
        copy.assert_called_once_with(measured_joint_list(state, include_gripper=True))
        self.assertEqual(viewer.text["measured_gripper"], "-0.035000")
        self.assertEqual(viewer.text["measured_freshness"], "Live measured feedback")
        self.assertIn("last in m", viewer.text["copy_status"])

    def test_copy_last_received_state_is_explicitly_stale(self):
        state = state_at(100)
        viewer = self.Viewer("copy_arm")
        with patch("motion_viewer.copy_text") as copy:
            update_measured_joints(viewer, state, "disconnected", 1_000_000_100)
        copy.assert_called_once_with(measured_joint_list(state))
        self.assertIn("STALE", viewer.text["measured_freshness"])
        self.assertIn("STALE snapshot", viewer.text["copy_status"])

    def test_no_feedback_or_invalid_positions_cannot_copy(self):
        for state in (None, replace(state_at(100), position=(float("nan"),) * 7)):
            viewer = self.Viewer("copy_arm")
            with patch("motion_viewer.copy_text") as copy:
                update_measured_joints(viewer, state, None, 101)
            copy.assert_not_called()
            self.assertEqual(viewer.text["measured_array"], "Unavailable")

    def test_updates_without_click_do_not_touch_clipboard(self):
        viewer = self.Viewer()
        with patch("motion_viewer.copy_text") as copy:
            update_measured_joints(viewer, state_at(100), None, 101)
        copy.assert_not_called()

    def test_clipboard_failure_is_visible_not_a_motion_error(self):
        viewer = self.Viewer("copy_arm")
        with patch("motion_viewer.copy_text", side_effect=RuntimeError("no display")):
            update_measured_joints(viewer, state_at(100), None, 101)
        self.assertEqual(viewer.text["copy_status"], "Copy failed: no display")

    def test_desktop_clipboard_command_has_no_shell_and_bounded_wait(self):
        with patch("motion_viewer.shutil.which", return_value="/usr/bin/xclip"),\
             patch("motion_viewer.subprocess.run") as run:
            run.return_value.returncode = 0
            copy_text("[0.1, 0.2]")
        self.assertEqual(run.call_args.args[0], ["/usr/bin/xclip", "-selection", "clipboard"])
        self.assertEqual(run.call_args.kwargs["input"], b"[0.1, 0.2]")
        self.assertEqual(run.call_args.kwargs["timeout"], 2)
        self.assertNotIn("shell", run.call_args.kwargs)


class MotionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.client = RecordingClient()
        self.motion = MotionClient(self.client, enabled=True)
        self.now = time.monotonic_ns()
        self.state = state_at(self.now)
        self.target = (0.2,) * 6 + (0.0,)

    def test_home_fixed_speed_duration_and_preserved_gripper(self):
        state = replace(self.state, command_position=(0.01,) * 6 + (-0.02,))
        apply_action(self.motion, state, (0.4,) * 6,
                     dict(stop=False, send=False, home=True, open=False, close=False),
                     0.6, 4.0, home=self.target[:6])
        command = self.client.commands[-1]
        self.assertEqual(command["control_points"][-1], list(self.target[:6]) + [-0.02])
        self.assertEqual(command["speed_scale"], 0.25)
        self.assertEqual(command["knot_dt_s"], 0.25)

    def test_home_missing_stale_read_only_or_too_far_sends_nothing(self):
        buttons = dict(stop=False, send=False, home=True, open=False, close=False)
        for state, home, enabled in (
                (self.state, None, True),
                (replace(self.state, sample_monotonic_ns=0), self.target[:6], True),
                (self.state, self.target[:6], False),
                (self.state, (0.6,) * 6, True)):
            with self.subTest(home=home, enabled=enabled), self.assertRaises(ValueError):
                apply_action(MotionClient(self.client, enabled=enabled), state, (0.0,) * 6,
                             buttons, 0.25, home=home)
        self.assertEqual(self.client.commands, [])

    def test_home_ambiguous_actions_rejected_and_stop_has_priority(self):
        buttons = dict(stop=False, send=True, home=True, open=False, close=False)
        with self.assertRaisesRegex(ValueError, "Multiple"):
            apply_action(self.motion, self.state, self.target[:6], buttons,
                         0.25, home=self.target[:6])
        self.assertEqual(self.client.commands, [])
        buttons["stop"] = True
        apply_action(self.motion, self.state, self.target[:6], buttons,
                     0.25, home=self.target[:6])
        self.assertEqual(self.client.commands[-1]["control_mode"], ControlMode.STOP)

    def test_home_file_roundtrip_and_validation(self):
        data = dict(version=1, joint_names=[f"joint{i}" for i in range(1, 7)],
                    units="rad", position=list(self.target[:6]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "home.json"
            with self.assertRaises(FileNotFoundError):
                load_home(path)
            path.write_text(json.dumps(data))
            self.assertEqual(load_home(path), self.target[:6])
            for bad in ([], {**data, "version": 2}, {**data, "units": "degrees"},
                        {**data, "joint_names": list(reversed(data["joint_names"]))},
                        {**data, "position": [0.0] * 7},
                        *({**data, "position": [q] + [0.0] * 5}
                          for q in (float("nan"), float("inf"), True, "0", 5.0))):
                path.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_home(path)
            path.write_text("invalid json")
            with self.assertRaises(ValueError):
                load_home(path)

    def test_read_only_and_connect_never_send(self):
        motion = MotionClient(self.client)
        motion.update(self.state, self.now)
        self.assertEqual(self.client.commands, [])
        with self.assertRaisesRegex(ValueError, "Read-only"):
            motion.send_target(self.state, self.target, 0.25, self.now)
        with self.assertRaisesRegex(ValueError, "Read-only"):
            motion.stop(self.state, self.now)
        self.assertEqual(self.client.commands, [])

    def test_commanded_start_rest_endpoints_and_full_validity(self):
        seq = self.motion.send_target(self.state, self.target, 0.1, self.now)
        command = self.client.commands[-1]
        self.assertGreater(seq, 7)
        self.assertEqual(command["control_points"][:3], [list(self.state.command_position)] * 3)
        self.assertEqual(command["control_points"][3:], [list(self.target)] * 4)
        duration_ns = int(4 * command["knot_dt_s"] / command["speed_scale"] * 1e9)
        self.assertGreater(command["valid_until_monotonic_ns"], command["start_monotonic_ns"] + duration_ns)
        with self.assertRaisesRegex(ValueError, "applied"):
            self.motion.send_target(self.state, self.target, 0.25, self.now)

    def test_sampled_plan_preserves_states_and_requires_holding_start(self):
        position = [list(self.state.command_position), [0.01] * 6 + [0.0]]
        velocity = [[0.0] * 7, [0.0] * 7]
        acceleration = [[0.0] * 7, [0.0] * 7]
        sequence = self.motion.send_sampled_trajectory(
            self.state,
            position,
            velocity,
            acceleration,
            [0.2],
            0.5,
            self.now,
        )
        command = self.client.commands[-1]
        self.assertGreater(sequence, self.state.applied_command_sequence)
        self.assertEqual(command["position"], position)
        self.assertEqual(command["velocity"], velocity)
        self.assertEqual(command["acceleration"], acceleration)
        self.assertEqual(command["segment_dt_s"], [0.2])
        self.assertEqual(command["speed_scale"], 0.5)

        for invalid_state, message in (
            (replace(self.state, controller_state=2), "Holding"),
            (replace(self.state, command_position=(0.1,) + (0.0,) * 6), "stale"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                MotionClient(self.client, enabled=True).send_sampled_trajectory(
                    invalid_state,
                    position,
                    velocity,
                    acceleration,
                    [0.2],
                    0.5,
                    self.now,
                )

    def test_bad_targets_and_feedback_send_nothing(self):
        for value in (float("nan"), float("inf"), 0.501, -3.3):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.motion.send_target(self.state, (value,) + self.target[1:], 0.25, self.now)
        for scale in (0, 0.09, 1.01, float("nan")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                self.motion.send_target(self.state, self.target, scale, self.now)
        for invalid in (None, replace(self.state, fault_code=7),
                        replace(self.state, controller_state=3),
                        replace(self.state, sample_monotonic_ns=self.now - 251_000_000),
                        replace(self.state, sample_monotonic_ns=self.now + 1)):
            with self.subTest(state=invalid), self.assertRaises(ValueError):
                self.motion.send_target(invalid, self.target, 0.25, self.now)
        self.assertEqual(self.client.commands, [])

    def test_half_radian_arm_moves_and_full_gripper_range(self):
        target = (0.5,) * 6 + (0.0,)
        self.motion.send_target(self.state, target, 0.25, self.now)
        self.assertEqual(self.client.commands[-1]["control_points"][-1], list(target))
        motion = MotionClient(self.client, enabled=True)
        motion.send_target(self.state, (0.0,) * 6 + (-0.045,), 1., self.now, duration_s=.5)
        motion = MotionClient(self.client, enabled=True)
        opened = replace(self.state, command_position=(0.0,) * 6 + (-0.0455,))
        motion.send_target(opened, (0.0,) * 7, 1., self.now, duration_s=.5)
        motion = MotionClient(self.client, enabled=True)
        with self.assertRaisesRegex(ValueError, "soft limits"):
            motion.send_target(self.state, (0.0,) * 6 + (-0.046,), 1., self.now)

    def test_acknowledged_is_not_completed(self):
        seq = self.motion.send_target(self.state, self.target, 0.25, self.now)
        accepted = replace(self.state, accepted_command_sequence=seq)
        self.motion.update(accepted, self.now + 100_000_000)
        self.assertEqual(self.motion.pending, seq)
        tracking = replace(accepted, applied_command_sequence=seq, controller_state=2)
        self.motion.update(tracking, self.now + 200_000_000)
        self.assertEqual(self.motion.pending, seq)
        self.motion.update(replace(tracking, controller_state=1), self.now + 9_000_000_000)
        self.assertIsNone(self.motion.pending)

    def test_missing_ack_latches_and_never_retries(self):
        self.motion.send_target(self.state, self.target, 0.25, self.now)
        self.motion.update(self.state, self.now + 1_100_000_000)
        self.assertIn("not acknowledged", self.motion.blocked)
        with self.assertRaises(ValueError):
            self.motion.send_target(state_at(self.now + 2_000_000_000), self.target, 0.25, self.now + 2_000_000_000)
        self.assertEqual(len(self.client.commands), 1)

    def test_buttons_do_not_mix_gripper_and_unsent_arm_edits(self):
        buttons = dict(stop=False, send=False, open=True, close=False)
        apply_action(self.motion, self.state, self.target[:6], buttons, 0.25)
        self.assertEqual(self.client.commands[-1]["control_points"][-1], [0.0] * 6 + [GRIPPER_OPEN_M])
        self.assertEqual(self.client.commands[-1]["knot_dt_s"], .5 / 4)
        # STOP has priority over simultaneous button clicks and a pending move.
        buttons.update(stop=True, send=True)
        apply_action(self.motion, self.state, self.target[:6], buttons, 0.25)
        self.assertEqual(self.client.commands[-1]["control_mode"], ControlMode.STOP)
        self.assertNotIn("control_points", self.client.commands[-1])

    def test_ambiguous_buttons_send_nothing(self):
        with self.assertRaisesRegex(ValueError, "Multiple"):
            apply_action(self.motion, self.state, self.target[:6],
                         dict(stop=False, send=True, open=True, close=False), 0.25)
        self.assertEqual(self.client.commands, [])

    def test_send_arm_preserves_gripper_and_close_preserves_arm(self):
        state = replace(self.state, command_position=(0.01,) * 6 + (-0.02,))
        apply_action(self.motion, state, self.target[:6],
                     dict(stop=False, send=True, open=False, close=False), 0.25)
        self.assertEqual(self.client.commands[-1]["control_points"][-1], list(self.target[:6]) + [-0.02])
        motion = MotionClient(self.client, enabled=True)
        apply_action(motion, state, self.target[:6],
                     dict(stop=False, send=False, open=False, close=True), 0.25)
        self.assertEqual(self.client.commands[-1]["control_points"][-1], [0.01] * 6 + [0.0])
        self.assertEqual(self.client.commands[-1]["knot_dt_s"], .5 / 4)

    def test_retarget_after_application_without_waiting_for_completion(self):
        seq = self.motion.send_target(self.state, self.target, 0.6, self.now)
        tracking = replace(self.state, controller_state=2,
                           accepted_command_sequence=seq, applied_command_sequence=seq,
                           command_position=(0.02,) * 6 + (0.0,))
        next_seq = self.motion.send_target(tracking, (0.0,) * 7, 0.6, self.now)
        self.assertGreater(next_seq, seq)
        self.assertEqual(self.client.commands[-1]["control_points"][0], list(tracking.command_position))

    def test_completion_timeout_blocks_an_accepted_but_unapplied_command(self):
        seq = self.motion.send_target(self.state, self.target, 0.6, self.now)
        self.motion.update(replace(self.state, accepted_command_sequence=seq), self.now + 7_000_000_000)
        self.assertIn("completion unconfirmed", self.motion.blocked)

    def test_receiver_retains_latest_state_and_reports_disconnect(self):
        first, second = self.state, replace(self.state, sequence=2)

        class DisconnectedClient:
            states = iter((first, second))

            def recv_state(self):
                try:
                    return next(self.states)
                except StopIteration:
                    raise RuntimeError("disconnected")

        receiver = StateReceiver(DisconnectedClient())
        try:
            deadline = time.monotonic() + 1
            while receiver.snapshot()[1] is None and time.monotonic() < deadline:
                time.sleep(0.001)
            state, error = receiver.snapshot()
            self.assertEqual(state, second)
            self.assertIn("connection lost", error)
        finally:
            receiver.close()


@unittest.skipUnless(EXECUTABLE, "Pass the fake-capable controller executable")
class FakeControllerTest(unittest.TestCase):
    def test_move_stop_reconnect_and_complete(self):
        with tempfile.TemporaryDirectory(prefix="yam-motion-ui-test-") as directory:
            path = Path(directory) / "control.sock"
            with tempfile.TemporaryFile() as log:
                process = subprocess.Popen([EXECUTABLE, "--fake", "--socket", str(path)], stdout=log, stderr=log)
                try:
                    wait_for_socket(process, path, 3.0)
                    with YamControllerClient(str(path), timeout_s=0.1) as client:
                        receiver = StateReceiver(client)
                        try:
                            state = self.wait_state(receiver, lambda s: s.controller_state == 1)
                            motion = MotionClient(client, enabled=True)
                            target = (0.02,) + state.command_position[1:]
                            # 50 ms from a sampled 4 ms tick lands halfway
                            # between ticks. Avoid testing scheduler phase at
                            # the exact lateness boundary in a non-RT fixture.
                            seq = motion.send_target(state, target, 0.6,
                                                     now_ns=state.sample_monotonic_ns)
                            state = self.wait_state(receiver, lambda s: s.applied_command_sequence == seq and s.controller_state == 2)
                            stop_seq = motion.stop(state, now_ns=state.sample_monotonic_ns)
                            self.wait_state(receiver, lambda s: s.applied_command_sequence == stop_seq and s.controller_state == 1)
                        finally:
                            receiver.close()
                    # Reconnecting neither resets sequence numbers nor sends a move.
                    with YamControllerClient(str(path), timeout_s=0.1) as client:
                        receiver = StateReceiver(client)
                        try:
                            state = self.wait_state(receiver, lambda s: s.controller_state == 1)
                            self.assertEqual(state.applied_command_sequence, stop_seq)
                            motion = MotionClient(client, enabled=True)
                            seq = motion.send_target(state, (0.0,) + state.command_position[1:], 0.6,
                                                     now_ns=state.sample_monotonic_ns)
                            self.assertGreater(seq, stop_seq)
                            state = self.wait_state(receiver, lambda s: s.applied_command_sequence == seq and s.controller_state == 1)
                            motion.update(state, time.monotonic_ns())
                            self.assertIsNone(motion.pending)
                        finally:
                            receiver.close()
                    # Viewer disconnect does not disable or terminate the daemon.
                    self.assertIsNone(process.poll())
                finally:
                    stop_controller(process)

    def wait_state(self, receiver, predicate):
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            state, error = receiver.snapshot()
            self.assertIsNone(error)
            if state:
                fresh_state(state, time.monotonic_ns())
                if predicate(state):
                    return state
            time.sleep(0.01)
        self.fail(f"Timed out waiting for fake controller: {receiver.snapshot()}")


if __name__ == "__main__":
    unittest.main()
