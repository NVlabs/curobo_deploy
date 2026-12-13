#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import signal
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SKIP = 77


def test_shutdown(calibration) -> None:
    for code in (0, 7, 4, -signal.SIGKILL):
        for already_exited in (False, True):
            process = Mock()
            process.poll.return_value = code if already_exited else None
            process.wait.return_value = code
            if code == 0:
                assert calibration.stop_controller(process) == 0
            else:
                try:
                    calibration.stop_controller(process)
                except RuntimeError as error:
                    assert f"exit code {code}" in str(error)
                else:
                    raise AssertionError("unclean controller exit was accepted")
            if already_exited:
                process.send_signal.assert_not_called()
            else:
                process.send_signal.assert_called_once_with(signal.SIGINT)

    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("controller", 3), 0]
    assert calibration.stop_controller(process) == 0
    process.terminate.assert_called_once()
    process.kill.assert_not_called()
    process.wait.side_effect = [
        subprocess.TimeoutExpired("controller", 3),
        subprocess.TimeoutExpired("controller", 2),
        -signal.SIGKILL,
    ]
    try:
        calibration.stop_controller(process)
    except RuntimeError as error:
        assert "required SIGKILL" in str(error)
    else:
        raise AssertionError("forced kill was accepted as confirmed disable")
    process.kill.assert_called_once()


def test_cleanup_results(calibration, np) -> None:
    """Run main's full scheduling/finalization path with deterministic I/O.

    Fit math has a separate synthetic oracle below. Here every fit passes so
    only cleanup can prevent success and validation-argument publication.
    """
    for failed_return, exit_code, acquisition_failure, tracking_lag in (
        (False, 0, False, 0.), (True, 0, False, 0.),
        (False, 7, False, 0.), (True, 7, False, 0.),
        (False, 0, True, 0.), (False, 0, False, .0431),
        (False, 0, False, .15),
    ):
        process = Mock()
        process.poll.return_value = None
        events = []

        def finish(_timeout=None, **_kwargs):
            events.append("disable")
            process.poll.return_value = exit_code
            return exit_code

        process.wait.side_effect = finish

        class Client:
            def __init__(self, *_args, **_kwargs):
                self.position = [0.0] * 7
                self.command_position = self.position.copy()
                self.sequence = 0
                self.commands = 0
                self.tracking = False

            def send_cubic_bspline(self, **command):
                self.commands += 1
                if acquisition_failure and self.commands == 1:
                    raise RuntimeError("injected acquisition failure")
                # After the last joint returns to center, final cleanup
                # requests the recorded startup pose, which can fail.
                if self.commands == 8 and failed_return:
                    raise RuntimeError("injected final return failure")
                self.position = list(command["control_points"][-1])
                events.append(tuple(self.position))
                self.command_position = self.position.copy()
                self.position[5] -= tracking_lag
                if self.commands == 7 and tracking_lag == 0.:
                    self.position[5] += .01
                    self.command_position[5] += .01
                self.sequence = command["sequence"]
                self.tracking = True

            def recv_state(self):
                state = SimpleNamespace(
                    controller_state=2 if self.tracking else 1,
                    fault_code=0,
                    applied_command_sequence=self.sequence,
                    sample_monotonic_ns=self.sequence,
                    position=tuple(self.position),
                    velocity=(.1,) * 7,
                    effort=(0.0,) * 7,
                    command_position=tuple(self.command_position),
                    command_effort=(.1,) * 7,
                )
                self.tracking = False
                return state

            def close(self):
                pass

        def pairs(_positive, _negative, joint, velocity, _min_samples):
            summary = calibration.PairSummary(joint, velocity, 12, velocity, 0, .1, 0, 0, True, ())
            return np.array([velocity] * 12), np.array([.1] * 12), np.zeros(12), summary

        with tempfile.TemporaryDirectory(prefix="yam-friction-cleanup-test-") as directory:
            output = Path(directory)
            args = SimpleNamespace(
                output_dir=output, controller=Path("unused-controller"),
                friction_slope=15.0, fake=True, startup_timeout=1,
                center_offset_rad=.2, joints=[5], velocity_levels=[.1, .2],
                travel_rad=.1, reposition_velocity=.2, settle=0,
                return_tolerance_rad=.03, trim_fraction=.25, min_samples=4,
            )
            sys.path.insert(0, str(Path(calibration.__file__).resolve().parents[1]))
            with (
                patch.object(calibration, "parse_args", return_value=args),
                patch.object(calibration.subprocess, "Popen", return_value=process),
                patch.object(calibration, "wait_for_socket"),
                patch("yam_controller_client.YamControllerClient", Client),
                patch.object(calibration, "select_steady_samples", side_effect=lambda samples, *_: samples),
                patch.object(calibration, "sweep_quality_reasons", return_value=[]),
                patch.object(calibration, "pair_directions", side_effect=pairs),
                patch.object(calibration, "fit_nonnegative_friction", return_value={
                    "coulomb_nm": .1, "viscous_nm_per_rad_s": .1,
                    "rmse_nm": 0, "condition_number": 2, "r_squared": 1,
                }),
                patch.object(calibration, "plot_results"),
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
            ):
                result_code = calibration.main()
            result = json.loads((output / "results.json").read_text())
            success = (not failed_return and exit_code == 0
                       and not acquisition_failure and tracking_lag < .1)
            assert result_code == (0 if success else 1), result
            assert result["completed"] == success
            assert result["quality_pass"] == success
            assert result["controller_exit_code"] == exit_code
            assert result["returned_to_calibration_center"] == acquisition_failure
            assert result["returned_to_startup_pose"] == (
                not acquisition_failure and not failed_return and tracking_lag < .1)
            if result["returned_to_startup_pose"]:
                assert events[-1] == "disable"
                # Startup target must be commanded before shutdown, even when
                # a later bounded correction is needed to remove static lag.
                assert (0.,) * 7 in events[:-1]
                assert "final_return_startup" in (output / "samples.csv").read_text()
            assert (output / "validation_args.txt").exists() == success
            assert (output / "validation_blocked.txt").exists() == (not success)
            assert (output / "failure.json").exists() == (not success)
            assert (output / "samples.csv").exists()
            process.send_signal.assert_called_once_with(signal.SIGINT)
            if not success:
                assert not result["recommended_validation_controller_args"]
                if failed_return:
                    assert "injected final return failure" in result["error"]
                if exit_code == 7:
                    assert "motor disable unconfirmed" in result["error"]
                if acquisition_failure:
                    assert "injected acquisition failure" in result["error"]


def main() -> int:
    try:
        import numpy as np
    except ModuleNotFoundError:
        print("SKIP: NumPy is unavailable")
        return SKIP

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import friction_calibration
    from friction_calibration import Sample, fit_nonnegative_friction, pair_directions

    test_shutdown(friction_calibration)
    test_cleanup_results(friction_calibration, np)

    # A stationary joint between bursts must not become a valid fast sweep
    # merely because the selection step discards its zero-velocity samples.
    for moving_fraction in (1., .15):
        samples = []
        q = .1
        for index in range(200):
            moving = index % 20 < round(20 * moving_fraction)
            v = .02 / moving_fraction if moving else 0.
            q += v * .01
            samples.append(Sample(
                "sweep", 2, 1, .02, 2, 0, 1, index * 10_000_000,
                (0., 0., q, 0., 0., 0., 0.),
                (0., 0., v, 0., 0., 0., 0.), (0.,) * 7,
                (0.,) * 7, (0.,) * 7))
        reasons = friction_calibration.sweep_quality_reasons(
            samples, 2, 1, 0., .2, .25, .02)
        assert bool(reasons) == (moving_fraction < 1.)
        if reasons:
            assert any("stick-slip" in reason for reason in reasons)

    target = [.2] * 6 + [0.]
    measured = target.copy()
    measured[2] -= .0431
    corrected = friction_calibration.corrected_reposition_target(
        target, measured, target, .03)
    assert abs(corrected[2] - .23) < 1.e-12
    assert all(corrected[j] == target[j] for j in (0, 1, 3, 4, 5, 6))
    try:
        friction_calibration.corrected_reposition_target(
            target, measured, [.26] * 6 + [0.], .03)
    except RuntimeError as error:
        assert "bound" in str(error)
    else:
        raise AssertionError("unbounded reposition bias was accepted")

    slope = 15.0
    coulomb = 0.31
    viscous = 0.42
    paired_velocity_parts = []
    paired_torque_parts = []
    for level in (0.03, 0.08, 0.16, 0.24):
        positive = []
        negative = []
        for index, position in enumerate(np.linspace(0.2, 0.8, 40)):
            gravity = 1.2 + 0.4 * float(position)
            friction = coulomb * np.tanh(slope * level) + viscous * level
            common = dict(
                phase="test",
                joint=2,
                target_velocity_rad_s=level,
                state=2,
                fault=0,
                sequence=1,
                monotonic_ns=index,
                position=(0.0, 0.0, float(position), 0.0, 0.0, 0.0, 0.0),
                command_position=(0.0,) * 7,
                effort=(0.0,) * 7,
                include_fit=True,
            )
            positive.append(
                Sample(
                    direction=1,
                    velocity=(0.0, 0.0, level, 0.0, 0.0, 0.0, 0.0),
                    command_effort=(
                        0.0,
                        0.0,
                        gravity + friction,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    **common,
                )
            )
            negative.append(
                Sample(
                    direction=-1,
                    velocity=(0.0, 0.0, -level, 0.0, 0.0, 0.0, 0.0),
                    command_effort=(
                        0.0,
                        0.0,
                        gravity - friction,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    **common,
                )
            )
        velocity, torque, even, summary = pair_directions(
            positive, negative, 2, level, min_samples=12
        )
        expected_gravity = np.asarray(
            [1.2 + 0.4 * q for q in np.linspace(0.2, 0.8, 40)]
        )
        assert np.max(np.abs(even - expected_gravity)) < 1e-12
        assert abs(summary.mean_velocity_rad_s - level) < 1e-12
        paired_velocity_parts.append(velocity)
        paired_torque_parts.append(torque)

    fit = fit_nonnegative_friction(
        np.concatenate(paired_velocity_parts),
        np.concatenate(paired_torque_parts),
        slope,
    )
    assert abs(fit["coulomb_nm"] - coulomb) < 1e-10
    assert abs(fit["viscous_nm_per_rad_s"] - viscous) < 1e-10
    assert fit["rmse_nm"] < 1e-10
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
