#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automatically identify YAM arm joint friction through the C++ controller.

The controller owns CAN, the 250 Hz loop, safety checks, filtering, and motor
disable.  This process only schedules bounded one-joint trajectories and fits
the direction-paired measurements.  Identification always launches the
controller with friction compensation disabled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from controller_tools import (
    ARM_DOF,
    DOF,
    HOLDING,
    SOFT_MAX,
    SOFT_MIN,
    TRACKING,
    corrected_reposition_target,
    max_arm_position_error,
    stop_controller,
    wait_for_socket,
)


@dataclass
class Sample:
    phase: str
    joint: int
    direction: int
    target_velocity_rad_s: float
    state: int
    fault: int
    sequence: int
    monotonic_ns: int
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    effort: tuple[float, ...]
    command_position: tuple[float, ...]
    command_effort: tuple[float, ...]
    include_fit: bool = False


@dataclass
class PairSummary:
    joint: int
    target_velocity_rad_s: float
    paired_samples: int
    mean_velocity_rad_s: float
    velocity_std_rad_s: float
    mean_friction_nm: float
    friction_std_nm: float
    mean_even_torque_nm: float
    quality_pass: bool
    quality_reasons: tuple[str, ...]


def interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def trajectory_duration(distance_rad: float, peak_velocity_rad_s: float) -> float:
    """Duration for this clamped cubic's requested peak source speed.

    With [start]*3 + [target]*3 control points, the peak cubic velocity is
    0.75*distance/knot_dt and there are three knot spans.
    """
    return max(0.4, 2.25 * abs(distance_rad) / peak_velocity_rad_s)


def trajectory_points(start: Sequence[float], target: Sequence[float]) -> list[list[float]]:
    # This is the commissioned clamped-cubic shape: zero endpoint velocity and
    # acceleration, subsequently retimed to quintic segments in C++.
    points = [list(start) for _ in range(3)]
    points.extend(list(target) for _ in range(3))
    return points


def fit_nonnegative_friction(
    velocity_rad_s: np.ndarray,
    friction_nm: np.ndarray,
    slope: float,
) -> dict[str, float]:
    """Fit Fc*tanh(slope*v) + Fv*v with a two-variable NNLS solve."""
    velocity = np.asarray(velocity_rad_s, dtype=float)
    torque = np.asarray(friction_nm, dtype=float)
    if velocity.size < 2 or torque.shape != velocity.shape:
        raise ValueError("at least two paired velocity/torque samples are required")
    matrix = np.column_stack((np.tanh(slope * velocity), velocity))
    candidates = [np.zeros(2, dtype=float)]
    unconstrained, *_ = np.linalg.lstsq(matrix, torque, rcond=None)
    if np.all(unconstrained >= 0.0):
        candidates.append(unconstrained)
    for column in range(2):
        basis = matrix[:, column]
        denominator = float(basis @ basis)
        coefficient = max(0.0, float(basis @ torque) / denominator) if denominator else 0.0
        candidate = np.zeros(2, dtype=float)
        candidate[column] = coefficient
        candidates.append(candidate)
    coefficient = min(
        candidates,
        key=lambda value: float(np.sum(np.square(matrix @ value - torque))),
    )
    prediction = matrix @ coefficient
    residual = torque - prediction
    total = float(np.sum(np.square(torque - np.mean(torque))))
    residual_sum = float(np.sum(np.square(residual)))
    return {
        "coulomb_nm": float(coefficient[0]),
        "viscous_nm_per_rad_s": float(coefficient[1]),
        "rmse_nm": float(np.sqrt(np.mean(np.square(residual)))),
        "r_squared": 1.0 - residual_sum / total if total > 0.0 else 0.0,
        "condition_number": float(np.linalg.cond(matrix)),
    }


def _sorted_unique(samples: Sequence[Sample], joint: int) -> tuple[np.ndarray, ...]:
    ordered = sorted(samples, key=lambda sample: sample.position[joint])
    position = np.asarray([sample.position[joint] for sample in ordered])
    velocity = np.asarray([sample.velocity[joint] for sample in ordered])
    command_effort = np.asarray([sample.command_effort[joint] for sample in ordered])
    unique_position, indices = np.unique(position, return_index=True)
    return unique_position, velocity[indices], command_effort[indices]


def pair_directions(
    positive: Sequence[Sample],
    negative: Sequence[Sample],
    joint: int,
    target_velocity_rad_s: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, PairSummary]:
    """Pair estimated command torque at equal q so gravity cancels."""
    q_positive, v_positive, tau_positive = _sorted_unique(positive, joint)
    q_negative, v_negative, tau_negative = _sorted_unique(negative, joint)
    if min(q_positive.size, q_negative.size) < min_samples:
        raise RuntimeError(
            f"J{joint} {target_velocity_rad_s:g} rad/s has too few steady samples"
        )
    overlap_min = max(float(q_positive[0]), float(q_negative[0]))
    overlap_max = min(float(q_positive[-1]), float(q_negative[-1]))
    if overlap_max <= overlap_min:
        raise RuntimeError(
            f"J{joint} {target_velocity_rad_s:g} rad/s directions do not overlap"
        )
    count = min(q_positive.size, q_negative.size)
    grid = np.linspace(overlap_min, overlap_max, count)
    plus_velocity = np.interp(grid, q_positive, v_positive)
    minus_velocity = np.interp(grid, q_negative, v_negative)
    plus_command_torque = np.interp(grid, q_positive, tau_positive)
    minus_command_torque = np.interp(grid, q_negative, tau_negative)
    paired_velocity = 0.5 * (np.abs(plus_velocity) + np.abs(minus_velocity))
    paired_friction = 0.5 * (plus_command_torque - minus_command_torque)
    even_torque = 0.5 * (plus_command_torque + minus_command_torque)
    achieved = float(np.mean(paired_velocity))
    if achieved < 0.35 * target_velocity_rad_s:
        raise RuntimeError(
            f"J{joint} requested {target_velocity_rad_s:g} rad/s but only "
            f"achieved {achieved:.4f} rad/s"
        )
    velocity_std = float(np.std(paired_velocity))
    friction_mean = float(np.mean(paired_friction))
    friction_std = float(np.std(paired_friction))
    quality_reasons: list[str] = []
    speed_ratio = achieved / target_velocity_rad_s
    if not 0.5 <= speed_ratio <= 1.5:
        quality_reasons.append(f"achieved/requested velocity ratio is {speed_ratio:.2f}")
    if velocity_std > max(0.01, 0.35 * achieved):
        quality_reasons.append("paired velocity scatter is too high")
    if friction_std > max(0.10, abs(friction_mean)):
        quality_reasons.append("paired torque scatter is too high")
    summary = PairSummary(
        joint=joint,
        target_velocity_rad_s=target_velocity_rad_s,
        paired_samples=int(count),
        mean_velocity_rad_s=achieved,
        velocity_std_rad_s=velocity_std,
        mean_friction_nm=friction_mean,
        friction_std_nm=friction_std,
        mean_even_torque_nm=float(np.mean(even_torque)),
        quality_pass=not quality_reasons,
        quality_reasons=tuple(quality_reasons),
    )
    return paired_velocity, paired_friction, even_torque, summary


def select_steady_samples(
    samples: Sequence[Sample],
    joint: int,
    direction: int,
    start_rad: float,
    target_rad: float,
    trim_fraction: float,
    target_velocity_rad_s: float,
) -> list[Sample]:
    distance = target_rad - start_rad
    minimum_velocity = max(0.005, 0.25 * target_velocity_rad_s)
    selected: list[Sample] = []
    for sample in samples:
        progress = (sample.position[joint] - start_rad) / distance
        velocity = sample.velocity[joint]
        include = (
            trim_fraction <= progress <= 1.0 - trim_fraction
            and direction * velocity > minimum_velocity
            and sample.state == TRACKING
            and sample.fault == 0
        )
        sample.include_fit = include
        if include:
            selected.append(sample)
    return selected


def sweep_quality_reasons(
    samples: Sequence[Sample], joint: int, direction: int,
    start_rad: float, target_rad: float, trim_fraction: float,
    target_velocity_rad_s: float,
) -> list[str]:
    """Check the complete central sweep before discarding stationary samples.

    Selecting only direction-matched nonzero velocity turns stick-slip into
    an apparently fast steady sweep. Position change over elapsed time is an
    independent check on both firmware velocity and selection bias.
    """
    interior = [s for s in samples if s.state == TRACKING and s.fault == 0
                and trim_fraction <= (s.position[joint] - start_rad) /
                (target_rad - start_rad) <= 1.0 - trim_fraction]
    if len(interior) < 2:
        return ["too few central-sweep samples"]
    timestamps = np.asarray([s.monotonic_ns for s in interior], dtype=np.int64)
    dt = np.diff(timestamps).astype(float) * 1.e-9
    if np.any(dt <= 0):
        return ["non-increasing sweep timestamps"]
    q = np.asarray([s.position[joint] for s in interior])
    v = np.asarray([s.velocity[joint] for s in interior])
    elapsed = float(np.sum(dt))
    net_speed = direction * float(q[-1] - q[0]) / elapsed
    moving = direction * v[:-1] > max(.005, .25 * target_velocity_rad_s)
    moving_fraction = float(np.sum(dt[moving])) / elapsed
    reasons = []
    if moving_fraction < .8:
        reasons.append(f"stick-slip: moving for only {moving_fraction:.0%} of central sweep")
    if not .5 <= net_speed / target_velocity_rad_s <= 1.5:
        reasons.append(f"position/time speed is {net_speed:.4f} rad/s")
    return reasons


def write_raw_csv(path: Path, samples: Sequence[Sample]) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "phase",
                "joint",
                "direction",
                "target_velocity_rad_s",
                "include_fit",
                "state",
                "fault",
                "sequence",
                "monotonic_ns",
            ]
            + [f"q{joint}_rad" for joint in range(DOF)]
            + [f"v{joint}_rad_s" for joint in range(DOF)]
            + [f"effort{joint}_nm" for joint in range(DOF)]
            + [f"command_effort{joint}_nm" for joint in range(DOF)]
            + [f"q_des{joint}_rad" for joint in range(DOF)]
        )
        for sample in samples:
            writer.writerow(
                [
                    sample.phase,
                    sample.joint,
                    sample.direction,
                    f"{sample.target_velocity_rad_s:.12g}",
                    int(sample.include_fit),
                    sample.state,
                    sample.fault,
                    sample.sequence,
                    sample.monotonic_ns,
                ]
                + [f"{value:.12g}" for value in sample.position]
                + [f"{value:.12g}" for value in sample.velocity]
                + [f"{value:.12g}" for value in sample.effort]
                + [f"{value:.12g}" for value in sample.command_effort]
                + [f"{value:.12g}" for value in sample.command_position]
            )


def plot_results(
    path: Path,
    paired: dict[int, tuple[np.ndarray, np.ndarray]],
    fits: dict[int, dict[str, Any]],
    slope: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    for joint, axis in enumerate(axes.flat):
        if joint not in paired:
            axis.set_visible(False)
            continue
        velocity, torque = paired[joint]
        fit = fits[joint]
        axis.scatter(velocity, torque, s=8, alpha=0.35, label="direction-paired")
        fit_velocity = np.linspace(0.0, max(float(np.max(velocity)), 0.01), 200)
        fit_torque = fit["coulomb_nm"] * np.tanh(slope * fit_velocity) + fit[
            "viscous_nm_per_rad_s"
        ] * fit_velocity
        axis.plot(fit_velocity, fit_torque, color="black", label="nonnegative fit")
        axis.set_title(
            f"J{joint}: Fc={fit['coulomb_nm']:.3f} Nm, "
            f"Fv={fit['viscous_nm_per_rad_s']:.3f} Nm/(rad/s)"
        )
        axis.set_xlabel("|velocity| (rad/s)")
        axis.set_ylabel("odd estimated command torque (Nm)")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.suptitle("YAM automatic friction calibration")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify arm friction with bounded forward/reverse C++ trajectories"
    )
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--can", default="can0")
    parser.add_argument("--joints", type=int, nargs="+", default=list(range(ARM_DOF)))
    parser.add_argument(
        "--velocity-levels",
        type=float,
        nargs="+",
        default=[0.02, 0.04, 0.06, 0.10, 0.15, 0.20],
    )
    parser.add_argument(
        "--travel-rad",
        type=float,
        default=0.2,
        help="total sweep travel centered on the staging pose (default: 0.2)",
    )
    parser.add_argument("--center-offset-rad", type=float, default=0.2)
    parser.add_argument("--reposition-velocity", type=float, default=0.08)
    parser.add_argument("--trim-fraction", type=float, default=0.25)
    parser.add_argument("--settle", type=float, default=0.5)
    parser.add_argument("--friction-slope", type=float, default=15.0)
    parser.add_argument("--min-samples", type=int, default=12)
    parser.add_argument("--return-tolerance-rad", type=float, default=0.03)
    parser.add_argument("--startup-timeout", type=float, default=15.0)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--supported", action="store_true")
    parser.add_argument("--no-gripper-calibration", action="store_true")
    parser.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.controller.is_file():
        parser.error(f"controller executable does not exist: {args.controller}")
    if len(set(args.joints)) != len(args.joints) or any(
        joint < 0 or joint >= ARM_DOF for joint in args.joints
    ):
        parser.error("--joints must contain unique arm joints in 0..5")
    if any(
        not math.isfinite(value) or not 0.005 <= value <= 0.3
        for value in args.velocity_levels
    ):
        parser.error("velocity levels must be finite and in [0.005, 0.3] rad/s")
    if len(set(args.velocity_levels)) < 2:
        parser.error("at least two distinct velocity levels are required")
    if not 0.02 <= args.travel_rad <= 0.3:
        parser.error("--travel-rad must be in [0.02, 0.3]")
    if (
        not math.isfinite(args.center_offset_rad)
        or not -0.5 <= args.center_offset_rad <= 0.5
    ):
        parser.error("--center-offset-rad must be finite and in [-0.5, 0.5]")
    if not 0.01 <= args.reposition_velocity <= 0.2:
        parser.error("--reposition-velocity must be in [0.01, 0.2] rad/s")
    if not 0.1 <= args.trim_fraction < 0.45:
        parser.error("--trim-fraction must be in [0.1, 0.45)")
    if args.settle < 0.0 or args.startup_timeout <= 0.0 or args.min_samples < 4:
        parser.error("invalid settle, startup timeout, or minimum sample count")
    if not 0.005 <= args.return_tolerance_rad <= 0.1:
        parser.error("--return-tolerance-rad must be in [0.005, 0.1]")
    if not math.isfinite(args.friction_slope) or args.friction_slope <= 0.0:
        parser.error("--friction-slope must be finite and positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}")
    if not args.fake and not (args.arm and args.supported):
        parser.error("real hardware requires both --arm and --supported")
    return args


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source_root))
    from yam_controller_client import YamControllerClient

    all_samples: list[Sample] = []
    pair_summaries: list[PairSummary] = []
    paired_by_joint: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    fit_by_joint: dict[int, dict[str, Any]] = {}
    completed = False
    failure_message: str | None = None
    interrupted = False
    cleanup_errors: list[str] = []
    returned_to_calibration_center = False
    returned_to_startup_pose = False
    controller_exit_code: int | None = None

    with tempfile.TemporaryDirectory(prefix="yam-friction-cal-") as directory:
        socket_path = Path(directory) / "control.sock"
        command = [
            str(args.controller),
            "--socket",
            str(socket_path),
            "--friction-scale",
            "0",
            "--friction-slope",
            str(args.friction_slope),
        ]
        if args.fake:
            command.append("--fake")
        else:
            command.extend(["--can", args.can, "--arm", "--strict-rt"])
            if args.no_gripper_calibration:
                command.append("--no-gripper-calibration")
        process = subprocess.Popen(command, start_new_session=True)
        client: YamControllerClient | None = None
        startup_position: list[float] | None = None
        calibration_center: list[float] | None = None
        sequence = 1

        def capture(state: Any, phase: str, joint: int, direction: int, speed: float) -> Sample:
            sample = Sample(
                phase=phase,
                joint=joint,
                direction=direction,
                target_velocity_rad_s=speed,
                state=state.controller_state,
                fault=state.fault_code,
                sequence=state.applied_command_sequence,
                monotonic_ns=state.sample_monotonic_ns,
                position=tuple(state.position),
                velocity=tuple(state.velocity),
                effort=tuple(state.effort),
                command_position=tuple(state.command_position),
                command_effort=tuple(state.command_effort),
            )
            all_samples.append(sample)
            return sample

        def run_leg(
            phase: str,
            start: Sequence[float],
            target: Sequence[float],
            duration_s: float,
            joint: int,
            direction: int,
            speed: float,
        ) -> list[Sample]:
            nonlocal sequence
            assert client is not None
            now_ns = time.monotonic_ns()
            current_sequence = sequence
            sequence += 1
            # The daemon hands off from its outgoing reference. Use that same
            # reference for the source spline, including after a correction;
            # measured tracking lag must not pull the other joints' commands.
            points = trajectory_points(client.recv_state().command_position, target)
            client.send_cubic_bspline(
                sequence=current_sequence,
                control_points=points,
                knot_dt_s=duration_s / float(len(points) - 3),
                speed_scale=1.0,
                generated_monotonic_ns=now_ns,
                start_monotonic_ns=now_ns + 50_000_000,
                valid_until_monotonic_ns=now_ns
                + int((duration_s + args.settle + 2.0) * 1.0e9),
            )
            leg_samples: list[Sample] = []
            tracking_seen = False
            completed_at: float | None = None
            deadline = time.monotonic() + duration_s + args.settle + 3.0
            while time.monotonic() < deadline:
                state = client.recv_state()
                sample = capture(state, phase, joint, direction, speed)
                if state.fault_code != 0:
                    raise RuntimeError(
                        f"{phase} faulted with controller fault {state.fault_code}"
                    )
                if (
                    state.applied_command_sequence == current_sequence
                    and state.controller_state == TRACKING
                ):
                    tracking_seen = True
                    leg_samples.append(sample)
                if (
                    tracking_seen
                    and state.applied_command_sequence == current_sequence
                    and state.controller_state == HOLDING
                    and completed_at is None
                ):
                    completed_at = time.monotonic()
                if completed_at is not None and time.monotonic() - completed_at >= args.settle:
                    break
            if not tracking_seen or completed_at is None:
                raise RuntimeError(f"{phase} did not enter and complete tracking")
            return leg_samples

        def move_to(target: Sequence[float], phase: str, joint: int) -> None:
            assert client is not None
            state = client.recv_state()
            start = list(state.command_position)
            distance = max(abs(a - b) for a, b in zip(start, target, strict=True))
            measured_error = max_arm_position_error(state.position, target)
            if distance < 1.0e-4 and measured_error <= args.return_tolerance_rad:
                return
            duration = trajectory_duration(distance, args.reposition_velocity)
            run_leg(phase, start, target, duration, joint, 0, 0.0)
            final = client.recv_state()
            capture(final, f"{phase}_verification", joint, 0, 0.0)
            maximum_error = max_arm_position_error(final.position, target)
            # Repeating the same reference cannot overcome static friction.
            # Correct at most twice, retaining the original measured target
            # and requiring actual improvement after each bounded correction.
            for attempt in range(2):
                if maximum_error <= args.return_tolerance_rad:
                    break
                corrected = corrected_reposition_target(
                    target, final.position, final.command_position, args.return_tolerance_rad)
                print(f"  {phase}: correcting {maximum_error:.4f} rad endpoint error "
                      f"(attempt {attempt + 1}/2)")
                correction_distance = max(abs(a - b) for a, b in zip(
                    final.command_position, corrected, strict=True))
                run_leg(f"{phase}_correction{attempt + 1}", final.command_position,
                        corrected, trajectory_duration(correction_distance, args.reposition_velocity),
                        joint, 0, 0.)
                final = client.recv_state()
                capture(final, f"{phase}_correction_verification", joint, 0, 0.)
                previous_error = maximum_error
                maximum_error = max_arm_position_error(final.position, target)
                if maximum_error >= previous_error - .001:
                    break
            if maximum_error > args.return_tolerance_rad:
                raise RuntimeError(
                    f"{phase} ended {maximum_error:.4f} rad from its target, above "
                    f"the {args.return_tolerance_rad:.4f} rad tolerance"
                )

        try:
            wait_for_socket(process, socket_path, args.startup_timeout)
            client = YamControllerClient(str(socket_path), timeout_s=2.0)
            initial = client.recv_state()
            if initial.fault_code != 0:
                raise RuntimeError(f"controller started with fault {initial.fault_code}")
            startup_position = list(initial.position)
            calibration_center = startup_position.copy()
            for joint in range(ARM_DOF):
                calibration_center[joint] += args.center_offset_rad
                if not SOFT_MIN[joint] <= calibration_center[joint] <= SOFT_MAX[joint]:
                    raise RuntimeError(
                        f"J{joint} calibration center {calibration_center[joint]:.4f} "
                        f"exceeds soft limits [{SOFT_MIN[joint]:.4f}, "
                        f"{SOFT_MAX[joint]:.4f}]"
                    )
            recovery = {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "startup_position_rad": startup_position,
                "calibration_center_position_rad": calibration_center,
                "center_offset_rad": args.center_offset_rad,
                "controller_command": command,
                "friction_enabled_during_identification": False,
            }
            (args.output_dir / "recovery.json").write_text(
                json.dumps(recovery, indent=2) + "\n", encoding="utf-8"
            )
            print(
                "startup_position_rad="
                + ",".join(f"{value:.9f}" for value in startup_position)
            )
            print(
                "calibration_center_rad="
                + ",".join(f"{value:.9f}" for value in calibration_center)
            )
            print(f"recovery={args.output_dir / 'recovery.json'}")
            move_to(calibration_center, "move_to_calibration_center", -1)

            half_travel = 0.5 * args.travel_rad
            for joint in args.joints:
                lower = calibration_center[joint] - half_travel
                upper = calibration_center[joint] + half_travel
                if lower < SOFT_MIN[joint] or upper > SOFT_MAX[joint]:
                    raise RuntimeError(
                        f"J{joint} calibration interval [{lower:.4f}, {upper:.4f}] "
                        f"exceeds soft limits [{SOFT_MIN[joint]:.4f}, {SOFT_MAX[joint]:.4f}]"
                    )
                start = calibration_center.copy()
                target = calibration_center.copy()
                start[joint] = lower
                target[joint] = upper
                for velocity in args.velocity_levels:
                    print(f"calibrating J{joint} at +/-{velocity:g} rad/s")
                    move_to(start, f"J{joint}_v{velocity:g}_reposition", joint)
                    duration = trajectory_duration(args.travel_rad, velocity)
                    positive = run_leg(
                        f"J{joint}_v{velocity:g}_positive",
                        start,
                        target,
                        duration,
                        joint,
                        1,
                        velocity,
                    )
                    negative = run_leg(
                        f"J{joint}_v{velocity:g}_negative",
                        target,
                        start,
                        duration,
                        joint,
                        -1,
                        velocity,
                    )
                    sweep_reasons = []
                    for label, samples, direction, begin, end in (
                        ("positive", positive, 1, lower, upper),
                        ("negative", negative, -1, upper, lower),
                    ):
                        sweep_reasons.extend(f"{label}: {reason}" for reason in sweep_quality_reasons(
                            samples, joint, direction, begin, end, args.trim_fraction, velocity))
                    if sweep_reasons:
                        pair_summaries.append(PairSummary(
                            joint, velocity, 0, 0., 0., 0., 0., 0., False, tuple(sweep_reasons)))
                        print("  rejected: " + "; ".join(sweep_reasons))
                        continue
                    positive_fit = select_steady_samples(
                        positive,
                        joint,
                        1,
                        lower,
                        upper,
                        args.trim_fraction,
                        velocity,
                    )
                    negative_fit = select_steady_samples(
                        negative,
                        joint,
                        -1,
                        upper,
                        lower,
                        args.trim_fraction,
                        velocity,
                    )
                    try:
                        paired_velocity, paired_torque, _even, summary = pair_directions(
                            positive_fit, negative_fit, joint, velocity, args.min_samples)
                    except RuntimeError as error:
                        for sample in positive_fit + negative_fit:
                            sample.include_fit = False
                        pair_summaries.append(PairSummary(
                            joint, velocity, 0, 0., 0., 0., 0., 0., False, (str(error),)))
                        print(f"  rejected: {error}")
                        continue
                    pair_summaries.append(summary)
                    if not summary.quality_pass:
                        for sample in positive_fit + negative_fit:
                            sample.include_fit = False
                        print("  rejected: " + "; ".join(summary.quality_reasons))
                        continue
                    old_velocity, old_torque = paired_by_joint.get(
                        joint, (np.empty(0), np.empty(0))
                    )
                    paired_by_joint[joint] = (
                        np.concatenate((old_velocity, paired_velocity)),
                        np.concatenate((old_torque, paired_torque)),
                    )
                    print(
                        f"  achieved={summary.mean_velocity_rad_s:.4f} rad/s "
                        f"odd_torque={summary.mean_friction_nm:.4f} +/- "
                        f"{summary.friction_std_nm:.4f} Nm"
                    )
                move_to(calibration_center, f"J{joint}_return_center", joint)

            for joint, (velocity, torque) in paired_by_joint.items():
                fit = fit_nonnegative_friction(
                    velocity, torque, args.friction_slope
                )
                accepted_levels = sorted({summary.target_velocity_rad_s
                    for summary in pair_summaries if summary.joint == joint and summary.quality_pass})
                fit_reasons = []
                if len(accepted_levels) < 2:
                    fit_reasons.append("at least two accepted velocity levels are required")
                fit["accepted_velocity_levels_rad_s"] = accepted_levels
                noise_limit = max(0.08, 0.75 * float(np.median(np.abs(torque))))
                if fit["rmse_nm"] > noise_limit:
                    fit_reasons.append(
                        f"fit RMSE {fit['rmse_nm']:.4f} Nm exceeds "
                        f"{noise_limit:.4f} Nm"
                    )
                if fit["condition_number"] > 200.0:
                    fit_reasons.append("Coulomb/viscous fit is poorly conditioned")
                calibrated_max_velocity = max(accepted_levels)
                modeled_torque_at_max = fit["coulomb_nm"] * math.tanh(
                    args.friction_slope * calibrated_max_velocity
                ) + fit["viscous_nm_per_rad_s"] * calibrated_max_velocity
                if modeled_torque_at_max < 0.01:
                    fit_reasons.append("identified friction magnitude is below 0.01 Nm")
                fit["quality_pass"] = not fit_reasons
                fit["quality_reasons"] = sorted(set(fit_reasons))
                fit_by_joint[joint] = fit
            completed = True
        except KeyboardInterrupt:
            print(
                "interrupted; attempting calibration-center return before disable",
                file=sys.stderr,
            )
            failure_message = "interrupted"
            interrupted = True
        except Exception as error:
            failure_message = str(error)
        finally:
            # A completed acquisition returns to its recorded starting pose.
            # Interrupted/failed acquisitions retain the established staging
            # recovery target, since their trajectory may not have completed.
            return_pose = startup_position if completed else calibration_center
            return_label = "startup pose" if completed else "calibration center"
            if (
                client is not None
                and return_pose is not None
                and process.poll() is None
            ):
                try:
                    move_to(return_pose,
                            "final_return_startup" if completed else "final_return_center", -1)
                    if completed:
                        returned_to_startup_pose = True
                        print("returned_to_startup_pose=true")
                    else:
                        returned_to_calibration_center = True
                        print("returned_to_calibration_center=true")
                except (Exception, KeyboardInterrupt) as error:
                    interrupted = interrupted or isinstance(error, KeyboardInterrupt)
                    cleanup_errors.append(
                        f"automatic {return_label} return failed: {error or 'interrupted'}"
                    )
            else:
                cleanup_errors.append(f"{return_label} return could not be verified")
            # Closing IPC must never prevent the daemon shutdown attempt.
            if client is not None:
                try:
                    client.close()
                except (Exception, KeyboardInterrupt) as error:
                    interrupted = interrupted or isinstance(error, KeyboardInterrupt)
                    cleanup_errors.append(f"client close failed: {error or 'interrupted'}")
            try:
                stop_controller(process)
            except (Exception, KeyboardInterrupt) as error:
                interrupted = interrupted or isinstance(error, KeyboardInterrupt)
                cleanup_errors.append(f"controller shutdown failed: {error or 'interrupted'}")
            controller_exit_code = process.poll()
            if cleanup_errors:
                failure_message = "; ".join(
                    ([failure_message] if failure_message else []) + cleanup_errors
                )
            completed = completed and failure_message is None
            if all_samples:
                write_raw_csv(args.output_dir / "samples.csv", all_samples)
            if failure_message is not None:
                (args.output_dir / "failure.json").write_text(
                    json.dumps(
                        {
                            "completed": False,
                            "error": failure_message,
                            "startup_position_rad": startup_position,
                            "calibration_center_position_rad": calibration_center,
                            "sample_count": len(all_samples),
                            "returned_to_calibration_center": returned_to_calibration_center,
                            "returned_to_startup_pose": returned_to_startup_pose,
                            "controller_exit_code": controller_exit_code,
                            "cleanup_errors": cleanup_errors,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

    result = {
        "schema_version": 2,
        "completed": completed,
        "error": failure_message,
        "returned_to_calibration_center": returned_to_calibration_center,
        "returned_to_startup_pose": returned_to_startup_pose,
        "controller_exit_code": controller_exit_code,
        "cleanup_errors": cleanup_errors,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "same-position forward/reverse estimated MIT command-torque pairing",
        "torque_source": "command_effort",
        "raw_motor_effort_used_for_fit": False,
        "model": "Fc*tanh(alpha*velocity)+Fv*velocity",
        "friction_slope": args.friction_slope,
        "startup_position_rad": startup_position,
        "calibration_center_position_rad": calibration_center,
        "center_offset_rad": args.center_offset_rad,
        "joints": args.joints,
        "velocity_levels_rad_s": args.velocity_levels,
        "travel_rad": args.travel_rad,
        "pair_summaries": [asdict(summary) for summary in pair_summaries],
        "fits": {str(joint): fit for joint, fit in fit_by_joint.items()},
    }
    quality_pass = completed and all(
        bool(fit_by_joint.get(joint, {}).get("quality_pass", False)) for joint in args.joints
    )
    result["quality_pass"] = quality_pass
    coulomb = [fit_by_joint.get(joint, {}).get("coulomb_nm", 0.0) for joint in range(ARM_DOF)]
    viscous = [
        fit_by_joint.get(joint, {}).get("viscous_nm_per_rad_s", 0.0)
        for joint in range(ARM_DOF)
    ]
    validation_args = [
        "--friction-scale",
        "0.25",
        "--friction-slope",
        f"{args.friction_slope:.12g}",
        "--friction-velocity-limit",
        f"{min((max(fit['accepted_velocity_levels_rad_s']) for fit in fit_by_joint.values()), default=0.):.12g}",
        "--coulomb-friction",
        *[f"{value:.12g}" for value in coulomb],
        "--viscous-friction",
        *[f"{value:.12g}" for value in viscous],
    ]
    result["recommended_validation_controller_args"] = (
        validation_args if quality_pass else []
    )
    (args.output_dir / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    if quality_pass:
        (args.output_dir / "validation_args.txt").write_text(
            shlex.join(validation_args) + "\n", encoding="utf-8"
        )
    else:
        (args.output_dir / "validation_blocked.txt").write_text(
            (failure_message or "Calibration data did not pass automatic quality gates.")
            + "\nInspect results.json; do not enable friction.\n",
            encoding="utf-8",
        )
    try:
        plot_results(
            args.output_dir / "fit.png",
            {joint: paired_by_joint[joint] for joint in fit_by_joint},
            fit_by_joint,
            args.friction_slope,
        )
    except (ImportError, ModuleNotFoundError) as error:
        print(f"plot unavailable ({error}); JSON and CSV were written", file=sys.stderr)
    print(f"samples={args.output_dir / 'samples.csv'}")
    print(f"results={args.output_dir / 'results.json'}")
    if quality_pass:
        print(f"validation_args={args.output_dir / 'validation_args.txt'}")
        return 0
    print(f"validation_blocked={args.output_dir / 'validation_blocked.txt'}")
    if failure_message:
        print(f"friction calibration failed: {failure_message}", file=sys.stderr)
        return 130 if interrupted else 1
    return 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f"friction calibration failed: {error}", file=sys.stderr)
        raise SystemExit(1)
