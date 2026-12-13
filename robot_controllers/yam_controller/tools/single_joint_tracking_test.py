#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a bounded arm-joint trajectory through the production controller."""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from controller_tools import (
    ARM_DOF,
    DOF,
    HOLDING,
    TRACKING,
    corrected_reposition_target,
    max_arm_position_error,
    stop_controller,
    wait_for_socket,
)


def interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def tracking_log_header() -> list[str]:
    columns = ("q{}_rad", "v{}_rad_s", "effort{}_nm", "command_effort{}_nm",
               "q_des{}_rad", "v_des{}_rad_s", "q_error{}_rad",
               "v_error{}_rad_s", "leg_target_q{}_rad")
    return ["t_s", "phase", "state", "fault", "sequence"] + [
        column.format(joint) for column in columns for joint in range(ARM_DOF)
    ]


def tracking_log_row(
    elapsed: float, phase: str, state: Any, target: Sequence[float],
) -> list[Any]:
    positions = state.position[:ARM_DOF]
    velocities = state.velocity[:ARM_DOF]
    command_positions = state.command_position[:ARM_DOF]
    command_velocities = state.command_velocity[:ARM_DOF]
    vectors = (
        positions, velocities, state.effort[:ARM_DOF], state.command_effort[:ARM_DOF],
        command_positions, command_velocities,
        [a - b for a, b in zip(command_positions, positions, strict=True)],
        [a - b for a, b in zip(command_velocities, velocities, strict=True)],
        target[:ARM_DOF],
    )
    return [f"{elapsed:.9f}", phase, state.controller_state, state.fault_code,
            state.applied_command_sequence] + [
        f"{value:.12f}" for vector in vectors for value in vector
    ]


def tracking_metrics(
    phase: str, speed_scale: float, active_joints: Sequence[int],
    errors: Sequence[Sequence[float]], velocities: Sequence[Sequence[float]],
) -> dict[str, Any]:
    return {
        "phase": phase, "speed_scale": speed_scale, "samples": len(errors),
        "joints": {str(joint): {
            "rmse_rad": math.sqrt(sum(e[joint] ** 2 for e in errors) / len(errors)),
            "max_abs_error_rad": max(abs(e[joint]) for e in errors),
            "peak_measured_velocity_rad_s": max(abs(v[joint]) for v in velocities),
        } for joint in active_joints},
    }


def plot_tracking_log(log_path: Path, plot_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with log_path.open(encoding="utf-8", newline="") as log_file:
        rows = list(csv.DictReader(log_file))
    if not rows:
        raise RuntimeError(f"tracking log is empty: {log_path}")

    times = [float(row["t_s"]) for row in rows]
    phases = [row["phase"] for row in rows]
    phase_boundaries = [
        times[index]
        for index in range(1, len(rows))
        if phases[index] != phases[index - 1]
    ]
    figure, axes = plt.subplots(
        DOF - 1,
        3,
        figsize=(15, 16),
        sharex=True,
        constrained_layout=True,
    )
    for joint in range(DOF - 1):
        measured_position = [float(row[f"q{joint}_rad"]) for row in rows]
        command_position = [float(row[f"q_des{joint}_rad"]) for row in rows]
        measured_velocity = [float(row[f"v{joint}_rad_s"]) for row in rows]
        command_velocity = [float(row[f"v_des{joint}_rad_s"]) for row in rows]
        position_error_mrad = [
            1.0e3 * (desired - measured)
            for desired, measured in zip(
                command_position, measured_position, strict=True
            )
        ]

        axes[joint, 0].plot(times, command_position, "--", label="command")
        axes[joint, 0].plot(times, measured_position, label="measured")
        axes[joint, 0].set_ylabel(f"J{joint} (rad)")
        axes[joint, 1].plot(times, position_error_mrad)
        axes[joint, 1].axhline(0.0, color="black", linewidth=0.6)
        axes[joint, 1].set_ylabel("error (mrad)")
        axes[joint, 1].text(
            0.99,
            0.92,
            f"max |e|={max(abs(value) for value in position_error_mrad):.1f} mrad",
            ha="right",
            va="top",
            transform=axes[joint, 1].transAxes,
            fontsize=8,
        )
        axes[joint, 2].plot(times, command_velocity, "--", label="command")
        axes[joint, 2].plot(times, measured_velocity, label="measured")
        axes[joint, 2].set_ylabel("velocity (rad/s)")
        for axis in axes[joint]:
            axis.grid(True, alpha=0.25)
            for boundary in phase_boundaries:
                axis.axvline(boundary, color="black", linestyle=":", linewidth=0.8)

    axes[0, 0].set_title("MIT position command and feedback")
    axes[0, 1].set_title("Position tracking error (command - feedback)")
    axes[0, 2].set_title("MIT velocity command and feedback")
    axes[0, 0].legend(loc="best", fontsize=8)
    axes[0, 2].legend(loc="best", fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("time (s)")
    figure.suptitle(f"YAM arm tracking: {log_path.name}")
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--can", default="can0")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--joint", type=int)
    motion.add_argument("--all-arm", action="store_true")
    motion.add_argument("--sequential-arm", action="store_true")
    parser.add_argument("--delta-rad", type=float, default=0.05)
    parser.add_argument("--deltas-rad", type=float, nargs=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot-output", type=Path)
    parser.add_argument("--knot-dt", type=float, default=0.5)
    parser.add_argument("--speed-scale", type=float, default=0.5)
    parser.add_argument("--speed-scales", type=float, nargs="+")
    parser.add_argument("--coulomb-friction", type=float, nargs=6,
                        help="override the controller's calibrated coefficients")
    parser.add_argument("--friction-scale", type=float,
                        help="override the controller default; use 0 for a baseline")
    parser.add_argument("--friction-slope", type=float, default=15.)
    parser.add_argument("--return-tolerance-rad", type=float, default=.03)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--startup-timeout", type=float, default=12.0)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--supported", action="store_true")
    parser.add_argument("--no-gripper-calibration", action="store_true")
    parser.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.controller.is_file():
        parser.error(f"controller executable does not exist: {args.controller}")
    if args.joint is None and not (args.all_arm or args.sequential_arm):
        args.joint = 5
    if args.joint is not None and (args.joint < 0 or args.joint >= DOF - 1):
        parser.error("--joint must select arm joint 0..5")
    if args.all_arm or args.sequential_arm:
        if args.deltas_rad is None:
            parser.error("arm sweeps require six values in --deltas-rad")
        if any(not 0.0 < abs(value) <= 0.2 for value in args.deltas_rad):
            parser.error("every arm-joint delta must be in [-0.2, 0.2] and nonzero")
        if args.output is None:
            parser.error("--all-arm requires --output for the full state log")
    else:
        if args.deltas_rad is not None:
            parser.error("--deltas-rad requires --all-arm or --sequential-arm")
        if not 0.0 < abs(args.delta_rad) <= 0.2:
            parser.error("absolute --delta-rad must be in (0, 0.2]")
    if args.output is not None and not args.output.parent.is_dir():
        parser.error(f"output directory does not exist: {args.output.parent}")
    if args.output is not None and (
        args.output.exists() or args.output.with_suffix(".summary.json").exists()
    ):
        parser.error("output log or summary already exists")
    if args.plot_output is not None and args.output is None:
        parser.error("--plot-output requires --output")
    if args.output is not None and args.plot_output is None:
        args.plot_output = args.output.with_suffix(".png")
    if args.plot_output is not None:
        if not args.plot_output.parent.is_dir():
            parser.error(
                f"plot output directory does not exist: {args.plot_output.parent}"
            )
        if args.plot_output.exists():
            parser.error(f"plot output already exists: {args.plot_output}")
    if args.knot_dt <= 0.0:
        parser.error("--knot-dt must be positive")
    if not 0.0 < args.speed_scale <= 1.0:
        parser.error("--speed-scale must be in (0, 1]")
    if args.speed_scales is None:
        args.speed_scales = [args.speed_scale]
    if any(not 0. < scale <= 1. for scale in args.speed_scales):
        parser.error("--speed-scales must be in (0, 1]")
    if (any(not math.isfinite(value) or value < 0. for value in (args.coulomb_friction or []))
            or (args.friction_scale is not None and not 0. <= args.friction_scale <= 1.)
            or not math.isfinite(args.friction_slope) or args.friction_slope <= 0.
            or not .005 <= args.return_tolerance_rad <= .1):
        parser.error("invalid friction coefficients, scale, slope, or return tolerance")
    if args.settle < 0.0 or args.startup_timeout <= 0.0:
        parser.error("timeouts must be nonnegative and startup timeout positive")
    if not args.fake and not (args.arm and args.supported):
        parser.error("real hardware requires both --arm and --supported")
    return args


def controller_command(args: argparse.Namespace, socket_path: Path) -> list[str]:
    command = [str(args.controller)]
    if args.fake:
        command.append("--fake")
    else:
        command.extend(["--can", args.can, "--arm", "--strict-rt"])
        if args.no_gripper_calibration:
            command.append("--no-gripper-calibration")
    command.extend(["--socket", str(socket_path)])
    if args.friction_scale is not None:
        command.extend(["--friction-scale", str(args.friction_scale)])
    if args.coulomb_friction is not None:
        command.extend(["--coulomb-friction", *map(str, args.coulomb_friction)])
    command.extend(["--friction-slope", str(args.friction_slope),
                    "--viscous-friction", *(["0"] * ARM_DOF)])
    return command


def main() -> int:
    args = parse_args()
    source_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source_root))
    sys.path.insert(0, str(source_root / "python" / "yam_controller"))
    from yam_controller_client import YamControllerClient

    with tempfile.TemporaryDirectory(prefix="yam-joint-track-") as directory:
        socket_path = Path(directory) / "control.sock"
        command = controller_command(args, socket_path)
        controller = subprocess.Popen(command, start_new_session=True)
        output_file = None
        metrics = []
        returned_to_startup_pose = False
        try:
            if args.output is not None:
                output_file = args.output.open("x", encoding="utf-8", newline="")
            wait_for_socket(controller, socket_path, args.startup_timeout)
            with YamControllerClient(str(socket_path), timeout_s=2.0) as client:
                initial = client.recv_state()
                if initial.fault_code != 0:
                    raise RuntimeError(
                        f"controller started with fault {initial.fault_code}"
                    )

                start = list(initial.position)
                target = start.copy()
                deltas = [0.0] * (DOF - 1)
                if args.all_arm or args.sequential_arm:
                    deltas = list(args.deltas_rad)
                else:
                    deltas[args.joint] = args.delta_rad
                active_joints = [
                    joint for joint, delta in enumerate(deltas) if delta != 0.0
                ]
                for joint in active_joints:
                    target[joint] += deltas[joint]
                planned_duration_s = (
                    4.0 * args.knot_dt / args.speed_scale
                )
                for joint in active_joints:
                    print(
                        f"joint=J{joint} start_rad={start[joint]:.9f} "
                        f"target_rad={target[joint]:.9f} "
                        f"delta_rad={deltas[joint]:.9f}"
                    )
                writer = csv.writer(output_file) if output_file is not None else None
                if writer is not None:
                    writer.writerow(tracking_log_header())
                    print(f"log={args.output}")
                elif len(active_joints) == 1:
                    print(
                        "t_s,phase,position_rad,velocity_rad_s,"
                        "effort_nm,state,fault"
                    )

                test_start_time = time.monotonic()

                def run_leg(
                    phase: str,
                    leg_start: list[float],
                    leg_target: list[float],
                    sequence: int,
                ):
                    errors = []
                    velocities = []
                    # A clamped cubic with three equal control points at each end
                    # starts and ends with zero velocity and acceleration.
                    points = [leg_start.copy() for _ in range(3)]
                    points.extend(leg_target.copy() for _ in range(4))
                    now_ns = time.monotonic_ns()
                    client.send_cubic_bspline(
                        sequence=sequence,
                        control_points=points,
                        knot_dt_s=args.knot_dt,
                        speed_scale=args.speed_scale,
                        generated_monotonic_ns=now_ns,
                        start_monotonic_ns=now_ns + 50_000_000,
                        valid_until_monotonic_ns=now_ns
                        + int((planned_duration_s + args.settle + 2.0) * 1.0e9),
                    )

                    tracking_seen = False
                    completed_at: float | None = None
                    last_print = -1.0
                    final = initial
                    leg_start_time = time.monotonic()
                    deadline = leg_start_time + planned_duration_s + args.settle + 3.0
                    while time.monotonic() < deadline:
                        final = client.recv_state()
                        elapsed = time.monotonic() - test_start_time
                        leg_elapsed = time.monotonic() - leg_start_time
                        if final.fault_code != 0:
                            raise RuntimeError(
                                f"controller faulted with code {final.fault_code}"
                            )
                        if (
                            final.applied_command_sequence == sequence
                            and final.controller_state == TRACKING
                        ):
                            tracking_seen = True
                            errors.append([a - b for a, b in zip(
                                final.command_position[:6], final.position[:6], strict=True)])
                            velocities.append(final.velocity[:6])
                        if (
                            tracking_seen
                            and final.applied_command_sequence == sequence
                            and final.controller_state == HOLDING
                            and completed_at is None
                        ):
                            completed_at = time.monotonic()
                        if writer is not None:
                            writer.writerow(tracking_log_row(elapsed, phase, final, leg_target))
                        if leg_elapsed - last_print >= 0.05:
                            if len(active_joints) == 1:
                                joint = active_joints[0]
                                print(
                                    f"{elapsed:.3f},{phase},"
                                    f"{final.position[joint]:.9f},"
                                    f"{final.velocity[joint]:.9f},"
                                    f"{final.effort[joint]:.9f},"
                                    f"{final.controller_state},{final.fault_code}"
                                )
                            else:
                                print(
                                    f"t_s={elapsed:.3f} phase={phase} "
                                    f"state={final.controller_state} "
                                    f"fault={final.fault_code}"
                                )
                            if output_file is not None:
                                output_file.flush()
                            last_print = leg_elapsed
                        if (
                            completed_at is not None
                            and time.monotonic() - completed_at >= args.settle
                        ):
                            break
                    if not tracking_seen or completed_at is None:
                        raise RuntimeError(
                            f"{phase} trajectory did not enter and complete tracking"
                        )
                    metrics.append(tracking_metrics(
                        phase, args.speed_scale, active_joints, errors, velocities))
                    return final

                sequence = max(1, initial.accepted_command_sequence + 1)
                for scale in args.speed_scales:
                    args.speed_scale = scale
                    planned_duration_s = 4. * args.knot_dt / scale
                    groups = [[j] for j in active_joints] if args.sequential_arm else [active_joints]
                    for group in groups:
                        target = start.copy()
                        for joint in group:
                            target[joint] += deltas[joint]
                        prefix = f"scale{scale:g}_J{'-'.join(map(str, group))}"
                        reference = list(client.recv_state().command_position)
                        outbound_final = run_leg(f"{prefix}_outbound", reference, target, sequence)
                        sequence += 1
                        home_final = run_leg(f"{prefix}_return",
                                             list(outbound_final.command_position), start, sequence)
                        sequence += 1
                        for attempt in range(2):
                            error = max_arm_position_error(home_final.position, start)
                            if error <= args.return_tolerance_rad:
                                break
                            corrected = corrected_reposition_target(
                                start, home_final.position, home_final.command_position,
                                args.return_tolerance_rad)
                            home_final = run_leg(f"{prefix}_return_correction{attempt + 1}",
                                                 list(home_final.command_position), corrected, sequence)
                            sequence += 1
                            if max_arm_position_error(home_final.position, start) >= error - .001:
                                break
                        if max_arm_position_error(home_final.position, start) > args.return_tolerance_rad:
                            raise RuntimeError("return to startup pose failed measured tolerance")
                returned_to_startup_pose = True
                print("returned_to_startup_pose=true")
        except KeyboardInterrupt:
            print("interrupted; disabling controller", file=sys.stderr)
            return 130
        finally:
            try:
                if output_file is not None:
                    output_file.close()
            finally:
                try:
                    stop_controller(controller)
                finally:
                    if args.output is not None:
                        args.output.with_suffix(".summary.json").write_text(json.dumps({
                            "completed": returned_to_startup_pose and controller.returncode == 0,
                            "returned_to_startup_pose": returned_to_startup_pose,
                            "friction_scale": args.friction_scale,
                            "controller_command": command,
                            "coulomb_friction_nm": args.coulomb_friction,
                            "viscous_friction": [0.] * 6,
                            "friction_slope": args.friction_slope,
                            "controller_exit_code": controller.returncode,
                            "tracking_metrics": metrics,
                        }, indent=2) + "\n")
        if controller.returncode not in (0, -signal.SIGINT):
            raise RuntimeError(f"controller exited with code {controller.returncode}")
        if args.output is not None:
            try:
                plot_tracking_log(args.output, args.plot_output)
            except (ImportError, ModuleNotFoundError) as error:
                print(
                    f"plot unavailable ({error}); CSV log remains at {args.output}",
                    file=sys.stderr,
                )
            else:
                print(f"plot={args.plot_output}")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"tracking test failed: {error}", file=sys.stderr)
        raise SystemExit(1)
