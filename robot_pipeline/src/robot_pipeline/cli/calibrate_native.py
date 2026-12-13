# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera calibration UI for the standalone operator package."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="3D robot-camera calibration")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--controller-socket")
    parser.add_argument(
        "--replay", type=Path, help="Rectified stereo NPZ; never connects hardware"
    )
    parser.add_argument(
        "--replay-joints", type=float, nargs=7, help="Explicit offline joint fixture"
    )
    parser.add_argument(
        "--frames", type=int, default=0, help="Offline frame limit; 0 runs until closed"
    )
    parser.add_argument("--no-present", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args(argv)
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    if args.replay and args.replay_joints is None:
        parser.error(
            "--replay requires --replay-joints; no robot pose is inferred from the images"
        )
    if not args.replay and not args.controller_socket:
        parser.error("Live calibration requires --controller-socket")
    from robot_pipeline.native_calibration_viewer import run

    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
