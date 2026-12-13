#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the canonical YAM visual for Viz with the gripper joint unlocked."""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--viz-root", "--robot-viz-root", dest="viz_root", type=Path,
                        default=Path(__file__).resolve().parents[3] / "robot_viz",
                        help="Path to the independent robot_viz project in curobo_deploy")
    parser.add_argument("--curobo-root", type=Path,
                        default=Path(__file__).resolve().parents[4] / "curobo_dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import yaml

    source = args.robot_config.resolve()
    config = yaml.safe_load(source.read_text())
    kinematics = config["kinematics"]
    names = [f"joint{i}" for i in range(1, 8)]
    if kinematics["cspace"]["joint_names"] != names:
        raise ValueError("Expected the canonical seven-joint YAM configuration")
    # Do not alter the shared planning config, which intentionally locks joint7.
    kinematics["lock_joints"] = {}
    for key in ("urdf_path", "asset_root_path"):
        path = Path(kinematics[key]).expanduser()
        if not path.is_absolute():
            path = source.parent / path
        if not path.exists():
            raise FileNotFoundError(f"{key} does not exist: {path}")
        kinematics[key] = str(path.resolve())
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    resolved = output.with_suffix(".resolved.yml")
    resolved.write_text(yaml.safe_dump(config, sort_keys=False))
    subprocess.run([
        sys.executable, str(args.viz_root.resolve() / "tools/export_robot.py"),
        str(resolved), str(output), "--curobo-root", str(args.curobo_root.resolve()),
    ], check=True)


if __name__ == "__main__":
    main()
