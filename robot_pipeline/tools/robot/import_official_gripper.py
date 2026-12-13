# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage official i2rt gripper hardware without its replaceable stock fingers.

Run against the unmodified yam/v1 source at 5b72c47239bd056d0fa6c1a39edeb0537c89443c.
The existing custom assembly removes stock material below CAD z=-0.15451 m.
This preserves that interface, with the official carriage mesh above the cut.
"""
import argparse
import shutil
from pathlib import Path

import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_assets", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for name in ("gripper.stl", "tip_left.stl", "tip_right.stl"):
        if not (args.source_assets / name).is_file():
            raise ValueError(f"Missing official source mesh: {name}")
    args.destination.mkdir(parents=True, exist_ok=True)
    outputs = [args.destination/name for name in ("gripper.stl", "tip_left_mount.stl", "tip_right_mount.stl")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite existing imported parts")
    shutil.copyfile(args.source_assets/"gripper.stl", outputs[0])
    for side, output in zip(("left", "right"), outputs[1:]):
        mesh = trimesh.load_mesh(args.source_assets/f"tip_{side}.stl")
        # Plane slicing preserves crossing triangles at the mount interface;
        # the open underside is covered by the custom finger mount, as before.
        mount = mesh.slice_plane([0, 0, -.15451], [0, 0, 1], cap=False)
        if len(mount.faces) == 0 or mount.bounds[0, 2] < -.154511:
            raise ValueError("Invalid carriage crop")
        mount.export(output)
        print(f"{output}: {len(mount.faces)} triangles, bounds={mount.bounds.tolist()}")


if __name__ == "__main__":
    main()
