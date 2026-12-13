<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# External YAM robot model

I2RT robot models and MuJoCo Menagerie visuals are external dependencies. This
directory contains the download manifest, NVIDIA deployment configuration, and
NVIDIA custom fingertip meshes. Upstream URDFs and meshes are downloaded into a
separate directory before building the controller or exporting robot artifacts.

From the repository root:

```bash
.venv/bin/python -m pip install 'trimesh>=4,<6'
.venv/bin/python robot_controllers/yam_controller/tools/download_assets.py
```

The default destination is `../robot_assets/robots/yam/`, or
`$ROBOT_ASSETS_ROOT/robots/yam/` when that environment variable is set. CMake
uses the prepared `yam_single.urdf` there by default. For another destination:

```bash
.venv/bin/python robot_controllers/yam_controller/tools/download_assets.py --output /path/to/yam
cmake -S . -B build/full -DYAM_URDF_PATH=/path/to/yam/yam_single.urdf
```

The script checks source file sizes and SHA-256 hashes, stages a complete model,
and publishes the directory only after all referenced meshes are present. It
retains upstream licenses and writes `manifest.json` with source provenance and
output hashes. Repeating the command verifies an existing prepared directory;
an existing directory without matching provenance is preserved and rejected.
Downloads are cached under `$XDG_CACHE_HOME/curobo-deploy/robot-sources`, defaulting
to `~/.cache/curobo-deploy/robot-sources`. Preparation requires no GPU or robot.

## Model and geometry

The downloaded I2RT model is combined with `yam_overrides.json` and
`yam_custom_fingers.xml`. These define deployment joint frames, inertias, limits,
Menagerie visual placement, and the custom gripper/fingertip assembly. The
generated URDF is the input to the controller's fixed CPU dynamics model.
Mesh geometry is used by rendering and planning, rather than the CPU dynamics
generator. See [SOURCE.md](SOURCE.md) for pinned sources and adaptations.

The linear-4310 gripper uses its official housing and carriage geometry. Carriage
meshes are cropped at CAD z=-0.15451 m to meet the custom finger mounts. The
generated model includes the rotated tip frames, jaw mimic, custom mount
rotations, and TPU fingers. Contact tape is visual geometry only.

Keep the prepared model synchronized with the physical assembly. Changes to
joint pivots, inertias, geometry, or encoder conventions require regeneration of
the controller model and downstream FK, planning, and visual artifacts. Rebuild
and restart the controller separately; preparation does not alter a running robot.

For physical parts, use the [printable fingertip kit](../../../hardware/fingertips/README.md).
Manufacturing STLs use millimetres and print placements; the assembled runtime
meshes under `assets/robot_cad_flat_toe_20261110/` use metres. Follow the kit's
print/runtime geometry notes before rebuilding a physical assembly.
