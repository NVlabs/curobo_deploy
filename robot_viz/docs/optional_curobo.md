<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Optional cuRobo support

A standalone `robot_viz/` build defaults `VIZ_WITH_CUROBO=OFF`; the deployment
root defaults it to `ON`. An explicit setting overrides either default.
Both configurations provide the same renderer and Python package.

The disabled build excludes cuRobo discovery and linkage. Images, point clouds,
voxels, ESDF slices, generic meshes, spheres, telemetry, controls, capture, and
browser streaming remain available. Robot loading and joint/trajectory calls
report the required build option.

The enabled build uses VIZROB2 assets and cuRobo native GPU FK. Public robot
inputs are joint positions and the robot base pose. `VIZ_CUROBO_ROOT` selects
the cuRobo checkout. `robot_viz.has_curobo()` and `viz::has_curobo()` report the
installed binary's capability without constructing a viewer or initializing CUDA.

Use separate build directories for enabled and disabled configurations:

```bash
cmake -S robot_viz -B build/viz-on -DVIZ_WITH_CUROBO=ON -DVIZ_BUILD_TESTS=ON
cmake --build build/viz-on -j
cmake -S robot_viz -B build/viz-off -DVIZ_WITH_CUROBO=OFF -DVIZ_BUILD_TESTS=ON
cmake --build build/viz-off -j
```

Install the matching viewer package and include the contract-module build
location in `PYTHONPATH` before running `python -m pytest robot_viz/tests`.
GPU tests require a CUDA/OpenGL display context. Their opt-in environment is:

| Variable | Purpose |
| --- | --- |
| `VIZ_TEST_GPU=1` | CUDA/OpenGL rendering tests |
| `VIZ_TEST_SPHERES=1` | Collision-sphere rendering tests |
| `VIZ_TEST_NVENC=1` | NVENC capture tests |
| `VIZ_TEST_ROBOT_ASSET=/path/to/yam.vizrobot` | Target-specific robot rendering fixture |
| `VIZ_EXPECT_CUROBO=0` or `1` | Assert the installed build capability |

The private contract module tests array metadata, producer lifetimes, and asset
parsing without a GPU or display. Robot rendering fixtures require an enabled
build and FK artifacts exported for the test GPU.
