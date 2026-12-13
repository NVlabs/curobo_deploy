<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Static obstacles and mapping display

Native pick/place uses the [SceneFields depth/segmentation bundle](../../API.md#shared-scenefields-perception).
The static seed and display controls below apply to its mapping path.

## Static table

Run `tools/mapping/export_static_table.py --artifacts /path/to/artifacts/mapper/single --deployment-json /path/to/bundle/deployment.json` on the deployment GPU. It uses SceneFields' Python primitive
stamper once, exporting `static_table.tsdf`. Pass that file with `--static-table`.
Only use this calibrated table in the robot-base coordinate frame.

The table is 0.74 × 1.67 × 0.05 m, centered at `(0.34, -0.24, -0.055)` m.
The same static seed includes one vertical 5 × 5 cm tripod post. Its X/Y center
comes from the applied `robot_from_camera` translation. It spans Z from the
table obstacle's top (−0.03 m) to the camera height. Geometry is defined once
in `tools/mapping/static_obstacles.json`; the exporter and RGB preview use it.
`static_table.tsdf` contains both cuboids. Geometry is clipped to the
configured single-camera grid. Regenerate the static seed after applying a new
camera calibration; `--output` selects the seed destination and
`--obstacles-output` records the resolved collision cuboids for validation.

The native mapper loads the static channel before any integration and restores
it on Reset Map. It does not decay. Existing static/dynamic SDF combination feeds
raycasting, voxel extraction, and ESDF. The table uses environment semantics,
not robot/object instance labels. No live Python geometry work is required.

`tools/mapping/check_static_table.py` checks occupied geometry and the
robot-excluded ESDF before and after empty integrations and reset.

## Display and base mask

Pick/place rotates each RGB pane by the multiple of 90 degrees that points
projected robot-base gravity nearest image down, selecting landscape or portrait
from calibration. Masks, boxes and editable detection regions follow that rotation;
recordings and perception inputs keep their native camera coordinates. A camera
looking vertically has no gravity-defined image roll and keeps native landscape.

The voxel display cap defaults to 2,000,000 (not the TSDF block capacity).
View → Robot → Robot spheres (X-ray) shows orange wire spheres from the measured
joint-state perception FK buffers. These are nominal robot spheres, without the
perception radius padding or attached-object spheres. It does not change
planning collisions, depth, or object picking, and stages only GPU-to-GPU data.

The extra robot-base RGB mask cuboid is centered in X/Y, with bounds
`[-.10,.10] × [-.15,.15] × [0,.18]` m (20 × 30 × 18 cm).
The deployment planner's collision activation distance is 1 cm; ESDF resolution
remains 2 cm. Activation distance is a soft collision-cost margin, not a promise
of that much clearance on the real robot.
