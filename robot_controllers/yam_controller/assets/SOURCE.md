<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Robot asset dependencies and deployment configuration

`../tools/download_assets.py` retrieves the following upstream files. Their exact
URLs, sizes, and SHA-256 hashes are recorded in [robot_sources.json](robot_sources.json).
Upstream robot assets are not stored in this source tree.

| Dependency | Pinned source | Prepared use |
| --- | --- | --- |
| I2RT YAM model and linear gripper | [5b72c472](https://github.com/i2rt-robotics/i2rt/tree/5b72c47239bd056d0fa6c1a39edeb0537c89443c/i2rt/robot_models/arm/yam/v1) | Base URDF, gripper housing, and cropped carriages |
| I2RT arm meshes | [f68b07f9](https://github.com/i2rt-robotics/i2rt/tree/f68b07f9ccf47dbd33b0b2db17f9e8fa0ac5621e/i2rt/robot_models/arm/yam/assets) | `base.stl`, `link1.stl` through `link5.stl` for arm collision geometry |
| MuJoCo Menagerie I2RT YAM | [da76818e](https://github.com/google-deepmind/mujoco_menagerie/tree/da76818e269b82289eba39808e2fb91d679d6994/i2rt_yam) | Ten split arm visual meshes |

Both upstream projects supply MIT licenses. The preparation script downloads
them into the external output directory and preserves those terms for upstream
and derived robot assets. NVIDIA-authored preparation code, parameter overrides,
and custom fingertip geometry use Apache-2.0.

## NVIDIA deployment adaptations

- `yam_overrides.json` specifies deployment joint-frame, inertial, axis, and
  limit overrides, visual/collision placement, and the gripper mimic relationship
  applied to the downloaded I2RT URDF. Unchanged model fields
  are read from the pinned upstream source.
- `yam_custom_fingers.xml` contains the NVIDIA custom fingertip links, joints,
  and tool frames, without the upstream robot model.
- Gripper carriage meshes are sliced at CAD z=-0.15451 m without capping the
  underside, which meets the custom mounting interface.
- Assembled NVIDIA fingertip meshes under `assets/robot_cad_flat_toe_20261110/`
  are copied into the prepared model alongside their source records and license.

Each prepared directory records its inputs, recipe identity, and output hashes
in `manifest.json`. Generated models and downloaded meshes remain outside this
repository. Changing a dependency revision or deployment parameter requires
rebuilding the controller model and downstream robot artifacts.
