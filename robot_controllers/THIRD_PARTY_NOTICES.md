<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Third-party notices

NVIDIA-authored code and documentation are licensed under Apache-2.0.
The following bundled assets retain their upstream MIT terms. Paths below
are relative to the curobo_deploy repository root.

## External robot asset dependencies

I2RT YAM robot models and MuJoCo Menagerie visuals are downloaded separately;
they are not included in this source repository. The preparation script pins
the source revisions and SHA-256 values in
`robot_controllers/yam_controller/assets/robot_sources.json` and retains the
upstream MIT licenses in the prepared external directory. Deployment-specific
parameter and geometry adaptations are described in
`robot_controllers/yam_controller/assets/SOURCE.md`.

## External runtime dependencies

SceneFields, cuRobo, GraspGenX, CUDA, TensorRT, Warp, camera SDKs, and other
separately supplied libraries and model weights retain their own terms.
This source-tree notice is not a complete license inventory for a particular
binary deployment. Preserve the licenses supplied with its dependencies.
