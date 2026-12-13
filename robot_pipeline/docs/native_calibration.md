<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Native camera calibration runtime

The `curobo_calibration_runtime` C++ library and `robot_pipeline._calibration`
binding register a posed robot visual mesh to segmented camera-frame depth points.
They run without Python cuRobo, PyTorch, Python Warp, or SceneFields imports.
Runtime dependencies are CUDA and the matching native `warp.so` mesh/BVH library.

The launcher's **Camera Calibration** button opens the live 3D robot/depth viewer.
It uses this solver for initial registration and the CPU shared multi-pose fit
in `calibration_poses.py` to refine one camera transform across saved poses.

## Use the viewer

Close Pick and Place before opening calibration; both share the camera and one
controller connection. Opening calibration only reads feedback and starts the
camera. Activation remains a separate launcher action.

1. In **Calibration**, adjust the robot detection threshold, mask threshold,
   and dilation. Initial values come from the working Pick and Place settings;
   subsequent calibration adjustments are retained per camera. The live detection
   score and robot-depth point count show which thresholds are accepting points.
   The same settings drive the live overlay and captured points. The camera's
   bundled brightness/contrast settings are reapplied before capture.
2. Choose **Save Pose + Calibrate** while the robot is stationary. Capturing
   clears temporal depth history, settles six frames, records measured joints
   and the posed visual mesh, and fits a candidate without applying it.
3. In **Motion**, adjust the six arm joints, choose **Plan Joint Motion**, and
   inspect the animated preview and blue target. **Execute** sends that exact
   admitted spline. Editing targets/speed, stale or faulted feedback, changed
   references, and motion since preview block execution. The gripper stays at its
   held opening. The fixed collision scene includes the lowered table and tripod
   post plus robot self-collision; keep other obstacles clear.
4. Save additional stationary poses as needed. **Load Next Saved Pose** changes
   targets only; every move still requires a new plan and explicit execution.
5. Inspect the mesh/depth alignment and per-pose maximum RMS, check **I reviewed
   the robot / depth alignment**, then choose **Apply Calibration**. Applying
   backs up the old transform and persists the accepted pose across upgrades.

**Stop / Hold** stays visible above every tab during a move. Closing the viewer
requests a hold for any unfinished motion and leaves the controller running.
**Reset Captures** archives the buffer and clears depth history, preserving the
working camera pose. **Load Saved Captures** checks camera/model/geometry identity.
Use **Find initial camera pose globally** if the supplied pose is unsuitable;
it disables the projected sphere prior and the seeded 8 cm observation filter.
All candidates still require overlap, fitting checks and explicit visual review.
Finite alignment residuals are saved for review without a fixed RMS cutoff.
Applying a candidate still requires successful fitting and explicit confirmation.

## Export and build

Export the original cuRobo unsigned mesh-distance query and reduction kernels
on the build machine. The device JSON may describe another GPU:

```bash
python ../curobo_dev/cpp_runtime/robot/tools/export_calibration.py \
  --device-json /path/to/ada.json --output /path/to/calibration-kernels
cmake --build /path/to/deployment-build --target _calibration
```

Set `WARP_NATIVE_INCLUDE_DIR` when configuring a Python-free C++ build. The
kernel exporter, build headers, and deployed native Warp library must have the
same Warp version. Runtime checks reject mismatched kernel SM and Warp versions.
PyTorch is not needed to export these two kernels. Compile the C++/CUDA library
for the target CPU ABI and GPU architecture using the deployment build settings.

## Call the solver

```python
from robot_pipeline._calibration import PoseCalibration, PoseCalibrationConfig

solver = PoseCalibration('/path/to/calibration-kernels', PoseCalibrationConfig())
result = solver.detect(vertices_base, triangles, points_camera, initial_camera_from_base)
# Omit initial_camera_from_base to search multiple rotation hypotheses.
if not result.success:
    raise RuntimeError(result.error)
candidate = result.camera_from_base
```

Pass contiguous float32 vertices `[V,3]`, int32 triangles `[F,3]`, and float32
observations `[N,3]`. The optional seed is a float32 rigid `[4,4]` transform.
Vertices must already be posed at that observation's measured joints; the solver
does not open a controller or substitute commanded joints for measured joints.
The C++ equivalents are `CalibrationMesh`, `PoseCalibrationConfig`, and
`PoseCalibration` in `curobo_robot_runtime/pose_calibration.h`.

The result maps **robot base to camera**: `p_camera = R * p_base + t`.
It reports mean mesh-to-observation ICP distance and robust unsigned-surface RMS
separately; neither is an independent physical calibration accuracy measurement.
The result is a candidate. The caller must review residuals, robot visibility,
and alignment before applying it. The API neither enables motors nor saves an
active camera transform. Calls copy host inputs, use a private CUDA stream and
CUDA graphs, and synchronize before returning. Serialize calls on one instance.

Area-weighted surface sampling and rotation hypotheses use a deterministic native
PRNG; their draws differ from PyTorch. The ICP solver applies its last update and
checks rotation as well as translation for convergence, including pure rotations.
Mesh-distance refinement reuses the original AOT kernels and LM trust-region
equations. Its configured iteration count is fixed for graph capture.

## Offline qualification

```bash
CUROBO_CALIBRATION_MODULE=/path/to/_calibration.cpython-311-x86_64-linux-gnu.so \
CUROBO_CALIBRATION_KERNELS=/path/to/calibration-kernels \
CUROBO_WARP_LIBRARY=/path/to/warp.so \
python -m pytest robot_pipeline/tests/native/test_pose_calibration_runtime.py -q
```

Set `CUROBO_CALIBRATION_REFERENCE=1` in the cuRobo development environment to
also compare against the PyTorch ICP and mesh-distance implementations. The
native-only checks block development-package imports and cover global/seeded
recovery, noisy partial observations, missing overlap, invalid inputs, and target
metadata mismatches. They do not open cameras or send robot commands.

For the pure C++ executable, configure the standalone cuRobo robot build with
`CUROBO_CALIBRATION_TEST_KERNELS=/path/to/calibration-kernels`, build
`curobo_pose_calibration_test`, and run `ctest -R curobo_pose_calibration_test`.

The viewer also accepts `--replay STEREO.npz --replay-joints J1 J2 J3 J4 J5 J6 J7`
for offline display and planning. Replay never opens a camera/controller, and
disables capture, execution and applying calibration. Supply explicit joints;
the viewer does not infer a robot pose from recorded RGB. `--frames N` and
`--screenshot FILE.png` support rendering checks without physical calibration.
