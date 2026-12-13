<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# API and integration

cuRobo Deploy connects external perception, grasp generation, and planning
runtimes to a native robot application. It owns task sequencing, controller IPC,
operator workspaces, recording, and packaging.

## Interfaces

| Interface | Entry points and responsibility |
| --- | --- |
| [Native deployment](robot_pipeline/docs/native_cpp.md) | `robot_deploy::Deployment`; capture, mapping adapters, task execution, and bundle validation |
| [Python pipeline](robot_pipeline/src/robot_pipeline/__init__.py) | `PerceptionRuntime`, `NativeDepthFilter`, `CudaBufferView`, `PlanningRuntime`, `PlannedMotion`, `TrajectoryPhase` |
| [Controller clients](robot_controllers/yam_controller/__init__.py) | `YamControllerProcessClient`, `MotionClient`, `StateReceiver`; the native daemon owns CAN |
| [Renderer](robot_viz/python/robot_viz/__init__.py) | `Viewer`, `BrowserViewer`, `Selection`, `SelectionType`; GPU views retain allocation ownership and synchronization |
| [Launcher](deployment/curobo_launcher/__init__.py) | Installation and shared controller/workspace lifecycle |

Use the launcher for installed releases. Native `robot-pipeline --bundle BUNDLE --validate-only` checks a prepared bundle.
Without `--execute`, the runtime uses preview mode. See [runtime architecture](robot_pipeline/docs/architecture.md)
for ownership, cancellation, buffer lifetimes, and attachment contracts.

## Guides and tools

| Task | Guide or tool category |
| --- | --- |
| Build and test | [Repository and component builds](robot_pipeline/docs/native_cpp.md#repository-build) |
| Install and package releases | [Installer guide](deployment/README.md) |
| Calibrate the camera | [Calibration workspace](robot_pipeline/docs/native_calibration.md), `robot_pipeline/tools/calibration/` |
| Pick, place, and record | [Operation](robot_pipeline/docs/pick_place.md), [recording](robot_pipeline/docs/stereo_recording.md) |
| Prepare mapping assets | `robot_pipeline/tools/mapping/`; [static-table workflow](robot_pipeline/docs/hq_depth_static_table.md) |
| Export robot assets and bundles | `robot_pipeline/tools/robot/`, `robot_pipeline/tools/verify_artifacts.py` |
| Render recorded data | [Replay](robot_pipeline/docs/replay.md), `robot_pipeline/tools/debug/` |
| Commission controllers | [Commissioning](robot_controllers/docs/commissioning.md), `robot_controllers/yam_controller/tools/` |
| Print and assemble fingertips | [Hardware guide](hardware/fingertips/README.md) |

Tools are grouped by purpose in their existing directories. Asset exporters run
from source; commissioning tools can operate physical motors and require the
controller commissioning procedure. Generated assets and recordings stay outside
version control.

## Shared SceneFields perception

SceneFields is the sole implementation and checkpoint owner. curobo_deploy uses
one `assets.perception` directory with the `scenefields-model-bundle-v1` format
and deployment schema `robot_deploy.deployment/4`. The model is named
`scenefields-model`. Its bundle contains both fixed prior modes for 720p inputs.

### Calibration and pick/place protocol

Export two fixed variants from the same shared checkpoint:

- `without_prior`: learned robot detection; image-only robot masks. Calibration
  uses it when no reliable camera transform/sphere prior is available.
- `with_prior`: omit the robot detector entirely; derive the box from projected
  sphere support and condition robot masks on the prior. Calibration refinement
  can use it; pick/place loads only this variant and requires a prior.

Native calibration loads both variants and switches automatically when joints
and camera transform are supplied or omitted. Each variant has separate CUDA
Graphs. No TensorRT conditional is used. Calibration mode changes reset tracking
and depth history. Pick/place does not load the no-prior engine pair.

The shared detector predicts center heatmaps, offsets and sizes on a P4 grid
using adapted P4/P8/P16 features. CUDA selects the exact top 24 object centers
without IoU suppression. Scratch storage retains 24 candidates per block.
Objects never receive sphere conditioning. Both masks include P8 context and P2
detail. Empty available sphere support produces an invalid robot ROI. With-prior
robot scores represent ROI validity, not detection confidence; absence is an
explicit mode, never an all-white mask sentinel.

The bundle holds four engines: `shared_core_with_prior_hd720.engine`,
`shared_masks_with_prior_hd720.engine`, `shared_core_without_prior_hd720.engine`,
and `shared_masks_without_prior_hd720.engine`, plus
`libscenefields_perception.so`. The runtime manifest contains only `format`,
`robot`, and file byte counts. Use scenefields.neural.shared_export to rebuild
on the target GPU/TensorRT version. Fused stereo CUDA kernels, FP16 neural compute with protected FP32 arithmetic,
and optimization level 2 are defaults. Additional center/ROI fusion is optional
via `--head-fusion`.

Export and qualification instructions live with the matching SceneFields source.
The exporter keeps rebuild settings in a separate `build.json` file.

### Capture and geometry

Capture HD720 at 60 FPS: 1280x720 per eye, 2560x720 side by side. Rectify using
the serial-specific HD factory calibration at the full 1280x720 resolution.
Stereo inference, segmentation, and SceneFields mapper input all use this grid.
There is no crop or downsampling. Native rectification uses bilinear sampling.
Each captured packed YUYV frame uploads from its pinned V4L2 buffer to persistent
GPU memory before the inference graph runs. The frame stays held until upload
and inference complete; rectification and subsequent preprocessing read GPU memory.

The rectified HD intrinsics and stereo baseline are unchanged. Disparity uses
1280x720 image pixels, and metric depth remains `fx * baseline / disparity`.

Invalid rectification borders render black and cannot contribute depth. The
map JSON records intrinsics, rectification rotation,
scale factors, and invalid-pixel count. Camera poses must describe the same
rectified-left frame as those maps.

Set `CAMERA_SERIAL` to the connected camera serial, then run from the repository root:

```bash
python robot_pipeline/tools/calibration/export_zed_native_maps.py \
  --calibration-file "$ROBOT_ASSETS_ROOT/state/zed/SN${CAMERA_SERIAL}.conf" \
  --mode hd720
```

The generated `SN<serial>_native_1280x720.bin` records 1280x720 source images.
Map selection is bound to the camera's actual serial; another serial needs its
own factory file and generated maps. Capture defaults to 60 FPS and rejects
rates above 60. Acquisition at 60 FPS does not imply neural inference at 60 FPS.


### Precision and qualification

Build the engines for the target GPU and TensorRT version. Check finite outputs, prior/no-prior switching,
CUDA Graph execution, and prediction changes on representative recorded inputs
before promoting an export. Source defaults alone do not qualify a target build.

## Grasp generation

GraspGenX owns the native grasp runtime in its `cpp_runtime/` directory. The
deployment application links it directly. The operator UI calls that native
deployment owner. Grasp generation uses DDPM20 with 100 diffusion and 50 OBB candidates.

The runtime uses four strongly typed TensorRT plans: complete generator and
discriminator encoders, denoiser, and scorer. Each encoder includes all five
hierarchy levels. `libgraspgenx_runtime.so` registers its native `IPluginV3`
pooling and mean-reduction plugins before deserializing plans. The installer
builds this library before constructing the plans.

The default PTV3 capacities are `[3500, 2048, 1024, 512, 512]`. Build matching
target-GPU plans with GraspGenX's installer; its default artifact directory is
`cpp_runtime/artifacts/ddpm20-p3500-2048-1024-512-512`. The installer accepts
`--ptv3-capacities INPUT POOL1 POOL2 POOL3 POOL4`, with 100–3500 input slots
and 1–3500 slots per pooled stage. Changing capacities requires rebuilding
the encoder plans. The runtime validates both encoders' plan shapes at load
time and exposes the actual capacities through `Runtime.stage_capacities()`
in the GraspGenX runtime.

Bundle `assets.grasp_ddpm` must point to one complete artifact directory,
including `engines/ptv3_profile.json`, native weights, and these four plans:

- `engines/ptv3/ptv3_generator_fp16.plan`
- `engines/ptv3/ptv3_discriminator_fp16.plan`
- `engines/denoiser_core_d100_fp16.plan`
- `engines/scorer_core_c150_fp32.plan`

The bundle contract records `ddpm_steps: 20`.

The mapper samples the selected object's observed TSDF surface on the GPU.
GraspGenX filters that input and normalizes it to its fixed 3,500-point shape.
Each candidate is checked against the exact gripper capture volume before it
can enter the planner's goalset.

Capacity limits still apply to the occupied pooled cells. Exceeding a stage
capacity or the 10-bit-per-axis spatial sort range invalidates the result.
The native deployment checks `DeviceOutputs.ptv3_topology_overflow` and rejects
the request before consuming its grasps.
Larger pooled capacities reduce overflow risk but do not extend the spatial
range (approximately 3.13 m per axis at the current scale/grid settings).

The required native interface includes:

- `RuntimeConfig.minimum_points_in_volume`
- `Runtime.SetGraspVolume`
- `Runtime.SetMinimumPointsInVolume`
- `DeviceOutputs.valid`

`minimum_points_in_volume` counts supplied input points inside the candidate's
capture volume before encoder filtering and repetition (at most 3,500 points).
The deployment default is one point;
zero disables this occupancy minimum. The native UI accepts 0–3,500. Changes to
the threshold reuse the captured inference graph.

Deployment bundles require `assets.grasp_volume`: six float32 bounds in
`xmin, ymin, zmin, xmax, ymax, zmax` order, including the gripper standoff.
The bounds must match the packaged gripper embedding. Package the exported
gripper NPZ or supply an explicit bounds asset through
`robot_pipeline/tools/robot/package_native_bundle.py`.

The occupancy threshold, grasp-input minimum, score cutoff, and post-lift
attachment minimum are separate checks. Passing them establishes geometric
admission; physical grasp success requires observation after execution.

## Robot assets and exports

Source tools default to a sibling `robot_assets/` directory. Set
`ROBOT_ASSETS_ROOT` to relocate it, or override `ROBOT_PIPELINE_STATE_DIR` and
`ROBOT_PIPELINE_ARTIFACT_DIR` independently. Installed releases keep writable
operator state under the per-user application directory instead.

```text
robot_assets/
├── robots/yam/          # Resolved robot configuration and geometry
├── state/robot/         # Settings and calibration sessions
├── state/zed/           # Factory camera calibration and rectification
└── artifacts/
    ├── robot/          # FK, planning, visual robot, and fingertip geometry
    ├── perception/     # Shared SceneFields perception bundles
    └── mapper/single/  # Single-camera AOT mapper
```

The [asset preparation script](robot_controllers/yam_controller/assets/README.md)
downloads pinned I2RT/Menagerie inputs and combines them with the deployment
configuration and NVIDIA fingertips under `robots/yam/`. Run it before CMake
configuration or robot artifact export:

```bash
.venv/bin/python robot_controllers/yam_controller/tools/download_assets.py
```

The prepared `yam_single.urdf` and referenced meshes are external inputs;
`manifest.json` records their sources and SHA-256 hashes. Use CMake
`YAM_URDF_PATH` and the exporters' URDF/config arguments to select a different
prepared directory. The
[print kit](hardware/fingertips/README.md) contains the latest manufacturing
STLs; print geometry and runtime collision geometry have different units and
purposes. Follow its revision notes before rebuilding a robot model.

### Prepare target artifacts

Keep the URDF, mesh/sphere geometry, joint/link order, visual model, held-object
geometry, and exported FK/planner consistent. Export engines and CUBINs for the
target GPU using matching dependency sources and TensorRT/CUDA versions.

Relevant exporters under `robot_pipeline/tools/` include:

- `robot/export_planning.py` and `robot/export_perception_kinematics.py`: robot planning and FK.
- SceneFields mapper AOT exporter: use the external SceneFields source.
- `mapping/export_static_table.py`: fixed table geometry.
- `mapping/preview_static_obstacles.py`: offline obstacle visualization.

Use each tool's `--help` for required source and output paths. Mapper settings
are in `robot_pipeline/tools/mapping/mapper_single.json`: 2 cm ESDF voxels over a 100×100×75
volume, with per-voxel instance, color, and feature attributes. Calibration is
performed in the [native workspace](robot_pipeline/docs/native_calibration.md).
Camera image controls and rectification must match those used for calibration.

### Verify and package

`robot_pipeline/tools/verify_artifacts.py` checks mapper kernels and robot planner/FK contracts.
Create a target-specific inventory after export, then verify before packaging:

```bash
python robot_pipeline/tools/verify_artifacts.py --artifact-dir ARTIFACTS --write-manifest --gpu TARGET_GPU
python robot_pipeline/tools/verify_artifacts.py --artifact-dir ARTIFACTS
python robot_pipeline/tools/robot/package_native_bundle.py --spec SOURCE.json --output NEW_BUNDLE
robot-pipeline --bundle NEW_BUNDLE --validate-only
```

Generate the inventory only from trusted, freshly exported inputs. Verification
compares file sizes and SHA-256 values and validates required native contracts;
it cannot establish physical robot safety or camera calibration accuracy.
Target manifests belong with the generated artifacts rather than in source.

