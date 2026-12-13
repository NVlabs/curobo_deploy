<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Native deployment

The standalone [camera calibration solver](native_calibration.md) exposes native
global/seeded registration and mesh-distance refinement for the calibration viewer.

`robot_deploy::Deployment` owns the complete single-camera pick/place path:
V4L2 capture, perception and tracking, neural stereo depth, mapping, object selection,
GraspGenX, retimed planning, held attachment, controller IPC, and task sequencing.
The native application runs without Python, PyTorch, pybind, or Viz. The optional
Python/Viz application calls the same owner.

Build from the current `curobo_deploy`, `curobo_dev`, and `scenefields`
checkouts, with GraspGenX external. Generate target artifacts from the same
sources used for the native runtime.
Mapper artifacts must use schema 2, including the packed static-site ownership
arguments and categorical semantic-query kernel. Re-export older mapper
artifacts with the matching SceneFields exporter before rebuilding a bundle;
`tools/verify_artifacts.py` rejects incompatible schemas, missing kernels, and
mapper configurations that violate the single-camera 720x1280, four-feature,
per-voxel RGB/semantic/instance and 2 cm ESDF contract.
Validate camera calibration, physical execution, and live timing on the target.

The pipeline and viewer use the same sibling `curobo_dev` checkout. Its native
`plan_grasp` plans the free approach, then tracks Cartesian waypoint references
for insertion and lift. Deployment keeps the native path tolerances of 2 cm and
10 degrees; terminal pose tolerances remain separate. Collision checking,
per-phase payloads, CUDA graphs, time optimization and controller admission stay
enabled. Waypoint tracking permits small deviations; it does not guarantee
strictly monotonic Cartesian progress.

Generate planning artifacts from the same `curobo_dev` checkout used to build
the native runtime. Set `-DROBOT_PIPELINE_CUROBO_ROOT=/path/to/curobo_dev` to
select it; the combined build uses that checkout for the pipeline and viewer.

## Repository build

Run this section from the repository root.

The pipeline and combined Python workspace require Python 3.11 or newer.
Build dependencies include CMake 3.25+, a C++20 compiler, CUDA 13.0+, TensorRT,
OpenGL/GLEW/FreeGLUT, nlohmann/json, pybind11, and matching native dependencies
from cuRobo, SceneFields, and GraspGenX. Python UI dependencies include NumPy,
PyYAML, Pillow, Tcl/Tk for the launcher, and SciPy for calibration. Export tools additionally use PyTorch,
OpenCV, trimesh, and yourdfpy. The installed app consumes prepared native assets;
model training and target artifact generation happen in the dependency projects.

The default source layout places `curobo_dev/`, `scenefields/`, and
`grasp_datagen/GraspGenX/` beside this repository. Override those paths with
`ROBOT_PIPELINE_CUROBO_ROOT`, `ROBOT_PIPELINE_SCENEFIELDS_ROOT`, and
`ROBOT_PIPELINE_GRASPGENX_ROOT` when configuring CMake.

### Locked Python development environment

The root `uv.lock` covers the three workspace packages (`robot_controllers`,
`robot_pipeline`, and `robot_viz`) and their Python extras. With the sibling
SceneFields checkout in the source layout above:

```bash
uv lock --check
uv sync --locked --no-install-workspace --inexact
# Include calibration, export and test extras when needed:
uv sync --locked --all-extras --no-install-workspace --inexact
```

Workspace packages are built through the CMake workflow below. `--inexact`
retains separately provisioned SDK packages and native bindings. The lock resolves
Linux/Windows CUDA targets and pins PyTorch to `2.14.1+cu130`. It pins registry
distributions; the editable SceneFields checkout and native cuRobo/GraspGenX source revisions,
CUDA/TensorRT system libraries, models and exported assets are managed separately.
Run `uv lock` after changing dependency metadata, then commit `uv.lock` with it.

Prepare the external I2RT/Menagerie YAM model before configuring the controller:

```bash
.venv/bin/python -m pip install 'trimesh>=4,<6'
.venv/bin/python robot_controllers/yam_controller/tools/download_assets.py
```

This downloads pinned upstream inputs and applies the deployment configuration
under `../robot_assets/robots/yam/` (or `$ROBOT_ASSETS_ROOT/robots/yam/`). Downloads
are verified by SHA-256. The script preserves existing models; use `--output`
for another directory and pass `-DYAM_URDF_PATH=/path/to/yam_single.urdf` to CMake.
See the [asset preparation guide](../../robot_controllers/yam_controller/assets/README.md).

From the repository root, with dependencies installed in `.venv`:

```bash
cmake -S . -B build/full -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
  -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)" \
  -DWARP_NATIVE_INCLUDE_DIR="$(.venv/bin/python -c 'from pathlib import Path; import warp; print(Path(warp.__file__).parent / "native")')" \
  -DROBOT_PIPELINE_JSON_INCLUDE_DIR="$(.venv/bin/python -c 'import nlohmann_json; print(nlohmann_json.get_include())')"
cmake --build build/full -j4
cmake --install build/full --prefix "$PWD/build/install"
```

Use the architecture and CUDA toolkit for the intended GPU; `89` is Ada.
Release bindings must match the target system Python ABI. The component build
and bundle sections below cover headless builds, explicit dependency paths,
and validation.

To build only the CPU controller:

```bash
cmake -S . -B build/controllers -DCMAKE_BUILD_TYPE=Release \
  -DCUROBO_DEPLOY_BUILD_PIPELINE=OFF -DCUROBO_DEPLOY_BUILD_VIZ=OFF
cmake --build build/controllers -j4
ctest --test-dir build/controllers --output-on-failure
```

## Component build

Run the commands below from `robot_pipeline/`.

Requires CMake 3.25+, C++20, CUDA, TensorRT,
`nlohmann/json.hpp`, and the focused native runtimes from `curobo_dev`,
`scenefields`, and `GraspGenX`; controllers are part of `curobo_deploy`.

```bash
cmake -S . -B build/native \
  -DROBOT_PIPELINE_BUILD_PYTHON=OFF \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DROBOT_PIPELINE_GRASPGENX_ROOT=/path/to/GraspGenX \
  -DWARP_NATIVE_INCLUDE_DIR=/path/to/warp/native
cmake --build build/native -j 4
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix /path/to/install
```

Sibling locations can be supplied with `ROBOT_PIPELINE_CUROBO_ROOT`,
`ROBOT_PIPELINE_CONTROLLERS_ROOT`, and `ROBOT_PIPELINE_SCENEFIELDS_ROOT`.
Use `ROBOT_PIPELINE_JSON_INCLUDE_DIR`, `TENSORRT_INCLUDE_DIR`, `TENSORRT_LIBRARY`,
and `TENSORRT_RUNTIME_LIBRARY` for installations outside system search paths.
Warp contributes headers at build time; its Python runtime is unnecessary.
Architecture 89 targets Ada; architecture 120 targets RTX 5090.

`find_package(robot_deploy CONFIG REQUIRED)` exposes `robot_deploy::deployment`.
Its public header is `robot_deploy/deployment.h`. Motion, attachment geometry,
and controller targets remain available to maintenance consumers.
`robot_deploy::attachment` exports `robot_deploy/attachment_geometry.h` and
depends on CUDA without TensorRT. Native libraries
resolve each other through relative RPATH. Install matching TensorRT native
libraries under `lib` or `tensorrt_libs`; CUDA/driver libraries remain system
requirements. Python builds additionally install the thin bindings and Python
sources. `robot-pipeline-ui` needs a matching Python interpreter and Viz.

## Bundle and commands

`tools/robot/package_native_bundle.py --spec SOURCE.json --output NEW_DIRECTORY`
exports an immutable installation with atomic promotion. It copies approved
native assets, converts gripper embeddings, and can
export real stereo recordings for controller-free replay. Existing destinations
are rejected. Native loading checks required files, rigid transforms, 1280x720 dimensions,
unique camera identities, canonical joint/link order, held geometry link order,
fixed capacities, and GPU/TensorRT compatibility before opening a controller.

All asset paths are bundle-relative. Checkout/release paths in upstream metadata
are provenance; the runtime does not resolve them. Live devices use stable udev
paths. Cameras exposing a USB serial must match it. For serial-less ZED-M
hardware, the approved bundle binds calibration to its physical USB topology;
changing that port requires repackaging and verification.

The bundle `policy` supplies mapping/detection thresholds and the grasp score
cutoff. Operator controls expose arm speed, the insertion/lift multiplier,
object regions, candidate count, and approach/lift offsets. Speed defaults are
0.5 and 0.8; insertion and lift use their product. Planning defaults to 100
candidates and 15 cm offsets. All plans use retiming with 32 timing controls.
Free moves and approach use 50 initial iterations and one 25-iteration
refinement. Insertion and lift use 50 initial iterations without refinement.
Time optimization is enabled for all phases.
Collision, jerk, effort, and 0/0.1 kg planning-payload checks remain enabled.

SceneFields neural stereo (`nn`) supplies depth. GraspGenX uses DDPM20.
Detection, mapping, grasp, and speed settings apply after a 150 ms pause at an
idle unloaded boundary. Each group waits for native acknowledgement. Scene
settings rebuild from the static seed and invalidate prepared previews. Active
trajectories retain their admitted settings. See [UI controls](pick_place.md).

RGB is rotated 90 degrees clockwise. Polygons are converted to camera
coordinates for detection and persistence. Planning uses frozen ESDF fields
while live perception and mapping continue.
The View tab's Instances + RGB mode shows tracked objects in their instance
colors and the remaining scene in RGB. Robot-class TSDF voxels are hidden in
all map color modes; the robot is displayed using its URDF mesh. Point-cloud
visualization is off by default, while TSDF voxels and the robot mesh are on.
Display changes preserve the
map's semantic/instance data and the robot-excluded collision ESDF.

```bash
/path/to/install/bin/robot-pipeline --bundle /path/to/bundle --validate-only
/path/to/install/bin/robot-pipeline --bundle /path/to/bundle
/path/to/install/bin/robot-pipeline --bundle /path/to/bundle --execute
```

Construction starts observation and sends no commands. Preview opens no
controller socket and rejects execution/automatic operation. Recorded replay
cannot use Execute. Execute connects to the existing daemon; it never launches
or restarts a driver. It requires one command writer and an initially empty
gripper because controller ABI v2 does not report existing payload compensation.

Commands are `status`, `pick OBJECT_ID`, `execute PLAN_TOKEN`, `auto`, `home`,
`speeds ARM INSERTION`, `stop`, and `quit`. Preparation is asynchronous and sends
no commands. Cancellation, speed changes, and scene-setting edits invalidate prepared
tokens. Live map updates can continue while the planner uses its frozen snapshot. Execute preflights all grasp phases before opening the gripper, then
advances only through acknowledged controller completion. Stop invalidates work
before taking a queue lock and requests hold independently of GPU processing.
Unconfirmed hold remains visible; interrupted commands are never replayed.
The Task panel's **Reset protective stop (hold only)** uses the existing controller
connection. It requires fresh protective-stop feedback, cancels automatic mode and
queued plans, and sends one reset request. Recovery completes only after the same
sequence is acknowledged in fault-free Holding. The daemon checks stationarity
and healthy feedback, preserves payload compensation, and holds the current pose.
Hard faults cannot be reset here; failed requests stay visible without retries.

The GPU owner completes two map integrations before and after voxel gathering.
Measured fingertips seed connected non-robot voxels. The real-point minimum
defaults to 1 and accepts 1–200. Synthetic seeds do not count. The camera
contributes to one 32-sphere fit.
Transfer gets an initial attempt plus five fresh-map retries. Exhausted
automatic transfer planning releases with acknowledged zero payload, clears the
attachment, and selects a different tracked object. Manual loaded-transfer
failure holds for recovery; controller/admission faults request Hold. Home
planning remains collision checked with a 120-second recovery bound. Detachment follows acknowledged release and zero payload.

The [optional UI](pick_place.md) exposes detection, mapping, planning, task,
telemetry and recording controls. Leases expose geometric preview joints
independently of executable controls. `FrameLease` owns one of three preallocated snapshots.
All copies finish on the owner stream before publication. Consumers retain the
lease through completion on their own stream; Viz already retains CUDA-array
owners with completion events. Holding all three snapshots drops visualization
updates while task processing continues. Leases survive deployment destruction.

Compact JSONL records under `bundle/records` contain the full manifest, mode,
operation epochs, owned spatial/timing controls, phases/errors, object IDs,
attachment evidence, controller acknowledgements and joint feedback,
pending state, dropped/rejected frames, and timings. The native I/O worker writes
records outside the command queue lock.

## Qualification

Native tests cover canonical continuous admission, wrong speed/reference,
owned plans, malformed asset/bundle rejection, and real/simulated Unix-socket
feedback. They cover rejection, stale/unacknowledged/superseded commands,
disconnect, payload/gripper acknowledgement, stale completions, loaded failure,
and stop while GPU work is pending. GPU tests are explicit fixture consumers:

```bash
build/native/cpp/motion_qualification /path/to/approved/motion
build/native/cpp/deployment_qualification /path/to/recorded/bundle
build/native/cpp/deployment_stability /path/to/recorded/bundle
```

Replay and stability checks exercise planning, cancellation, GPU leases, and
bounded resource use. They do not measure physical placement success or driver
stop latency.

The camera source accepts `fps` (the driver must negotiate that exact rate),
`gpu_owner_cpu`, and `gpu_owner_rt_priority`. The last two opt into a dedicated
CPU and FIFO scheduling for the native GPU owner. The UI excludes that CPU from
its own affinity and its helper threads. Requested affinity or scheduling errors
fail startup explicitly. Reserve the controller CPU and its SMT sibling from
application workers; see
[controller CPU setup](../../robot_controllers/README.md#commissioning-tools).

Each live run writes a `.latency.csv` beside its JSONL record. Every new ESDF has
USB RGB availability, inference completion, and synchronized planning-ESDF
completion timestamps, plus camera sequence, queue drops, and stage timings.
Input packing, TSDF integration, and ESDF timings are recorded separately.
This measures the complete UVC frame becoming available in userspace through
completion of the robot-excluded ESDF. The V4L2 frame timestamp-to-ESDF age is
recorded separately and includes the camera/USB interval. Frozen scenes produce
no new ESDF samples. The Operate tab displays the most recent measured latency.
Use `tools/robot/report_native_latency.py TRACE --output REPORT` to audit all
warmed samples, rate, missing updates, percentiles, maximum, and violations of
the strict 10 ms target; the default window excludes five seconds of startup and
requires at least 1,800 samples. It never excludes slow frames from that window.
The mapper uploads camera calibration on first use and when its values change;
unchanged calibration remains on the GPU across frames and map resets.

Grasp-volume occupancy accepts 0–3,500 points; zero disables the minimum. See
[grasp generation](../../API.md#grasp-generation) for the input/filtering contract.

Bundles use `robot_deploy.deployment/4`, with one shared `perception`
asset directory, one object region per camera,
object/robot policy thresholds, and measured fingertip geometry for attachment.
The loader rejects unsupported schemas and neural attachment engines.

## Development checks

Run from the repository root.


Build and install the native modules before running tests. Run component suites
separately because some test module names overlap:

```bash
PYTHONPATH="$PWD/build/install" .venv/bin/python -m pytest robot_pipeline/tests deployment/tests
PYTHONPATH="$PWD/build/install" .venv/bin/python -m pytest robot_viz/tests
ctest --test-dir build/full --output-on-failure
git diff --check
```

Camera, display, and target-artifact tests require explicit opt-in settings.
Offline tests do not establish physical calibration or manipulation success.
See the [documentation index](../../API.md) for component guides.
