<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Operator installer and launcher

`package_application.py` produces one executable `.run` installer containing an
already-built native application and a bundle prepared for its target GPU.
It performs no model export, compilation or engine building on the operator's
machine. No PyTorch, Warp Python, cuRobo Python or SceneFields Python installation
is needed. The installed Python modules are limited to the operator UI and its
runtime adapters.

## Operator workflow

Open the `.run` artifact using the file manager's **Run as Program** action. If
necessary, enable execution under the file's Properties → Permissions first.
The wizard selects the detected robot adapter and camera. Confirm the supplied
camera calibration, then click **Install & Launch**. It checks runtime
compatibility, CAN bitrate, camera identity/mode and a captured frame, then installs
and opens the launcher. If CAN needs configuration, it offers a reset with a sudo
password dialog. Advanced setup contains optional connection checks, bitrate,
port refresh and missing OS package installation. Silent disabled motors do not
block installation; explicit robot activation checks motor feedback.

The launcher has four primary actions:

- **Activate Robot** becomes **Stop Robot** for its running controller. Activation
  explicitly confirms motor enable, gripper calibration and the +0.2 rad startup
  motion.
- **Reset CAN** configures bitrate with a manual down/up cycle, without requiring
  automatic bus-off restart support. It is blocked while a controller is running.
- **Camera Calibration** opens the 3D robot/depth viewer with segmentation
  thresholds and mask dilation. **Save Pose + Calibrate** records stationary
  observations and fits a candidate. The **Motion** tab offers joint targets,
  collision-checked Plan/Preview/Execute, and a visible Stop/Hold control.
  Registration, perception and FK use the native runtimes; shared multi-pose
  fitting uses SciPy. Global initial fitting is available when the supplied pose
  is unsuitable. Applying requires visual confirmation, backs up the old pose,
  and persists across upgrades. Opening calibration never activates or moves
  the robot. See the [calibration viewer guide](../robot_pipeline/docs/native_calibration.md).
- **Pick and Place** opens the native workspace with fresh, fault-free feedback.

Hardware setup, preview, versions and logs are expandable. Calibration and
Pick and Place share the workspace lock and single-client controller connection.
Only one workspace can run at a time. Stop the controller after closing it.

Installation replaces the existing Desktop `curobo-robot-launcher.desktop` and
adds **cuRobo Robot Launcher** to the application menu. The shortcut always opens
the selected release and is executable and trusted where GIO metadata is
supported. Application files stay in the per-user installation directory.

Updates keep previous releases, calibration, and operator settings. With the
workspace closed and controller stopped, select an installed release and choose
**Use This Version** to roll back. Configuration and logs are per operator:

- `~/.config/curobo-deploy/installation.json`
- `~/.local/share/curobo-deploy/releases/<release>/`
- `~/.local/share/curobo-deploy/state/`
- `~/.local/share/curobo-deploy/state/logs/`

If copying new defaults or saving the active-release configuration fails, the
installer removes the incomplete upgrade and preserves existing settings. The
same release can then be installed again.

XDG config/data/runtime overrides are respected. Installation runs as the
operator. Only CAN reconfiguration uses
sudo; no password is stored and no passwordless-sudo rule is installed.

## Prepare an installer

Provision Jetson Linux/JetPack (or the desktop GPU driver stack) first. Its CUDA,
cuBLAS, TensorRT runtime, OpenGL/GLEW/FreeGLUT and graphical session must match
the application. System Python needs Tcl/Tk for the launcher, NumPy and Pillow;
CAN setup requires sudo. Calibration additionally requires SciPy. Provision these
packages before opening the installer, or include compatible Python packages in
the payload. The launcher checks dependencies and does not install OS packages.
Camera checks use the included CPU-only `robot-camera-probe`; CAN setup uses Linux
rtnetlink directly. Child CPU affinity uses Python's OS interface.
The current viewer/recording NVENC path still requires qualification on each
Jetson/Thor software stack. The machine also needs suitable camera permissions
and SocketCAN drivers. The installer does not change drivers or activate motors.

Build for the target CPU, CUDA architecture, and **target system Python ABI**.
The operator UI uses `/usr/bin/python3`; bindings compiled for a different Python
minor version are rejected. For example, when building on the target:

```bash
cmake -S . -B build/operator -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DROBOT_PIPELINE_CLUSTER_KERNELS=/path/to/target-cluster-kernels \
  -DPython_EXECUTABLE=/usr/bin/python3 \
  -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build/operator -j4
cmake --install build/operator --prefix "$PWD/build/operator/install"
```

Supply dependency source/header paths as in the repository build guide. Target
build tools and development headers belong to the build environment, not the
operator release. Prepare matching cuRobo/mapper CUBINs and TensorRT engines in
advance; the installer consumes a self-contained schema-4 live-camera bundle
from `robot_pipeline/tools/robot/package_native_bundle.py`.
Use matching dependency sources for the native runtimes and all exported assets.
Regenerate exports whenever their native contracts change.
The Cluster kernel directory is exported by cuRobo's
`cpp_runtime/robot/tools/export_cluster_sphere_fit.py --device-json target.json --output DIRECTORY`.
The native install and application package include these kernels under
`share/cluster-sphere-fit`. Attachment fitting always uses Cluster with a
32-sphere budget; there is no runtime fitting-method selector.

```bash
python3 deployment/package_application.py \
  --install-root build/operator/install \
  --bundle /path/to/prepared-thor-bundle \
  --target-device /path/to/thor.json \
  --calibration-kernels /path/to/thor-calibration-kernels \
  --warp-library /path/to/target/warp.so \
  --release 0.1.0-thor \
  --output dist/curobo-deploy-0.1.0-thor.run
```

`--target-device` accepts the device probe JSON from `curobo_dev` and checks its
architecture against the deployment bundle. Without it, the bundle still
specifies the GPU architecture. The packager checks ELF CPU architectures,
Python binding ABIs, and named CUBIN architectures; it copies only runtime
binaries/modules/libraries and assets, omitting headers, checkpoints, ONNX,
source checkouts, tests and recorded sessions. CUDA/TensorRT system libraries
are supplied by the provisioned device. File inventories use sizes only.

Inspect an artifact without opening a GUI or touching hardware:

```bash
dist/curobo-deploy-0.1.0-thor.run --inspect
```

An offline `.run` artifact includes the application and its model assets. Its
bootstrap extracts the payload with the Python standard library. OS dependencies
must already be provisioned. Some desktops require selecting **Allow Launching**
once on the generated desktop shortcut.

For a desktop whose runtime libraries live only in its build environment, add
`--runtime-library-dir /path/to/site-packages/tensorrt_libs`. This packages only
TensorRT inference libraries, excluding builder resources and the ONNX parser.
NumPy can be bundled with `--python-package` for its `numpy` and `numpy.libs`
directories; otherwise it must be available to the isolated system interpreter.
Bundle Pillow (`PIL` and any sibling `pillow.libs`) and SciPy (`scipy` and
`scipy.libs`) similarly. Tcl/Tk remains a system Python prerequisite. Bundled
test suites, headers and native compiler sources are excluded. NumPy's Python
`f2py` namespace and its small `_natype` helper are retained because SciPy imports
them. Build/install the native `_video` binding alongside `_viz`; viewer and
stereo recording use NVENC and the application's fragmented MP4 writer.
Calibration also includes the `_calibration` binding, its native C++ library,
target-exported calibration kernels, the native Warp mesh library, and the fixed
collision scene. Export the calibration kernels using the same Warp version as
the runtime headers and target native library; no Python Warp package or runtime
compiler is installed on the operator device.

`--state-defaults /path/to/current/state` carries initial viewer settings, camera
regions, the operator drop pose and factory camera calibration. Existing operator
state is preserved during updates. `--controller-profile PROFILE.json` preserves
the target's established controller scheduling policy, for example:

```json
{"cpu": 1, "rt_priority": 80, "strict_rt": true, "housekeeping_cpus": [0, 2, 3]}
```

The controller thread is pinned to `cpu`; controller helper threads and the app
start on `housekeeping_cpus`. The controller CPU must be excluded from that list.
This profile uses the machine's existing real-time permissions; the installer
does not relax the policy or silently remove strict real-time checks.

## Shared perception verification

The native deployment schema is `robot_deploy.deployment/4` with one
`assets.perception` directory. Export the shared SceneFields model and its native perception library for the
target GPU/TensorRT version. Record precision settings, source/checkpoint hashes,
and qualification evidence in its generated manifest. Separate stereo and
segmentation assets are unsupported.

Perception uses one shared network with two fixed TensorRT variants: calibration
loads prior/no-prior variants; pick/place loads only the prior variant and skips
robot detection. Objects are unconditioned. See the perception guide for details.

## Record during pick and place

The workspace retains task stereo/debug capture, continuous stereo video, and
viewer video. All are optional. Use **Task → Recording**; see the
[recording guide](../robot_pipeline/docs/stereo_recording.md) for files, queue
limits, timestamps, and shutdown behavior.
