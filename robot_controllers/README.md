<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# robot_controllers

`robot_controllers` owns the low-level robot-control software used by the
deployment stack. It is deliberately independent of perception, mapping,
planning, and rendering.

The repository has two layers:

- `robot_control/`: robot-independent dynamics, impedance, and safety code.
- `yam_controller/`: the Linux YAM controller daemon, SocketCAN transport,
  fixed dynamics model, versioned Unix-socket protocol, Python clients,
  commissioning tools, and commissioning UI.

The C++ daemon is the only process that owns CAN, controller timing, and motor
lifecycle. Applications such as Robot Deploy communicate with it through the
fixed `SOCK_SEQPACKET` ABI. Large sensor and planning buffers never cross this
socket.

The ABI also accepts spatial/time splines for six arm joints with a separate
gripper hold. The controller reconstructs the planner's cubic path and
squared-speed timing law, checks continuous kinematic limits, and executes it
from Holding without changing the path or timing controls.

The ABI accepts bounded cubic B-spline targets and fixed sampled
position/velocity/acceleration trajectories from a planner. Sampled paths are
admitted according to the controller state and reference contract, are reconstructed interval-by-interval as quintic
Hermite curves, and pass the same analytic position, velocity, acceleration,
jerk, displacement, timestamp, and validity checks before entering the
real-time queue.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DYAM_ENABLE_SOCKETCAN=ON -DYAM_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Release and RelWithDebInfo builds optimize the controller libraries for the build
CPU by default (`-march=native` on x86, `-mcpu=native` on AArch64). Arithmetic stays
FP64. Use `-DROBOT_CONTROL_ENABLE_NATIVE_CPU=OFF` when building a binary for another
CPU. Cross-compilation leaves native CPU targeting disabled.

Run an offline daemon and connect with the standard-library Python client:

```bash
./build/yam_controller/yam_controller \
  --fake --socket /tmp/yam-controller.sock
```

```python
from yam_controller import YamControllerProcessClient

with YamControllerProcessClient("/tmp/yam-controller.sock") as robot:
    state = robot.read_controller_state()
```

For editable Python-client installation:

```bash
python -m pip install -e .
```

Real motors require `--can can0 --arm`. Do not use the real path until the
commissioning procedure in
[`docs/commissioning.md`](docs/commissioning.md) have
passed. A physical E-stop and an independently verified motor communication
watchdog remain mandatory.

## Operation and safety

The launcher starts and stops the controller as a separate process. Closing a
workspace leaves that controller running. A direct physical launch requires
`--can can0 --arm`; complete [commissioning](docs/commissioning.md) first.
Startup calibrates/opens the gripper and moves all six arm joints by +0.2 rad
without collision planning. Keep that path clear.

The daemon accepts versioned `SOCK_SEQPACKET` commands from one workspace.
Plan at the actual execution speed and payload. Native retimed splines require
Holding and an unchanged held reference; continuous bounds reject invalid
position, velocity, acceleration, jerk, timing, and expiry. The planner owns
collision and torque qualification. Telemetry `effort` is raw motor telemetry;
`command_effort` estimates the total MIT command torque.

Stop requests a controlled hold and retains payload compensation. A protective
stop reset is a separate acknowledged hold-only operation; it never resumes a
task, opens the gripper, or starts home motion. A hard fault cannot be reset this
way. See the [controller contract](docs/yam_cpp_controller_design.md).

Shutdown retries motor disable and reports `disable_unconfirmed_mask`; exit code
7 means disable was not confirmed. Verify firmware current/torque limits and the
communication-loss watchdog on the real system. Host checks do not establish
physical disable on a broken bus.

## Commissioning tools

`yam_controller/tools/` contains motor register inspection, passive feedback
capture, bounded joint tracking, friction identification, and the optional
[motion viewer](yam_controller/docs/motion_viewer.md). These tools support
commissioning; normal pick and place uses the launcher.

For target CPU scheduling, use a target-specific controller profile with CPU
affinity and FIFO priority. `--strict-rt` requires successful affinity, scheduling,
and memory locking before arming. Reserve the selected CPU and its SMT sibling
from perception/build work and verify the target governor. Templates and checks
are under `yam_controller/deploy/`.
