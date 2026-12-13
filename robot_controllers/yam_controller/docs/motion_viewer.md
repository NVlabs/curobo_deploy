<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Motion-only GL viewer

`tools/motion_viewer.py` reuses the native `viz` renderer and runs separately
from the C++ controller. It has no camera, perception, planning, or direct CAN
access. There is still one motion command path: the controller's cubic B-spline
IPC command.

The viewer provides:

- Six absolute joint-position sliders, labelled **J0–J5 / motors 1–6**.
- Solid measured robot and translucent **unsent target** preview in robot-base coordinates.
- Explicit **Send joint targets**, speed scale 0.1–0.6 (default 0.25).
- **Go Home (0.25 speed)** loads a saved six-joint pose, ignores unsent sliders
  and the speed/time controls, and preserves the gripper's commanded position.
  It uses the same bounded spline command path (nominal 4 seconds).
- **Open** and **Close**, which preserve the arm's commanded hold and ignore unsent sliders.
- **Stop and hold**, which can interrupt a move but is **not an emergency stop**.
- Controller state, feedback age, fault code, measured positions, tracking errors,
  gripper position, and raw gripper motor torque.
- A **Measured joints** section with a Python/JSON list and **Copy J0-J5**
  (six radians) / **Copy all 7** (six radians followed by gripper meters).
  These copy measured feedback, not target sliders. Disconnected/old values
  are labelled **LAST RECEIVED / STALE** and can still be copied as snapshots.
  No feedback means no copy. Copy is available in read-only mode and sends no
  robot command. Desktop clipboard support requires `xclip` on PATH or at
  `~/.local/bin/xclip`; clipboard errors are shown in the panel.

## Operating contract

Home is loaded once from `home.json` beside `--robot-visual`, or an explicit
`--home-config /path/to/home.json`. The viewer never captures or overwrites home
automatically. The JSON format is:

```json
{"version": 1, "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"], "units": "rad", "position": [0, 0.8, 1.2, 0, 0, 0]}
```

These example numbers are not a calibrated home for your arm. Save actual measured
feedback for the intended robot; J0–J5 in the UI correspond to joint1–joint6 in
the model. Missing/invalid files show Home unavailable and block only Go Home.
Read-only, stale-feedback, pending-command, soft-limit, and **0.5 rad/joint** move
guards also apply to Go Home; a farther home is rejected, not queued or split.
The home move does not change the unsent slider preview. No movement is sent
by loading the file or starting the viewer.

The viewer is read-only unless launched with `--enable-motion`. Connecting,
dragging sliders, and closing the window send no commands. Only one move is
pending at a time; once it is applied, a new target can replace it during
`Tracking`. No target queue is accumulated. Each Send
is limited to 0.5 rad per arm joint from the current commanded reference. Invalid
targets are rejected, not silently clamped or split into queued moves.

Every move uses three repeated start points and four repeated target points.
From rest, this follows a straight line in joint space with smooth timing, not
constant joint velocity. For moving retargets the daemon preserves outgoing
position, velocity, and acceleration; that first transition can depart from
the straight line. The final reference always comes to rest.
Nominal duration is `move_time / speed_scale` seconds (4 seconds with the
default 1-second move time and 0.25 scale). The controller may stretch this to
satisfy its limits or reject it. Command validity covers the nominal move
plus five seconds; it does not guarantee acceptance of arbitrarily fast requests.
Feedback is drained on a separate thread; data older than 250 ms blocks sends.
Missing acknowledgement or completion blocks further
targets; inspect the daemon log, then restart the viewer. Nothing is retried
automatically. The viewer does not override native controller torque clamps,
friction, gains, or safety settings.

**No collision checking or IK is performed.** Keep the workspace clear, use small
steps, and have the physical emergency stop available. `Holding` reports the
controller's trajectory completion, not guaranteed measured arrival; inspect
the displayed tracking errors. This UI is not a safety-rated stopping device.

Closing or losing the viewer does **not** disable motors: the separate controller
finishes an accepted move and holds. Stop the controller separately with Ctrl-C
when appropriate, supporting the arm before disabling. Check its shutdown report;
process exit alone is not confirmation of motor disable.

Gripper coordinates are the canonical prismatic joint in meters: closed is 0,
opening is negative. **Open is intentionally bounded to -0.035 m**, not the full
mechanical stroke, so Open/Close stays within the controller's 0.04 m displacement
limit. The existing contact limiter remains active. Motor torque is **not jaw
force**; this version does not expose a force setpoint or change the IPC ABI.
Use `--payload-mass-kg` if a known payload is attached; the default is zero.

Only one IPC client is supported by the daemon. Do not run the tracking or
friction tools alongside this viewer: a new client replaces the old connection.
Viewer and daemon must run on the **same host** (Unix socket and monotonic clock).

## Build the visual asset once

Runtime needs the independent `robot_viz` package from `curobo_deploy/robot_viz`,
built with `VIZ_WITH_CUROBO=ON`, an NVIDIA CUDA/OpenGL-capable display, and a YAM
`VIZROB2` asset with its adjacent cuRobo runtime directory. Export with the
cuRobo Python environment. From the `curobo_deploy` repository root:

```bash
/path/to/curobo_dev/.venv/bin/python \
  robot_controllers/yam_controller/tools/export_motion_visual.py \
  --robot-config /path/to/resolved_robot.yml \
  --curobo-root /path/to/curobo_dev \
  --output artifacts/motion_viewer/yam.vizrobot
```

The wrapper writes a separate resolved config with `joint7` unlocked. The
shared planning config is preserved. The viewer requires the exact seven-joint
ordering. Keep the visual asset and its exported `_curobo/` directory together;
export architecture-specific FK artifacts for the deployment GPU.

## Preview without a controller

Run on the machine's graphical desktop (a valid `DISPLAY` is required):

```bash
.venv/bin/python \
  robot_controllers/yam_controller/tools/motion_viewer.py \
  --robot-visual artifacts/motion_viewer/yam.vizrobot --preview
```

Optional `--frames 30 --screenshot /tmp/yam-motion.png` closes after 30 frames and
saves a rendered frame. Screenshot saving additionally requires Pillow.

## Test with the fake controller

Terminal 1:

```bash
build/controllers/robot_controllers/yam_controller/yam_controller --fake --socket /tmp/yam-motion.sock
```

Terminal 2:

```bash
.venv/bin/python \
  robot_controllers/yam_controller/tools/motion_viewer.py \
  --robot-visual artifacts/motion_viewer/yam.vizrobot \
  --socket /tmp/yam-motion.sock --enable-motion
```

## Real controller

On the robot host, after ensuring no other process owns `can0`, support the arm
and clear the workspace. Start the existing controller in terminal 1:

```bash
build/yam_controller/yam_controller --can can0 --arm \
  --socket /tmp/yam-motion.sock
```

This **enables the motors and runs the existing gripper calibration**. Realtime
permissions must already be configured. Start the same viewer command from
terminal 2 using that host's Viz environment and GPU-matching asset. Omit
`--enable-motion` for observation only. No real robot commands are launched by
the offline test suite.

## Verification

For programmatic local servoing, use the controller package directly:

```python
from yam_controller import YamControllerProcessClient

with YamControllerProcessClient("/tmp/yam-motion.sock") as robot:
    # q_target: six arm angles in joint1..joint6 order; gripper is held.
    sequence = robot.send_joint_target(q_target, duration_s=1.0, speed_scale=0.25)
```

This sends a real command if connected to the real daemon. Feedback is drained
before choosing the start reference. Subsequent targets may replace an applied
move while it is still tracking; calls made before application are rejected,
not queued or retried. Seven-element targets also set the gripper in meters.
The cuRobo 16-action-knot conversion is deferred; do not pass raw cuRobo knots
to `send_cubic_bspline()`.

`ctest --test-dir build/yam_controller --output-on-failure` includes
`yam_motion_client_test`: read-only gating, bounded targets, fresh feedback,
acknowledgement/completion handling, gripper/arm isolation, STOP priority, and a
fake-controller move/stop/reconnect/complete test. The rendering dependency is
optional and is not needed for these tests.
