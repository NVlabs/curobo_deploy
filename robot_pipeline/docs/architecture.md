<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Native runtime architecture

`robot_deploy::Deployment` owns the single-camera runtime. UI operations submit
requests to that owner; the controller daemon independently owns motor lifecycle,
CAN, and real-time safety. The Python interface does not run a parallel task
implementation.

## Application threads

| Owner | Count | Responsibility |
| --- | ---: | --- |
| Main/UI | 1 | OpenGL, input, robot display, trajectory playback, one shared NVENC encoder |
| V4L2 capture | 1 | Poll the camera and retain the newest ready buffer |
| `native-percept` | 1 | Perception, the single live TSDF mapper, ESDF construction, attachment observations, display publication |
| `native-planning` | 1 | GraspGenX, motion planning, retiming, planner scratch and fixed collision grids |
| `native-control` | 1 | Task state, manual gripper actions, command dispatch, acknowledgement deadlines |
| Controller RX | 1 in Execute mode | Receive feedback and update command acknowledgement state |
| `native-io` | 1 | Run records, latency CSV, saved settings/drop pose, requested stereo files |

A live single-camera deployment has **seven application owners**. Replay Preview omits capture and controller RX, leaving five.
CUDA/library helper threads are additional. Set `OPENBLAS_NUM_THREADS`,
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to 1 before Python
imports; the viewer launcher does this. This bounds CPU helper pools independently of application workers.

Optional browser streaming adds one server thread and at most four request
threads. Recording adds at most one active or draining MP4 writer in this UI.
Continuous raw stereo recording has its own bounded encoder/disk thread.
These features do not create another CUDA process. Network and MP4 writers receive
compressed bytes and never invoke OpenGL.

The driver retains its 250 Hz control thread, FIFO priority 80, CPU 1 affinity,
and separate ordinary-priority IPC thread. Ada's application launcher excludes
CPU 1 and its SMT sibling, CPU 19. Starting or closing a viewer does not start or
terminate the driver.

## Planner input and GPU lifetimes

There is one live TSDF mapper. The planning owner has a cuRobo Scene with two
fixed FP16 ESDF grids and its own nonblocking CUDA stream, motion runtime,
GraspGenX execution context, retimer and scratch. It has no second mapper or
perception engine.

At a request boundary, the perception owner:

1. Completes a fresh observation and verifies camera/feedback timestamps.
2. Selects the requested track and freezes its sampled points with a device copy.
3. Builds the contact and full fields from the same TSDF generation.
4. Copies both fields into the planner's fixed Scene buffers and records a CUDA
   ready event on the producer stream.
5. Sends a value snapshot of measured joints, tracked object bounds, settings,
   attached spheres, drop goal, epoch and capture time through a single job slot.

The planner waits on that event and works independently while live perception
and integration continue. Its input slot is not reused until every GPU read has
retired and the perception owner has copied any result needed for display.
Cancelled work must retire too. Cancellation never makes an in-use buffer free.
There is at most one queued/running/completed-but-unconsumed planning job. The
selected instance slot is protected from registry recycling while leased, and
prepared/held payload slots remain protected until geometry is released.

Ada's 100 x 100 x 75 grids require 3,000,000 bytes for the pair (about 2.86 MiB).
No ESDF or image is copied through CPU memory. Selected points also stay on GPU.
Small CPU metadata and explicit operator-requested recording downloads remain.

The collision policy is:

| Field | Filter | Collision layer / links |
| --- | --- | --- |
| Full | Exclude robot class 1, require argmax | Layer 2; all approach links and non-contact links during grasp/lift |
| Contact | Object class 2, require argmax, exclude selected instance slot | Layer 4; `tip_left` and `tip_right` during grasp/lift |

SceneFields reads output address, excluded instance, class and include/exclude
mode from a persistent GPU query buffer. Changing those values reuses the same
captured semantic ESDF graph. Both Python and native AOT runtimes use the shared
SceneFields semantic kernel. Mapper artifacts must include
`prepare_semantic_categorical_keep_kernel`.

Prepared plans retain the frozen generation for provenance while the live
scene generation advances. Execution checks the cancellation epoch and a maximum
snapshot age of 30 seconds. Live detection changes do not veto execution of the
frozen-world plan. Driver feedback must still be fresh, acknowledged,
fault-free Holding, and the command reference must pass controller admission.
These checks do not provide continuous collision monitoring during execution or
detect every untracked geometry change. The workspace must remain controlled.

Transfer retries obtain a new complete snapshot each time (initial attempt plus
five retries). Home task recovery retries fresh snapshots for up to 120 seconds.
Exhausted automatic transfer planning releases, confirms zero payload, clears
attachment, and selects a different object. Manual loaded-transfer failure and
controller faults hold for recovery.

## Control and cancellation

Manual gripper commands use the same control state machine as task commands.
Acknowledgements are handled outside the perception thread. Accepted and
completed commands remain distinct. Opening must be confirmed before clearing
payload mass; the mass acknowledgement must precede geometry detachment.
Stop retains uncertain payload ownership.

CPU trajectory admission runs outside controller feedback and task/status
locks. Normal commands run on `native-control`. Emergency Hold is synchronous:
Stop increments cancellation before taking a queue lock, and command permits
are rechecked under the socket-send mutex. A command being prepared when Stop
arrives cannot be committed afterward. No uncertain delivery is retried.
Deployment admission also runs outside the deployment status lock.

The controller RX thread remains separate because its bounded socket receive
loop is healthy. It publishes feedback independently of capture, planning and
rendering. Displayed robot joints and telemetry read that latest feedback;
segmentation uses the joint sample associated with its camera observation.
The mapper reuses perception's GPU link poses for tool geometry instead of
constructing a second motion planner for FK. Planning verifies the tool frames
agree before using a snapshot.

## Display, streaming and disk I/O

The display keeps its three immutable GPU lease slots. A slow consumer can drop
new visualization publications without overwriting a leased frame. Planning
buffers have a separate lifetime. Frame leases carry the perception thresholds
that produced them, so a newer status read cannot relabel an older image.

Detection reconstruction, image uploads, voxel/sphere uploads and grasp display
update on a new frame or a changed display control. UI input, fresh robot
feedback, telemetry and timed trajectory playback continue at a 60 Hz application
cadence. Repeated render calls do not rebuild the same detection geometry.

Linux GLX vsync is disabled. `viewer.render(present=False)` renders to the viewer
FBO without waiting for a desktop swap, including when the monitor is off.
The deployment CLI exposes `--web`, `--web-host`, `--web-port`, and `--no-present`.
Browser and MP4 sinks share one 30 FPS / 8 Mbit encoder and the same encoded
access unit per rendered frame. A slow browser waits for a new IDR after a
sequence gap. A recording skipped by queue backpressure resumes at an IDR.
Browser input is bounded at 256 events; overload rejects a whole batch.

`native-io` owns file streams after startup. Its record queue is bounded at 256
operations; at most two stereo captures can be draining. Requested GPU-to-CPU
stereo staging completes before the I/O worker reads those bytes. Disk writes,
JSON serialization, flushes and renames run on that worker. Mandatory audit I/O
failure blocks new admission and requests Hold for an active operation. Stop
does not wait for disk. Shutdown drains admitted file work; a blocked filesystem
can still delay the final I/O-thread join.

SIGINT/SIGTERM close the UI through its cleanup path. Shutdown invalidates work,
requests Hold, joins perception and planning, retires GPU readers, drains I/O,
and destroys GL resources on the UI owner. Driver shutdown remains a separate
operation.

GraspGenX candidates are published through an atomic handoff after inference
finishes, while motion planning continues. The perception owner preserves the
poses/scores in display-owned GPU buffers; immutable frame leases keep them
alive. Failure clears the candidates. Success replaces them with only the
selected grasp. Automatic mode displays these poses independently of the manual
grasp-visibility toggle. Cancellation drains the handoff before the next job;
late candidates cannot replace a selected or cleared display.


## Planning and retiming

cuRobo plans the free approach, insertion/lift waypoint paths, transfer, and
home against robot/self/scene collision geometry. Each executable arm phase
retains its spatial spline and 32 positive squared-speed timing controls.
The fixed-path retimer checks feasibility; controller admission checks continuous
kinematic bounds without stretching or rebasing the accepted spline. Geometric
samples and preview buffers remain independent of executable controls.

Arm speed and the insertion/lift multiplier are fixed before planning. The
multiplier is finite in `(0,1]`, default 0.8; insertion/lift use the product,
while free moves use arm speed. Changed speeds or held references require
replanning. Collision checks, jerk and torque checks remain enabled. Planning
exports must be regenerated with matching runtime sources.

`tools/robot/verify_time_optimized_plans.py` checks exported native plans and
controller spline admission offline; it does not execute physical motion.

## Collision fields and attachment

Freeze selected surface points and the collision inputs used for a planning
request. Exclude the selected object only from the intended grasp collision
field; retain other objects, robot geometry, and static obstacles. Invalid or
stale generations cancel the request before execution.

After lift reaches Holding, set robot-mask dilation to zero, integrate two fresh
map updates, and gather connected non-robot surface voxels from measured
fingertip seeds. Real points must meet the configured minimum; synthetic seeds
do not count. Fit 32 tool-local collision spheres, restore dilation, and wait
for two fresh map updates, including after failure. Attached geometry follows
measured FK and participates in collision checks and map masking.

`AttachmentGeometryRuntime` leases immutable measured-FK snapshot slots; held
descriptors keep their slot alive. Exhausting slots fails rather than overwriting
borrowed storage. Export fingertip geometry with `tools/robot/export_held_crop.py`
after changes to the robot geometry/link order.

Successful attachment requires acknowledged 0.1 kg payload compensation.
Release requires acknowledged opening, acknowledged zero payload, then geometry
detachment. Stop preserves uncertain payload. Geometry acceptance alone does
not establish a physical grasp or placement. See [task flow](pick_place.md).
