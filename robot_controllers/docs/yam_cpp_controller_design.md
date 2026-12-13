<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# YAM controller architecture

`robot_control/` provides fixed-model dynamics, impedance and safety primitives.
`yam_controller/` provides the Linux C++20 daemon, SocketCAN backend, trajectory
admission, Unix-socket protocol and Python clients. The daemon has no CUDA,
TensorRT, ROS, Python runtime, or runtime URDF/YAML parser dependency.

## Process and thread ownership

One daemon exclusively owns CAN and motor lifecycle. Applications connect over
one duplex Unix-domain `SOCK_SEQPACKET` socket. The ordinary-priority IPC thread
validates packets and publishes commands through bounded queues. The 250 Hz
control thread evaluates trajectories, computes feedforward, checks safety,
and exchanges motor feedback. The control tick performs no heap allocation,
filesystem I/O, or socket IPC.

Real-backend startup prepares memory locking, affinity and FIFO scheduling
before enabling motors. `--strict-rt` prevents arming if that preparation fails.
On Ada, the deployment configuration pins the control thread to CPU 1 at FIFO
priority 80 and keeps housekeeping off CPU 1 and its SMT sibling 19. See
[CPU setup](../README.md#commissioning-tools).

The default socket is `/run/yam-controller/control.sock`, mode `0660`.
Filesystem ownership controls access; Linux peer credentials identify clients.
The systemd service does not automatically restart after a hard fault.
Starting or closing a viewer does not start or stop the daemon.

## Motion and feedback

ABI version 2 uses seven-joint state: six revolute arm joints and a prismatic
gripper. Commands include cubic B-splines, sampled q/qd/qdd trajectories, and
six-arm-joint spatial/time splines with an explicit gripper hold. Native type
and wire headers define packet layouts; the
[operating contract](#state-and-motion-commands)
describes their admission and client methods.

Cubic and sampled commands are converted to private quintic segments and
validated over their continuous intervals. Replacement preserves outgoing
q/v/a at the scheduled handoff. Spatial/time commands retain the planner's path
and squared-speed controls, require Holding and an unchanged held reference,
and are evaluated directly. Each phase ends at rest. Stop uses a validated
quintic deceleration.

Feedback distinguishes requested, accepted and completed command sequences.
Measured joints drive diagnostics and perception; held command positions define
the reference for trajectory admission. `effort` is motor telemetry;
`command_effort` estimates the packed MIT command torque in motor Nm, including
for the gripper. YAM has no joint torque sensors.

## Dynamics and motor boundary

The build generates the CPU RNEA model from
`$ROBOT_ASSETS_ROOT/robots/yam/yam_single.urdf` (prepared by
`yam_controller/tools/download_assets.py`, selected with CMake `YAM_URDF_PATH`). Generic dynamics supports rigid payload
inertia attached to a model link. Controller payload compensation uses the
startup-selected frame/COM and slews the requested mass at 1 kg/s. Collision
attachment spheres are owned by the planning application.

Tracking uses gravity feedforward, zero MIT desired velocity, motor-side PD,
and bounded friction compensation. Freedrive applies damping and gravity
compensation to the arm while retaining the gripper's hold. Compiled limits,
gains, friction parameters, and thresholds live in `src/config.cpp`.

`hardware_layout.hpp` owns motor IDs, joint signs, encoder corrections, and
gripper conversion. Arm DM velocity fields use ±5 rad/s; the gripper uses
±30 rad/s. A timestamp-aware eight-sample position slope can replace aliased
arm velocity before the twelve-sample controller filter. Safety uses fresh
position motion independently of that filter.

SocketCAN commands each motor before round-robin retries within the 4 ms tick.
Cached feedback can bridge isolated missing replies while younger than 12 ms.
Stale feedback, hard transport errors, or motor faults stop the arm. Diagnostics
include per-motor attempts, misses, ages, send errno and cycle duration.

## Safety and shutdown

```text
STARTING -> HOLDING -> TRACKING -> HOLDING
                |        |
                |        +-> STOPPING -> HOLDING
                +-> FREEDRIVE

soft violation -> PROTECTIVE_STOP
hard violation -> FAULT and actuator disable
```

Command expiry, following error and soft-limit violations can trigger controlled
protective stops. Non-finite feedback, hard-limit violations, excessive effort,
stale feedback and I/O/dynamics failures can disable actuators. Effort-residual
collision thresholds default to zero (disabled) until calibrated.

Disable has a fixed 20 ms response budget. Only disabled status 0 acknowledges
shutdown. Unconfirmed motors remain visible in `disable_unconfirmed_mask` and
block rearming; final shutdown exits 7 when disable is unconfirmed. Firmware
watchdogs, torque/current limits and a physical E-stop are required independently
of the host's checks.

## Validation and commissioning

CMake/CTest covers dynamics, safety, continuous admission, handoffs, payload,
gripper limiting, startup and transport faults. Fake IO and the `vcan0`
simulator provide controller testing without physical motion; the vCAN test
skips if its interface is unavailable.

Follow the [commissioning procedure](commissioning.md) before physical operation.
Offline tests do not establish live sign conventions, firmware protection,
tracking under load, or safe contact forces.

## State and motion commands

The state IPC is ABI version 2. `effort` is retained as raw motor telemetry;
YAM has no joint torque sensors. `command_effort` is the controller's estimate
of total MIT command torque,
`tau_ff + kp*(q_des-q) + kd*(v_des-v)`, for the last successful write.
SocketCAN evaluates this in motor coordinates from the packed command, including
clipping and quantization. Gripper `command_effort` is motor torque in Nm, not
gripper force; its position/velocity telemetry remains in meters and meters/s.

Trajectory replacements preserve the outgoing reference's position, velocity,
and acceleration at the scheduled handoff. A changed reference generation at
activation, or activation delayed beyond the bounded 12 ms window, drops that
command while the controller keeps its current safe reference. It does not
latch a protective stop. Tracking admission waits until any mode transition
completes; freedrive-to-tracking builds a validated bridge from fresh measured
motion at activation. Every tracking endpoint comes to rest before holding. A
zero-speed native command builds a validated stop.
Sampled planner commands carry up to 81 position, velocity, and acceleration
states plus per-segment timing. They are admitted from Holding or Tracking;
replacements join the predicted outgoing position, velocity, and acceleration
at the scheduled handoff. Each
interval is reconstructed as a quintic Hermite curve; planner speed scaling
changes time and derivatives without changing path geometry.

### Spatial/time spline commands

ABI v2 packet type 6 contains `RetimedSplineCommandV2` (3,696 bytes; 3,712
including the header). Format version 1 carries 7–70 complete spatial controls
for the six arm joints, 32 positive physical squared-speed controls
`x(s)=(ds/dt)^2`, a fixed speed in `(0,1]`, payload, explicit gripper hold,
sequence, and scheduling/expiry timestamps. Spatial controls define a uniform
cardinal cubic; timing uses a clamped cubic on 29 spans. Four equal start
controls and three equal end controls enforce rest boundaries. The command
does not carry sampled states, a time table, or duration.

`buildRetimedSpline` builds polynomials and a 512-entry time table on the socket
thread. `RetimedSplineTrajectory` evaluates q/qd/qdd/jerk using bounded binary
search and five Newton steps, with no allocation or CUDA/Python dependencies.
Continuous Bernstein bounds over every spatial/timing span check arm position,
velocity, acceleration, and jerk at execution speed. Admission rejects invalid
controls, stale starts, non-rest boundaries, limit violations, and insufficient
expiry; it does not stretch or rebase this command.

Submission and activation require Holding and an unchanged held reference.
Tracking replacement is deferred. Each accepted phase completes to Holding;
gripper contact limiting and existing safety/watchdog behavior remain active.
Stop uses the existing validated quintic stop builder. Low-level Python sends
with `YamControllerClient.send_retimed_spline`; `MotionClient.send_retimed_spline`
adds the standard acknowledgement, freshness, and completion tracking.
Applications must plan at the actual fixed speed and payload: controller
admission bounds kinematics, while the planner qualifies collision and torque.

### Recovering a protective stop

Use **Reset protective stop (hold only)** in the motion viewer, or call
`MotionClient.reset_fault(state)` through the existing controller connection.
The low-level API is `YamControllerClient.send_fault_reset(sequence=...)`.
Wait for the reset sequence in `applied_command_sequence`, Holding (1), and
fault code 0 before issuing a separate open-gripper or home command.

Reset is explicit and only permitted for ProtectiveStop (5), never hard Fault (6).
On the real-time thread it requires completed braking, healthy finite feedback
inside soft limits, and at least 100 ms below 0.02 rad/s for arms and 0.002 m/s
for the gripper. It replaces the hold target with the measured pose, discards
old commands, and preserves motor enable, gains and payload compensation.
It does not recalibrate, run startup offsets, open the gripper, or resume motion.
Rejected/expired resets are not retried automatically. An accepted sequence alone
is not proof of recovery; wait for application acknowledgement. Inspect the
cause before requesting reset; persistent safety violations can stop it again.
Do not connect a second socket client while a viewer owns the connection.
Drivers built before this command was added require one restart to gain support.

Before transmission, the daemon limits total estimated motor torque (PD plus
feedforward) to `max_effort`. On saturated joints only, it scales the per-tick
Kp, Kd and feedforward together, with 1% inward headroom for CAN quantization;
normal commands, trajectory references and configured gains are unchanged.
Up to four bounded passes re-estimate the packed command using raw feedback,
including the gripper's motor-coordinate conversion. If protocol clipping
prevents convergence, the affected joint uses bounded feedforward-only torque
for that tick. `command_effort` reports the final limited estimate.

The operator-selected command clamp is `[20, 20, 20, 5, 5, 5, 5]` Nm (J0..J5,
then gripper motor). There is no peak tracking or timed torque-trip policy.
Neither a finite excessive torque request nor reported motor torque above
these values triggers an effort stop. Reported effort remains unmodified in
telemetry; it cannot itself be clamped by the host. Nonfinite feedback/commands,
hardware errors and other safety checks remain active. The final command check
still prevents a broken limiter from sending an out-of-bounds command.
This sample-based limiter cannot guarantee actual torque between host updates
and does not replace firmware protections.


When gripper contact limits closing, feedback and trajectory admission use the
same effective motor-command hold. The original requested close target stays
separate for the contact limiter. Arm trajectories can therefore preserve the
reported gripper hold through lift and transfer without relaxing start-position
checks or commanding the fingers fully closed again.

Velocity safety uses three fresh position samples
independently of the control moving average, with two-sample persistence for
ordinary overspeed and immediate action on extreme position-confirmed motion.
Firmware velocity that disagrees with position motion is treated as aliased.
Arm commands remain limited to 2 rad/s. Measured arm speed above 4 rad/s
requests a controlled deceleration and hold; 5 rad/s or greater disables the
actuators. Gripper thresholds are unchanged. Braking allows the initial measured
overspeed but retains position, acceleration, jerk and per-knot displacement
bounds. If no admissible stop can be constructed, disabling remains the fallback.
Hardware errors, invalid/stale feedback and hard joint limits still hard-fault.
Velocity trips log the command sequence, speed scale and each joint's measured
and target state outside the realtime thread. A stopped task never auto-resumes.

Disable sends are retried and require raw disabled-status acknowledgements,
within a 20 ms shutdown budget. Unconfirmed motors remain marked potentially
armed and cannot receive motion commands or be re-armed. The Python state's
`disable_unconfirmed_mask` exposes motor bits 0..6 using the existing ABI v2
reserved word. Shutdown also reports this mask and exits with code 7 if disable
remains unconfirmed. A blocked/broken CAN bus cannot guarantee physical disable:
firmware current/torque limits and the communication-loss watchdog must be
configured and physically verified separately. The daemon does not write them.
