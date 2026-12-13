<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# YAM controller commissioning

The controller's compiled motor mapping and the live firmware settings must
agree. Read the [controller operating contract](../README.md)
before enabling motors. The controller tools support diagnostics, gripper
calibration and friction identification.

## Motor configuration

The host decodes velocity fields with this range in rad/s:

```text
motor:  1  2  3  4  5  6   7
VMAX:   5  5  5  5  5  5  30
```

Verify all motors use MIT mode (`CTRL_MODE=1`) and the expected position/torque
encoding ranges before arming. Register values are live hardware state; inspect
them after power cycles rather than inferring them from source constants.

Keep motor-configuration records outside the source tree. Verify persistence
with a power cycle and independent readback.

Gripper velocity uses its own range. CAN values already include firmware gear
scaling; do not divide decoded velocity by the gear ratio again. The hardware
boundary applies the joint-4 encoder correction exactly once. Revalidate saved
joints and camera calibration when that correction or the robot model changes.

## Readiness procedure

1. Stop command-capable applications and verify controller/service state.
2. With motors disabled, inspect CAN bitrate, bus state, error counters, motor
   registers, measured sign/units, and the host's joint order.
3. Configure firmware torque/current limits and communication watchdogs; verify
   their disable behavior independently of host supervision.
4. Reserve controller CPUs and set the target governor. Verify memory locking,
   FIFO scheduling and affinity with `--strict-rt` before arming.
5. Clear the gripper sweep and six-joint +0.2 rad startup path. Startup calibrates
   and opens the gripper, then performs that relative arm move. The driver does
   not collision-plan startup motion.
6. With reduced load and a clear workspace, check gravity direction, tracking,
   contact limiting, stop/disable paths, command expiry, loss of feedback and
   process disconnect. Measure jitter under representative system load.

The passive `yam_can_diagnostic` tool never transmits. Disabled motors may not
broadcast feedback, in which case an empty trace does not establish a bus fault.
Fake-daemon and vCAN tests remain available before physical checks.

## Friction identification

The friction tool runs one arm joint at a time through direction-paired sweeps
using the production daemon and estimated MIT command torque. It disables
friction compensation during acquisition, saves raw CSV and fitted parameters,
and stops the daemon on exit. Staging and return paths require clearance because
the driver has no self-collision checker. See
[friction calibration](../README.md#commissioning-tools)
and run `friction_calibration.py --help` for arguments. The tool requires explicit
`--arm --supported` acknowledgement. Review travel, clearance, and recovery before use.
