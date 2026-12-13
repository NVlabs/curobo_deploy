<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Joint telemetry bars

`Viewer::set_robot_joint_telemetry` accepts a live robot link index, display name,
reported torque, estimated commanded torque, measured velocity, their positive
display limits, and a velocity unit. Python accepts parallel lists; each values
row is `[reported_torque, commanded_torque, velocity, torque_limit, velocity_limit]`.

The fixed dark panel sits above the image inset (bottom right without an image).
It displays up to six angular joints in input order, with torque in the left
column and velocity in the right. Prismatic gripper telemetry is omitted.
Signed bars span ±125% of each limit, with ticks at zero and ±the actual limit.
The fill and current numeric value fade from grey to red between 75% and 100%
of the limit. A white tick shows commanded torque; the fill shows measured torque.
Values beyond the display range saturate the bar, not the numeric readout.
Empty lists clear the panel; updates expire after 500 ms.
These display ranges do not change controller safety limits.

No FK, GPU readback, or additional controller connection is needed for layout.

The shared robot_deploy single-/two-camera pick-and-place UI exposes
**View > Robot > Joint torque / velocity**, enabled initially and remembered
with other viewer settings. It reads controller limits from the motion artifact's
`controller_limits.json`. YAM J0–J5 velocities use rad/s; Grip is not displayed.
Torque is motor Nm, not finger force. Reported torque is motor feedback, not an
independent torque sensor. Command estimate includes feedforward plus motor PD
terms and command clipping/quantization. No extra controller connection is opened.

Validation: `VIZ_TEST_ROBOT_ASSET=/path/to/yam.vizrobot python -m pytest
tests/test_joint_telemetry.py` on a CUDA/OpenGL display. This uses synthetic
feedback and does not connect to a controller or execute robot motion.
