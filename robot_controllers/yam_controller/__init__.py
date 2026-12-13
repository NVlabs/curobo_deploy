# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Python clients for the native YAM controller.

The C++ daemon owns CAN, motor lifecycle, and the real-time control loop. Python
clients communicate through the versioned Unix-socket protocol; they do not own
the bus. `YamControllerProcessClient` provides the application-facing interface.
`MotionClient` and `StateReceiver` expose motion commands and telemetry.

```python
from yam_controller import YamControllerProcessClient

with YamControllerProcessClient("/tmp/yam-controller.sock") as robot:
    state = robot.read_controller_state()
```

For an offline connection, start the daemon with `--fake` as described in the
[native controller guide](../README.md). Complete [commissioning](../docs/commissioning.md)
before operating real motors. The native guide documents admission checks,
startup motion, stop behavior, and shutdown verification.
"""

from yam_controller.motion_client import (
    JOINT_NAMES,
    SOFT_MAX,
    SOFT_MIN,
    STATE_NAMES,
    MotionClient,
    StateReceiver,
)
from yam_controller.process_client import RobotState, YamControllerProcessClient
from yam_controller.yam_controller_client import (
    MAX_TRAJECTORY_SAMPLES,
    ControlMode,
    JointState,
    YamControllerClient,
)

__all__ = [
    "ControlMode",
    "JointState",
    "JOINT_NAMES",
    "MAX_TRAJECTORY_SAMPLES",
    "MotionClient",
    "RobotState",
    "SOFT_MAX",
    "SOFT_MIN",
    "STATE_NAMES",
    "StateReceiver",
    "YamControllerClient",
    "YamControllerProcessClient",
]
