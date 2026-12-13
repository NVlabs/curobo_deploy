# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simple joint-space targets using the controller's existing cubic command path."""

from __future__ import annotations

import math
from typing import Sequence


def joint_target_points(current_position: Sequence[float],
                        target_position: Sequence[float]) -> list[list[float]]:
    """Straight joint-space path with smooth timing, not constant-speed motion.

    Repeated endpoints make the source spline start/end at rest. During servo
    updates the daemon replaces the initial derivatives with its outgoing q/v/a
    for continuous handoff. That first bridge can depart from the straight line.
    """
    if len(current_position) != 7 or len(target_position) != 7:
        raise ValueError("Joint targets require seven joints, including the gripper")
    start = [float(value) for value in current_position]
    target = [float(value) for value in target_position]
    if not all(math.isfinite(value) for value in start + target):
        raise ValueError("Joint target positions must be finite")
    return [start.copy() for _ in range(3)] + [target.copy() for _ in range(4)]
