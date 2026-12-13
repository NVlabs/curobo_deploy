# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""# Robot pipeline

The native `robot_deploy::Deployment` owner runs single-camera pick and place:
capture, shared perception, TSDF/ESDF mapping, grasp generation, collision-checked
planning, attachment, controller IPC, and task sequencing. The Python UI presents
that same native runtime. The calibration workspace uses native perception,
robot registration, and explicit planned motion.

## Applications

Use the [operator launcher](../../../deployment/README.md) for installed releases.
Developer entry points are:

- `robot-pipeline --bundle BUNDLE --validate-only`: validate a prepared bundle.
- `robot-pipeline --bundle BUNDLE`: headless preview runtime.
- `robot-pipeline-ui --bundle BUNDLE`: native runtime with the operator UI.
- `robot-camera-calibration --root RELEASE --state STATE --controller-socket SOCKET`:
  calibration workspace against an installed release and existing controller.

Physical execution requires explicit `--execute` and a commissioned, active
controller. Default preview cannot send robot commands. Use the launcher to
coordinate the single camera/controller connection.

[Pick and place](../../docs/pick_place.md) describes preparation, previews, task
execution, drop teaching, and recovery. [Calibration](../../docs/native_calibration.md)
describes collecting stationary poses, planning calibration moves, reviewing the
fit, and applying it. [Recording](../../docs/stereo_recording.md) covers optional task
captures, continuous stereo video, and viewer video during pick and place.

## Build and assets

Build with the [repository workflow](../../docs/native_cpp.md#repository-build), or follow the
[native build guide](../../docs/native_cpp.md) for a headless installation. Dependencies
are external native runtimes from cuRobo, SceneFields, and GraspGenX, plus this
repository's controller and renderer. Keep runtime libraries and exported assets
from matching sources and target GPU/toolchain versions.

Source tools read runtime state/artifacts under a sibling `robot_assets/`
directory by default. [Asset preparation](../../../API.md#robot-assets-and-exports) documents the
overrides and mapper/robot export tools. Package a target bundle with:

```bash
python tools/robot/package_native_bundle.py --spec SOURCE.json --output NEW_BUNDLE
robot-pipeline --bundle NEW_BUNDLE --validate-only
```

Run these commands from `robot_pipeline/`. `SOURCE.json` names the target GPU,
model artifacts, robot geometry, camera calibration, static scene, and policy;
see [native deployment](../../docs/native_cpp.md) for the contract. Generated model
weights, engines, captures, and device-specific catalogs stay outside this repo.

## Source layout

Paths below are relative to `robot_pipeline/`.

- `cpp/`: native deployment, bindings, execution, mapping adapters, and recording.
- `src/robot_pipeline/`: operator/calibration UI and shared runtime utilities.
- `tools/`: target asset export, packaging, verification, and recorded rendering.
- `tests/`: offline contracts, native fixtures, and opt-in target qualification.

See [runtime architecture](../../docs/architecture.md) for ownership, cancellation,
GPU buffer lifetimes, retiming, and attachment semantics. The optional
[recorded renderer](../../docs/replay.md) opens replay bundles in preview mode.

## Tests

```bash
python -m pytest tests
ctest --test-dir ../build/full --output-on-failure
```

Install native bindings first. Camera and target-artifact tests are gated by
explicit environment variables; do not enable them for an offline test run.
"""

from .planning import PlannedMotion, PlanningRuntime, TrajectoryPhase
from .runtime import CudaBufferView, NativeDepthFilter, PerceptionRuntime

__all__ = [
    "CudaBufferView",
    "NativeDepthFilter",
    "PerceptionRuntime",
    "PlannedMotion",
    "PlanningRuntime",
    "TrajectoryPhase",
]
