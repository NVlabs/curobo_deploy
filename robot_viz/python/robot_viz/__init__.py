# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""# Robot renderer

`robot_viz` is the CUDA/OpenGL renderer used by the pick-and-place and calibration
workspaces. It displays GPU images, point clouds, TSDF voxels, robot meshes,
trajectory previews, and operator controls. The native renderer is exposed to
Python through pybind11.

## Build

The [repository build](../../../robot_pipeline/docs/native_cpp.md#repository-build) builds and installs the renderer with the
pipeline, using the same cuRobo sources. A component build needs CMake 3.25+,
CUDA, OpenGL, GLEW, FreeGLUT, Python development headers, and pybind11:

```bash
cmake -S robot_viz -B build/viz -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DVIZ_WITH_CUROBO=ON \
  -DVIZ_CUROBO_ROOT=/path/to/curobo_dev
cmake --build build/viz -j4
cmake --install build/viz --prefix "$PWD/build/install"
```

Use a CUDA architecture and Python ABI matching the target. Articulated robot
rendering needs the cuRobo native FK runtime and a matching VIZROB2 visual asset.
The [optional cuRobo build](../../docs/optional_curobo.md) supports image/point-cloud
consumers that do not need articulated robots.

## Data and lifetime contract

The renderer accepts supported contiguous CUDA arrays through
`__cuda_array_interface__`. Validate shape, dtype, capacity, and producer stream
before submission. Keep producers alive until GPU use has completed. Slices must
retain the underlying allocation owner; a raw pointer alone provides no lifetime
guarantee. Host adapters copy and retain their own staging data.

Robot joint order must match the exported robot model. Preview trajectories are
display data; they do not modify measured joints or issue controller commands.
See [joint telemetry](../../docs/joint_telemetry.md) for measured/commanded state.

Viewer recording and browser streaming share the NVENC frame encoder. The
operator's recording controls are documented in the
[pipeline recording guide](../../../robot_pipeline/docs/stereo_recording.md).
`robot_viz.web` supplies `BrowserViewer` and `SharedFrameEncoder`; NVENC availability
must be checked on the target GPU/driver stack.

## Test

```bash
PYTHONPATH="$PWD/build/install" python -m pytest robot_viz/tests
```

Rendering tests that require a display are explicitly gated. CPU import/shape
checks can run without opening a window. See [integration](__init__.py)
for how the pipeline uses the renderer.

## License

First-party code uses [Apache-2.0](../../LICENSE). Integrated ImGui, STB, OpenGL loader,
and NVENC declarations retain their upstream notices in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

### Optional video orientation qualification

With OpenH264 headers and library installed, `VIZ_BUILD_TESTS=ON` also builds
`viz_h264_decode`. Set `VIZ_TEST_NVENC=1` and
`VIZ_TEST_H264_DECODER=/absolute/build/path/viz_h264_decode`, then run
`tests/test_video_orientation.py` on a CUDA/OpenGL display. This uses OpenH264
only as the independent test decoder; application encoding/recording uses NVENC.

# Renderer integration

The pick-and-place UI and calibration workspace use `robot_viz` for GPU images,
scene geometry, robot meshes, and operator controls. Build the renderer with the
same cuRobo checkout and target architecture as the pipeline.

`robot_pipeline.cli.deploy` owns UI presentation and calls the native
`Deployment` owner. `native_ui.py` exposes detailed controls; `operator_ui.py`
provides the guided operator workflow. The renderer never owns the CAN bus.
Trajectory preview is display-only, and physical execution remains an explicit
native/controller operation.

Shared CUDA views must retain allocation ownership and producer synchronization
until use completes. Rendering receives stable snapshots rather than mutable
planner buffers. See [runtime architecture](../../../robot_pipeline/docs/architecture.md)
for threading and cancellation.

Viewer video and browser streaming use the shared native frame encoder. Task
captures and raw stereo have independent queues and metadata; see
[recording](../../../robot_pipeline/docs/stereo_recording.md).
"""

from .web import BrowserViewer

__all__ = ["BrowserViewer", "Selection", "SelectionType", "Viewer", "has_curobo"]
__version__ = "0.1.0"


def __getattr__(name: str):
    """Load the native renderer only when a rendering type is requested."""
    if name in {"Selection", "SelectionType", "Viewer", "has_curobo"}:
        from . import _viz

        value = getattr(_viz, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
