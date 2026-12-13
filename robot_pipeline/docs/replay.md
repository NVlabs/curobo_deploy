<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Recorded rendering

Render a recorded native bundle through the same deployment and Viz frontend:

```bash
python robot_pipeline/tools/debug/render_recorded_native.py \
  --bundle /path/to/recorded/bundle \
  --output /path/to/new_render_directory \
  --source-capture /path/to/stereo.npz \
  --hide-controls
```

Run from the repository root with the native bindings and viewer installed.
A CUDA/OpenGL display context is required. Omit `--hide-controls` to include
the interactive panel.

The renderer accepts replay bundles, constructs `ExecutionMode.Preview`, uses
an isolated preference directory, and closes after three captures. It opens no
controller socket. The output directory must be unused. Captures and the output
manifest retain the source/settings provenance.

Replay uses the recording's joints, timestamps, intrinsics, and transforms.
Repeating one observation initializes a map from that observation; it does not
provide additional viewpoints or temporal evidence. Replay checks rendering and
data wiring, while live camera latency and physical execution require their own
measurements.
