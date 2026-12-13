<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Record data during pick and place

All capture controls are optional and off at launch. The **Recording** section
is available in both Operator and Debug views. It has two independent switches
for **Record data** and **Record viewer**.

## Pick-and-place recording

In the native pick-and-place viewer, choose **Data frame rate** (10, 30, or
60 fps) and enable **Record data**. This starts continuous 720p stereo and
enables task-boundary snapshots together, including the actual attachment
spheres after gathering. The rate is set when a clip starts. The default is
30 fps, and recording starts off on every launch.
Turn it off to stop data capture and flush the clip. Closing the viewer also
flushes pending frames. Changing recording does not invalidate prepared plans
or modify motion settings.
Recording works during observation and pick/place operation, without sending
robot commands. The camera continues at its configured frame rate (60 fps on Ada).

Each toggle interval creates `records/stereo720-<timestamp>/` beside the current
run log, inside the deployment bundle. The viewer shows the destination, number
of saved stereo pairs, dropped samples, and encoder/disk errors.

- `stereo.mp4`: lossy CQ12 HEVC/NVENC, YUV444, 2560×720 side by side; left and right eyes
  are each 1280×720. These are unrectified sensor images, without masks or overlays.
- `frames.jsonl`: frame index, `video_pts_us` (microseconds), driver sequence/timestamp, USB read
  monotonic timestamp, timestamp flags, and queue drops.
  Video PTS preserve pauses; frames are never duplicated.
- `session.json`: encoding settings, completion/error status, counts, camera
  identity/settings, baseline, robot extrinsics, and inference intrinsics.
- `rectification.bin` and `SN<serial>.conf`: copied runtime maps and, when
  available, factory calibration. `factory_calibration_saved` reports availability.
  The runtime maps/intrinsics target inference resolution; use the factory
  calibration to rectify the original 720p images offline.

The original YUYV422 input expands to YUV444 by repeating U/V, with no RGB
conversion or chroma filtering before encoding. Encoding uses preset P4, HQ tune,
VBR with CQ12 and no bitrate target, no B frames/lookahead, and a three-frame GOP.
The codec is lossy: decoded values differ from the source.
Session schema `robot_deploy.raw_stereo/3` records
`lossless: false` and the exact encoder options. Both eyes occupy one video
frame and cannot drift.
The native `robot_viz._video` binding uploads planar YUV444 directly to NVENC.
The application writes fragmented MP4 with one microsecond timestamps, holding
one compressed frame to derive its duration from the next capture. Closing the
clip gives the final frame a nominal duration based on the selected rate. Complete earlier
fragments remain readable if a later write fails. An interrupted recording may
lose the pending frame and a partially written final fragment.
NVENC is required; recording reports failure without falling back to CPU encoding.

The camera thread samples at the selected rate before releasing the driver
buffer. At the negotiated camera rate it queues each captured pair, including when
the USB arrival cadence varies. A bounded
four-pair queue feeds a separate encoder/disk thread, independently of inference
and planning. A slow writer drops whole stereo pairs and reports the count.
No depth labels are generated live; generate pseudo-ground-truth offline.
Driver timestamps are not verified exposure times.

## Task captures

**Record data** also enables task stereo and held-object debug. The CLI option
`robot-pipeline-ui --bundle BUNDLE --record-task-data` starts this same combined
recording. **Map → Capture data snapshot** requests a one-off capture. Native task captures use schema
`robot_deploy.task_capture/1`: rectified stereo inputs at the bundled inference
grid (1280×720), neural depth/masks, capture timestamps and camera calibration,
measured joints/feedback, task/frame identifiers, robot link geometry, and
attachment/TSDF debug data when available. Captures are stored with the native
run records under the bundle's `records/` directory.

The `held_gather_result` capture saves `attachment_spheres_tool` as center XYZ
and radius in the tool frame, plus gathered points, bounds, measured joints,
tool pose, camera transforms, and timestamps. It captures the geometry used
for the attachment overlay without requiring an offline sphere fit.

Native JSONL run records retain task transitions, plan controls and durations,
and the displayed and selected grasp matrices in robot-base coordinates with
their confidence, validity and source indices. Plans and grasps carry host
monotonic timestamps. During raw recording, the run log also stores each fresh
controller feedback sample observed by the deployment loop. Use the sample
timestamps and the stereo frame sidecar to align replay overlays. Task captures
include object ROI masks, boxes and track identifiers when the model provides them. Capture data and
logging use bounded queues: a saturated writer reports failure rather than
silently treating an incomplete capture as complete. Stop/close flush pending
work. Keep free disk space and inspect completion/error metadata before using
a session as a dataset.

## Viewer video

**Record viewer** records the rendered workspace with its overlays. Toggle it
off to finish the video. It works independently of **Record data**.
It uses a separate encoder queue, and stopping finishes asynchronously so the
UI remains responsive. Closing waits for pending encoding to finish. A viewer
video is a visualization; use stereo/task captures for sensor data.

Driver and host timestamps are not verified exposure synchronization. Neural
depth is a prediction, not physical ground truth. Keep capture calibration and
geometry provenance when processing a session. See [recorded rendering](replay.md)
for the preview-only replay workflow.

## Offline native recording regression

Build/install the `robot_viz._video` extension, then run from the repository root:

```bash
ROBOT_TEST_NVENC=1 PYTHONPATH=/absolute/native/install:$PYTHONPATH \
  .venv/bin/python -m pytest -c pytest.ini -q \
  robot_pipeline/tests/test_native_video_recording.py
```

This opt-in test uses synthetic stereo frames and a compatible NVENC GPU. It
opens no cameras or CAN interfaces. It verifies native encoding, clean shutdown,
YUV444/8-bit MP4 configuration, variable timestamps, sidecar records, and exact
compressed access-unit preservation through MP4 mux/demux. It blocks PyAV/GI
imports. This container round trip does not substitute for independent pixel
decoding or physical camera qualification.
