<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pick and place

## Before a pick

- Validate the native bundle and camera/robot calibration.
- Enable the object-detection region and start mapping.
- Teach and save a drop pose with enough clearance for the payload.
- For physical execution, start the separate controller and launch with `--execute`.

## Per-object sequence

1. **Select and prepare** — Click a mapped object or explicitly start Auto.
   Freeze its surface points and collision fields for grasp generation and
   planning. GraspGenX generates candidates; cuRobo selects one and plans
   approach, insertion, and lift. Preparation sends no robot commands.
2. **Preview** — The UI plays the plan in green. Manual mode waits for Start;
   Auto proceeds through the same admitted task path. Display playback never
   changes measured joints, mapping or controller state.
3. **Open** — Preflight the grasp phases, then open the gripper and wait for
   acknowledged completion while holding the arm.
4. **Approach and insert** — Execute one admitted retimed spline per phase.
   Keep the configured robot-mask dilation during motion.
5. **Close and lift** — Close with the arm held, confirm completion, then execute
   the planned 15 cm robot-base +Z lift. Insertion and lift use the arm speed
   multiplied by the insertion/lift multiplier (default 0.8).
6. **Gather and attach** — While Holding, set robot-mask dilation to **0 px** and
   integrate two fresh TSDF updates. Measured fingertips seed connected non-robot
   surface voxels. Use cuRobo Cluster fitting with a fixed 32-sphere budget
   directly on the gathered tool-local points if the real-point minimum is met
   (default 1, adjustable 1–200); synthetic seeds do not count. Restore configured
   dilation and wait for two more TSDF/ESDF updates, including on failure.
   An accepted gather requests acknowledged 0.1 kg payload compensation.
   Insufficient geometry follows acknowledged release, detachment and retry/home.
   Cluster is the only attachment fitter. It encloses full mapped cells, with
   the existing 7.5 mm attachment padding and 10 mm held-object margin applied
   separately. Invalid fits and point-capacity overflow reject the attachment.
7. **Transfer** — Plan to the saved drop pose with attached spheres active.
   Continuous Auto allows an initial attempt plus five fresh-map retries.
   Exhausted automatic transfer planning releases, confirms zero payload, clears
   attachment, and selects a different tracked object. The one-object action
   keeps retrying transfer on fresh maps while holding its payload. Manual
   loaded-transfer failure holds for recovery. Controller/admission faults request Hold.
8. **Release** — Open, confirm completion, request zero payload, confirm that
   update, then detach collision geometry.
9. **Next pick or home** — Auto waits five fresh map updates and selects from
   current detections at the drop pose. Manual tasks return home using one
   collision-checked trajectory. Home recovery is bounded at 120 seconds.

Auto goes home after six consecutive failed grasp attempts before retrying.
Two minutes of continuously empty observations trigger home and end the run.
New objects reset that timer. Automatic operation requires Start each session.

## Stop and recording

Stop/Abort invalidates queued work and requests controlled hold. It does not
open the gripper, clear uncertain payload, or send the robot home. Interrupted
commands are not replayed. Clear attached spheres changes collision geometry;
Open and Close are independent acknowledged commands.

Native records contain phases, plan controls, attachment results, controller
acknowledgements and feedback. Task stereo/attachment-debug capture is off by
default; enable it explicitly for each launch. See
[recording](stereo_recording.md) and [runtime architecture](architecture.md).

Geometric admission and attachment evidence do not verify a successful physical
placement. The task does not check that the object landed inside the destination.

## Workspace controls

The viewer opens in **Operator** view. **Debug view** switches to the full controls
below, without restarting capture, resetting maps or counters, changing operational
settings, or interrupting the running task. Operator view shows the scene, camera
inset, status, and these actions:

- **Pick One Random Object** chooses an eligible mapped object in the detection
  region and keeps trying that object until it is released at the saved drop
  pose. Retryable grasp/planning failures use fresh maps; a failed grasp releases
  and retries the same tracked object, and drop planning keeps retrying while
  holding the payload. A recovery opening after a failed grasp does not count as
  a drop. Completion requires reaching the drop pose and acknowledging opening
  and zero payload. It then returns Home and becomes idle without selecting a
  second object.
  **Stop / Hold**, controller faults and nonretryable runtime errors end the action.
  If the region is empty, it waits for a pickable object before choosing one.
- **Start Auto** runs continuous pick/place. **Stop Auto after this cycle** finishes
  the current cycle and returns home. **Stop / Hold** immediately cancels queued
  work and requests controlled hold; it remains visible in both editors.
  When the table becomes empty, Auto returns Home once and waits there for new
  objects. A new detection resumes picking; the existing two-minute empty-region
  timeout still ends Auto if no object arrives. Home moves use fresh collision-
  checked plans and remain cancellable with Stop / Hold.
- **Go Home**, **Open Gripper**, and **Close Gripper** use the existing admitted
  native operations. Conflicting controls are disabled while the runtime is busy.

**Detection Region** centers the camera image and hides the scene. Drag polygon
corners or use **Redraw Region** (Enter closes the polygon). The exterior is dimmed.
Draft edits do not alter detection or mapping. **Save Region** applies the polygon,
waits for native acknowledgement, persists the serial-bound region, and returns to
the scene. **Cancel** restores the previous polygon and layout.

**Drop Pose** hides the camera inset and shows base-frame X/Y/Z translation arrows.
Optional rotation rings edit orientation. A blue ghost shows a successful,
collision-checked native IK result; the measured robot stays solid. Superseded
results are hidden, and transient scene cancellations request a fresh preview.
**Use Current Pose** seeds the marker from measured tool FK. None of these edits
commands motion. **Save Drop Pose** runs native drop-pose planning against a fresh
scene. Only the unchanged candidate with a successful matching plan is committed;
the editor remains open if validation fails. Saving waits for the atomic file
write before reporting success. A valid IK result alone never saves a pose.

The activity cards count native operations for the current viewer session:
SceneFields completed stereo/segmentation pipelines, map integration requests, and
ESDF computations; GraspGenX inference requests; cuRobo planning requests and
editor IK requests. Candidates, diffusion steps, solver iterations, and UI refreshes
are not separate calls. Counts include failed planner requests, survive UI switches
and map resets, and are recorded in each native status record's `activity` object.
Actual execution still plans from the current scene and payload; an earlier saved
drop validation does not authorize replaying that earlier trajectory.

| Tab | Controls |
| --- | --- |
| Detect | Object/robot scores and mask thresholds, robot dilation, detection polygons, tracking gates |
| View | RGB and overlays, point clouds, robot/spheres and telemetry, TSDF display/integration, ESDF slice |
| Operate | Object selection, grasp generation, trajectory preview, pose and home planning |
| Task | Start/Abort/Stop/Home, Auto mode, arm and insertion/lift speeds, attachment minimum, gripper actions, drop-pose teaching |
| Recording | Record data (stereo and task snapshots) or Record viewer, in either view |

Depth uses SceneFields neural stereo and grasp generation uses DDPM20. Settings
apply after a 150 ms pause in editing, at an idle unloaded task boundary. Each
configuration group waits for native acknowledgement. Perception, planning,
speed, and target changes invalidate affected previews; display changes preserve
them. Executing trajectories keep their admitted settings.

RGB orientation follows projected robot-base gravity in 90-degree steps. Object polygons are converted to camera
coordinates for detection and persistence. Every detection-box corner must lie
inside its enabled region; mask crops are clipped to the same polygon on CUDA.
Regions are keyed by camera serial. Drawing drafts do not reset the map.

Scalar preferences, camera orbit, and acknowledged settings are saved and loaded
at startup. Buttons, task execution, and recording require explicit actions.
An Auto checkbox alone does not start a task. Stop cancels queued requests and
consumes simultaneous motion actions.

Drop-pose teaching stores a full `robot_base` tool pose in
`$ROBOT_PIPELINE_STATE_DIR/robot/operator_drop_pose.json`, so it survives calibration
bundle regeneration. Without that environment variable it uses
`bundle/records/operator_drop_pose.json`; existing bundle-local overrides remain
readable. Editing the marker invalidates its
preview; Send requires the current preview token. Geometric preview buffers are
independent of executable spatial/timing spline controls.

Manual gripper commands require fresh acknowledged Holding feedback. Opening
must complete before payload mass is cleared, and the zero-mass acknowledgement
must precede geometry detachment. Stop retains uncertain payload ownership.
