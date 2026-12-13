<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# cuRobo Deploy

![cuRobo Deploy: built-in viewer, recorder, and controller; integrated SceneFields, GraspGenX, and cuRobo runtimes; calibration and pick-and-place applications.](media/curobo-deploy-overview.png)

cuRobo Deploy runs pick and place on a real robot, with camera calibration and
recording.

**Stereo RGB → SceneFields depth and segmentation → TSDF/ESDF scene map →
GraspGenX grasps → cuRobo collision-checked motion → robot control.**

- **Built in:** GPU-native viewer, data/video recorder, and real-time C++ controller.
- **Integrated C++ runtimes:** SceneFields for perception and mapping, GraspGenX
  for grasp generation, and cuRoboV2-Fast for motion planning.
- **Applications:** robot-camera calibration and pick and place.

## Use the application

Install a prepared target-specific `.run` release and open **cuRobo Robot
Launcher**. Use **Activate Robot**, **Camera Calibration**, and **Pick and Place**
from the launcher. Activation is explicit; opening a workspace does not activate
motors. Calibration and pick and place share the camera and controller connection.

| Task | Guide |
| --- | --- |
| Install, update, or package | [Application releases](deployment/README.md) |
| Calibrate the camera | [Camera calibration](robot_pipeline/docs/native_calibration.md) |
| Pick and place | [Operation and recovery](robot_pipeline/docs/pick_place.md) |
| Record data and video | [Recording](robot_pipeline/docs/stereo_recording.md) |
| Commission the controller | [Commissioning](robot_controllers/docs/commissioning.md) |
| Print and assemble fingertips | [Hardware](hardware/fingertips/README.md) |
| Build or integrate | [API, tools, and build guides](API.md) |

## Repository layout

| Directory | Purpose |
| --- | --- |
| `deployment/` | Installer, launcher, and release packaging |
| `robot_pipeline/` | Native application, calibration, recording, and asset tools |
| `robot_controllers/` | CPU daemon, controller clients, and commissioning tools |
| `robot_viz/` | CUDA/OpenGL renderer used by the workspaces |
| `hardware/fingertips/` | Printable STLs and assembly guide |

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution and DCO sign-off guidance.

## License

cuRobo Deploy is released under the [Apache 2.0 license](LICENSE).

The components can also be built and installed independently. Each retains an
Apache-2.0 license file for its installation:

| Component | License | Local license file |
| --- | --- | --- |
| `robot_pipeline/` | Apache-2.0 | [LICENSE](robot_pipeline/LICENSE) |
| `robot_controllers/` | Apache-2.0 | [LICENSE](robot_controllers/LICENSE) |
| `robot_viz/` | Apache-2.0 | [LICENSE](robot_viz/LICENSE) |

Bundled NVIDIA fingertip and CAD assets use Apache-2.0. I2RT and Menagerie robot
assets are downloaded separately and retain their upstream terms in the prepared
directory. See [LICENSE_ASSETS](LICENSE_ASSETS) for details.

| Asset directory | License | Local license file |
| --- | --- | --- |
| [Printable fingertips](hardware/fingertips/) | Apache-2.0 | [LICENSE](LICENSE) |
| [Robot CAD meshes](robot_controllers/yam_controller/assets/assets/robot_cad_flat_toe_20261110/) | Apache-2.0 | [LICENSE](LICENSE) |

## Third-Party Software

This project will download and install additional third-party open source software projects. Review the license terms of these open source projects before use.

Dependency licenses and attributions are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**
