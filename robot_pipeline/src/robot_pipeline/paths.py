# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filesystem locations for source assets and target-specific runtime state."""

from __future__ import annotations

import os
from pathlib import Path

from .perception_metadata import default_perception_bundle

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = Path(
    os.environ.get("ROBOT_PIPELINE_ROOT", PACKAGE_ROOT.parents[1])
).expanduser().resolve()
REPOSITORY_ROOT = PROJECT_ROOT.parent
WORKSPACE_ROOT = REPOSITORY_ROOT.parent
CUROBO_ROOT = Path(
    os.environ.get("CUROBO_ROOT", WORKSPACE_ROOT / "curobo_dev")
).expanduser().resolve()
GRASPGENX_ROOT = Path(
    os.environ.get("GRASPGENX_ROOT", WORKSPACE_ROOT / "grasp_datagen/GraspGenX")
).expanduser().resolve()
ASSETS_ROOT = Path(
    os.environ.get("ROBOT_ASSETS_ROOT", WORKSPACE_ROOT / "robot_assets")
).expanduser().resolve()
YAM_URDF = Path(
    os.environ.get("YAM_URDF_PATH", ASSETS_ROOT / "robots/yam/yam_single.urdf")
).expanduser().resolve()
STATE_ROOT = Path(
    os.environ.get("ROBOT_PIPELINE_STATE_DIR", ASSETS_ROOT / "state")
).expanduser().resolve()
ARTIFACT_ROOT = Path(
    os.environ.get("ROBOT_PIPELINE_ARTIFACT_DIR", ASSETS_ROOT / "artifacts")
).expanduser().resolve()
SCENEFIELDS_ROOT = Path(
    os.environ.get("SCENEFIELDS_ROOT", WORKSPACE_ROOT / "scenefields")
).expanduser().resolve()

PERCEPTION_ARTIFACTS = default_perception_bundle(ARTIFACT_ROOT)
MAPPER_SINGLE_ARTIFACTS = ARTIFACT_ROOT / "mapper/single"
ROBOT_KINEMATICS = ARTIFACT_ROOT / "robot/yam_curobo_kinematics.bin"
ROBOT_HELD_CROP = ARTIFACT_ROOT / "robot/yam_held_crop.bin"
ROBOT_VISUAL = ARTIFACT_ROOT / "robot/yam.vizrobot"
ROBOT_RUNTIME = ARTIFACT_ROOT / "robot/yam_curobo_runtime"
ZED_STATE = STATE_ROOT / "zed"
TABLE_CAMERA_CALIBRATION = ZED_STATE / "table_camera_pose.json"
ROBOT_CONFIG = STATE_ROOT / "robot/resolved_robot.yml"
OUTPUT_ROOT = STATE_ROOT / "output"
