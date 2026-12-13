# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and copy the sole SceneFields center-detector bundle used by deployment."""
from __future__ import annotations

from scenefields.perception import copy_perception_bundle, validate_perception_bundle

__all__ = ["copy_perception_bundle", "validate_perception_bundle", "validate_deployment_perception_bundle"]


def validate_deployment_perception_bundle(directory):
    manifest = validate_perception_bundle(directory, batches=(1,))
    if manifest.get("robot") != "yam":
        raise ValueError("This YAM deployment requires the yam segmentation head")
    return manifest
