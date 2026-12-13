// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mapping_kernels.h"
#include <robot_deploy/deployment_controls.h>

namespace robot_deploy {
void copy_view_rgba(const std::uint8_t* rgb, std::uint8_t* rgba, std::uint8_t* rotated,
                    int width, int height, int rotation, cudaStream_t stream);
void copy_view_mask(MappingSegmentationInput input, PerceptionSettings settings,
                    ViewSettings view, std::uint32_t* mask, int camera, int cameras,
                    int rotation, cudaStream_t stream);
void copy_view_boxes(MappingSegmentationInput input, PerceptionSettings settings,
                     ViewSettings view, const float* detections, const float* robot,
                     float* boxes, std::uint8_t* colors, int camera, int cameras,
                     int rotation, cudaStream_t stream);
}  // namespace robot_deploy
