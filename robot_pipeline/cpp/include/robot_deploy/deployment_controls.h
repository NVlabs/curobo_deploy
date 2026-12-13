// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
namespace robot_deploy {
struct PerceptionSettings {
  float object_score{.5F}, robot_score{.2F};
  float object_mask{.34F}, robot_mask{.39F};
  int robot_dilation{11};
  float decay{.569F}, minimum_weight{1.61F};
  int tracker_memory{45}, selected_tracker_memory{300};
  float tracker_center_distance{.03F}, tracker_reacquire_distance{.20F}, tracker_similarity{.70F};
};
struct PlanningSettings {
  int denoiser{0};
  int candidates{100}, minimum_attachment_points{1}, minimum_points_in_volume{1};
  float approach_offset{-.15F}, lift_offset{-.15F}, grasp_score{-1.F}, selection_radius{.1F};
  bool refine{true}, record_stereo{false};
};
struct ViewSettings {
  int mode{}, probability_class{2}, slice_axis{2}, slice_index{};
  float slice_range{.15F};
  bool integrate{true};
  bool run{true}, show_objects{true}, show_robot{true};
};
}  // namespace robot_deploy
