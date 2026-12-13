// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "viz/robot.hpp"

#include <type_traits>

// Transform setters must be inaccessible even to native applications. The
// renderer's private cuRobo integration remains free to call them.
template <typename T, typename = void>
struct has_geometry_input : std::false_type {};
template <typename T>
struct has_geometry_input<T, std::void_t<decltype(&T::set_robot_geometry)>>
    : std::true_type {};
template <typename T, typename = void>
struct has_state_input : std::false_type {};
template <typename T>
struct has_state_input<T, std::void_t<decltype(&T::set_robot_state)>>
    : std::true_type {};
template <typename T, typename = void>
struct has_target_input : std::false_type {};
template <typename T>
struct has_target_input<T, std::void_t<decltype(&T::set_robot_target)>>
    : std::true_type {};
template <typename T, typename = void>
struct has_trajectory_input : std::false_type {};
template <typename T>
struct has_trajectory_input<T, std::void_t<decltype(&T::set_robot_trajectory)>>
    : std::true_type {};

static_assert(!has_geometry_input<viz::Viewer>::value);
static_assert(!has_state_input<viz::Viewer>::value);
static_assert(!has_target_input<viz::Viewer>::value);
static_assert(!has_trajectory_input<viz::Viewer>::value);
static_assert(std::is_member_function_pointer_v<decltype(&viz::Robot::set_state)>);
static_assert(std::is_member_function_pointer_v<decltype(&viz::Robot::set_target)>);
static_assert(std::is_member_function_pointer_v<decltype(&viz::Robot::set_trajectory)>);

int main() {
  return viz::has_curobo() == static_cast<bool>(VIZ_EXPECT_CUROBO) ? 0 : 1;
}
