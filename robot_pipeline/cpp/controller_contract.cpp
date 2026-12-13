// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline admission only: no CAN, IPC, controller loop, or robot commands.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <yam_controller/trajectory.hpp>
#include <yam_controller/hardware_layout.hpp>
#include <robot_deploy/execution.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_controller_contract, m) {
  m.def("arm_joint_encoder_offsets", [] {
    return yam::hardware::kArmJointPositionOffsetsRad;
  });
  m.def("validate_retimed_spline", [](Array spatial, Array timing, double speed,
                                     double gripper, Array held_position) {
    if (spatial.ndim() != 2 || spatial.shape(1) != 6 || spatial.shape(0) < 7 ||
        spatial.shape(0) > yam::kMaxSpatialControls || timing.ndim() != 1 ||
        timing.shape(0) != yam::kTimingControls || held_position.ndim() != 1 ||
        held_position.shape(0) != yam::kDof)
      throw py::value_error("Retimed phase requires 7..70 six-joint controls, 32 timing controls and seven held joints");
    std::vector<std::array<double, 6>> controls(spatial.shape(0));
    for (std::size_t i = 0; i < controls.size(); ++i)
      std::copy_n(spatial.data() + i * 6, 6, controls[i].begin());
    robot_deploy::JointPosition held;
    std::copy_n(held_position.data(), 7, held.begin());
    return robot_deploy::admit_retimed_controls(controls,
        {timing.data(), static_cast<std::size_t>(timing.size())}, speed, gripper, held);
  }, py::arg("spatial_controls"), py::arg("timing_controls"), py::arg("speed_scale"),
     py::arg("gripper_position"), py::arg("held_position"));
  m.def("joint_limits", [] {
    const auto config = yam::ControllerConfig::yamDefaults();
    std::vector<double> lower, upper, acceleration, velocity, effort;
    std::vector<std::string> names;
    for (std::size_t j = 0; j < yam::kDof; ++j) {
      names.push_back("joint" + std::to_string(j + 1));
      lower.push_back(config.limits[j].soft_min);
      upper.push_back(config.limits[j].soft_max);
      acceleration.push_back(config.limits[j].max_acceleration);
      velocity.push_back(config.limits[j].max_velocity);
      effort.push_back(config.limits[j].max_effort);
    }
    py::dict result;
    result["joint_names"] = names;
    result["lower"] = lower;
    result["upper"] = upper;
    result["max_acceleration"] = acceleration;
    result["max_velocity"] = velocity;
    result["max_effort"] = effort;
    return result;
  });
  m.def("validate_phase", [](Array q, Array qd, Array qdd, Array dt,
                              double speed_scale, std::optional<double> gripper_position) {
    if (q.ndim() != 2 || q.shape(1) != yam::kDof || q.shape(0) < 2 ||
        q.shape(0) > yam::kMaxTrajectorySamples || qd.ndim() != 2 ||
        qdd.ndim() != 2 || qd.shape(0) != q.shape(0) ||
        qdd.shape(0) != q.shape(0) || qd.shape(1) != q.shape(1) ||
        qdd.shape(1) != q.shape(1) || dt.ndim() != 1 ||
        dt.shape(0) != q.shape(0) - 1)
      throw py::value_error("Controller phase requires matching (2..81, 7) states and N-1 dt");
    if (gripper_position && !std::isfinite(*gripper_position))
      throw py::value_error("Gripper hold must be finite");
    yam::SampledTrajectoryCommandV2 command;
    command.num_samples = static_cast<std::uint32_t>(q.shape(0));
    command.speed_scale = speed_scale;
    command.valid_until_monotonic_ns = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t s = 0; s < command.num_samples; ++s) {
      for (std::size_t j = 0; j < yam::kDof; ++j) {
        command.position[s][j] = j == 6 && gripper_position ? *gripper_position : q.data()[s * yam::kDof + j];
        command.velocity[s][j] = j == 6 && gripper_position ? 0.0 : qd.data()[s * yam::kDof + j];
        command.acceleration[s][j] = j == 6 && gripper_position ? 0.0 : qdd.data()[s * yam::kDof + j];
      }
      if (s + 1 < command.num_samples) command.segment_dt_s[s] = dt.data()[s];
    }
    yam::KinematicState held;
    for (std::size_t j = 0; j < yam::kDof; ++j)
      held.position[j] = command.position[0][j];
    // Every execution phase starts from Holding, not the planner's initial velocity.
    const auto result = yam::TrajectoryBuilder(yam::ControllerConfig::yamDefaults()).build(command, held);
    if (!result.ok) throw py::value_error("Controller preflight: " + result.message);
    return result.trajectory.durationS();
  }, py::arg("positions"), py::arg("velocities"), py::arg("accelerations"),
     py::arg("segment_dt_s"), py::arg("speed_scale"), py::arg("gripper_position"));
}
