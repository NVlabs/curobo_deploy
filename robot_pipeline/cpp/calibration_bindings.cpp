// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>

#include "curobo_robot_runtime/pose_calibration.h"

namespace py = pybind11;
using namespace curobo::robot;

template <class Scalar>
std::vector<std::array<Scalar, 3>>
points(const py::array_t<Scalar, py::array::c_style> &array, const char *name) {
  if (array.ndim() != 2 || array.shape(1) != 3)
    throw std::invalid_argument(std::string(name) + " must have shape [N,3]");
  std::vector<std::array<Scalar, 3>> result(array.shape(0));
  if (array.size())
    std::memcpy(result.data(), array.data(), array.nbytes());
  return result;
}

PYBIND11_MODULE(_calibration, module) {
  module.doc() = "Native GPU camera/base registration; does not open devices "
                 "or send robot commands.";
  py::class_<PoseCalibrationConfig>(module, "PoseCalibrationConfig")
      .def(py::init<>())
      .def_readwrite("rotation_samples",
                     &PoseCalibrationConfig::rotation_samples)
      .def_readwrite("coarse_mesh_points",
                     &PoseCalibrationConfig::coarse_mesh_points)
      .def_readwrite("fine_mesh_points",
                     &PoseCalibrationConfig::fine_mesh_points)
      .def_readwrite("coarse_observed_points",
                     &PoseCalibrationConfig::coarse_observed_points)
      .def_readwrite("fine_observed_points",
                     &PoseCalibrationConfig::fine_observed_points)
      .def_readwrite("coarse_iterations",
                     &PoseCalibrationConfig::coarse_iterations)
      .def_readwrite("fine_iterations", &PoseCalibrationConfig::fine_iterations)
      .def_readwrite("coarse_distance", &PoseCalibrationConfig::coarse_distance)
      .def_readwrite("fine_distance", &PoseCalibrationConfig::fine_distance)
      .def_readwrite("icp_huber_delta", &PoseCalibrationConfig::icp_huber_delta)
      .def_readwrite("refine_surface", &PoseCalibrationConfig::refine_surface)
      .def_readwrite("surface_points", &PoseCalibrationConfig::surface_points)
      .def_readwrite("surface_iterations",
                     &PoseCalibrationConfig::surface_iterations)
      .def_readwrite("surface_distance",
                     &PoseCalibrationConfig::surface_distance)
      .def_readwrite("surface_huber_delta",
                     &PoseCalibrationConfig::surface_huber_delta)
      .def_readwrite("minimum_valid_ratio",
                     &PoseCalibrationConfig::minimum_valid_ratio)
      .def_readwrite("random_seed", &PoseCalibrationConfig::random_seed);
  py::class_<PoseCalibrationResult>(module, "PoseCalibrationResult")
      .def_property_readonly("camera_from_base",
                             [](const PoseCalibrationResult &result) {
                               py::array_t<float> value({4, 4});
                               std::memcpy(value.mutable_data(),
                                           result.camera_from_base.data(),
                                           16 * sizeof(float));
                               return value;
                             })
      .def_readonly("success", &PoseCalibrationResult::success)
      .def_readonly("error", &PoseCalibrationResult::error)
      .def_readonly("icp_mean_distance",
                    &PoseCalibrationResult::icp_mean_distance)
      .def_readonly("surface_rms", &PoseCalibrationResult::surface_rms)
      .def_readonly("valid_ratio", &PoseCalibrationResult::valid_ratio)
      .def_readonly("fine_iterations", &PoseCalibrationResult::fine_iterations)
      .def_readonly("surface_iterations",
                    &PoseCalibrationResult::surface_iterations)
      .def_readonly("best_hypothesis", &PoseCalibrationResult::best_hypothesis);
  py::class_<PoseCalibration>(module, "PoseCalibration")
      .def(py::init<const std::string &, PoseCalibrationConfig>(),
           py::arg("kernel_directory"),
           py::arg("config") = PoseCalibrationConfig{},
           py::call_guard<py::gil_scoped_release>())
      .def(
          "detect",
          [](PoseCalibration &owner,
             const py::array_t<float, py::array::c_style> &vertices,
             const py::array_t<int, py::array::c_style> &triangles,
             const py::array_t<float, py::array::c_style> &observed,
             py::object seed) {
            CalibrationMesh mesh{points(vertices, "vertices"),
                                 points(triangles, "triangles")};
            auto observations = points(observed, "observed");
            std::optional<std::array<float, 16>> initial;
            if (!seed.is_none()) {
              auto array =
                  py::cast<py::array_t<float, py::array::c_style>>(seed);
              if (array.ndim() != 2 || array.shape(0) != 4 ||
                  array.shape(1) != 4)
                throw std::invalid_argument("seed must have shape [4,4]");
              initial.emplace();
              std::memcpy(initial->data(), array.data(), 16 * sizeof(float));
            }
            py::gil_scoped_release release;
            return owner.detect(mesh, observations, initial);
          },
          py::arg("vertices").noconvert(), py::arg("triangles").noconvert(),
          py::arg("observed").noconvert(),
          py::arg("camera_from_base") = py::none());
}
