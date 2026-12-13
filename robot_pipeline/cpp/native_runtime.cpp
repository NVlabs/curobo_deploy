// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "perception_bindings.h"
#include "attachment_geometry_bindings.h"
#include "mapping_runtime.h"
#include "planning_runtime.h"
#include "task_policy.h"
#include "camera_controls.h"
namespace py=pybind11;

PYBIND11_MODULE(_native_runtime, module) {
  module.attr("HELD_OBJECT_ROBOT_MASK_DILATION") = robot_deploy::kHeldObjectRobotMaskDilation;
  module.def("get_camera_controls", &robot_deploy::get_camera_controls);
  module.def("set_camera_controls", &robot_deploy::set_camera_controls);
  robot_deploy::bind_attachment_geometry(module);
  module.doc() = "Native CUDA/TensorRT runtime for robot deployment";
  py::class_<robot_deploy::PickPlaceTask>(module, "PickPlaceTask")
      .def(py::init<>())
      .def("select", &robot_deploy::PickPlaceTask::select)
      .def("complete", &robot_deploy::PickPlaceTask::complete)
      .def("confirm", &robot_deploy::PickPlaceTask::confirm)
      .def("go_home", &robot_deploy::PickPlaceTask::go_home)
      .def("robot_mask_dilation", &robot_deploy::PickPlaceTask::robot_mask_dilation)
      .def("mapping_ready", &robot_deploy::PickPlaceTask::mapping_ready,
           py::arg("generation"), py::arg("updates") = 2)
      .def_property_readonly("gather_finished", &robot_deploy::PickPlaceTask::gather_finished)
      .def("gathered", &robot_deploy::PickPlaceTask::gathered,
           py::arg("voxel_count"), py::arg("now"),
           py::arg("minimum_points") = robot_deploy::kMinimumGraspPoints,
           py::arg("retry") = false)
      .def("fail", &robot_deploy::PickPlaceTask::fail)
      .def("drop_failed", &robot_deploy::PickPlaceTask::drop_failed)
      .def("retry_home", &robot_deploy::PickPlaceTask::retry_home)
      .def("retry_transfer", &robot_deploy::PickPlaceTask::retry_transfer)
      .def_property_readonly("drop_reached", &robot_deploy::PickPlaceTask::drop_reached)
      .def("abort", &robot_deploy::PickPlaceTask::abort)
      .def("reset", &robot_deploy::PickPlaceTask::reset)
      .def("discard_grasp", &robot_deploy::PickPlaceTask::discard_grasp)
      .def("tick", &robot_deploy::PickPlaceTask::tick)
      .def_property_readonly("state", &robot_deploy::PickPlaceTask::state)
      .def_property_readonly("error", &robot_deploy::PickPlaceTask::error)
      .def_property_readonly("token", &robot_deploy::PickPlaceTask::token)
      .def_property_readonly("object_id", &robot_deploy::PickPlaceTask::object_id)
      .def_property_readonly("busy", &robot_deploy::PickPlaceTask::busy);
  py::class_<robot_deploy::AutoPickLoop>(module, "AutoPickLoop")
      .def(py::init<>())
      .def("start", &robot_deploy::AutoPickLoop::start)
      .def("stop", &robot_deploy::AutoPickLoop::stop)
      .def("planning_failed", &robot_deploy::AutoPickLoop::planning_failed)
      .def("planning_succeeded", &robot_deploy::AutoPickLoop::planning_succeeded)
      .def("settle", &robot_deploy::AutoPickLoop::settle)
      .def("next", &robot_deploy::AutoPickLoop::next)
      .def("take_empty_home", &robot_deploy::AutoPickLoop::take_empty_home)
      .def_property_readonly("running", &robot_deploy::AutoPickLoop::running)
      .def_property_readonly("status", &robot_deploy::AutoPickLoop::status);
  py::class_<robot_deploy::NativeDepthFilter>(module, "NativeDepthFilter")
      .def(py::init<const std::vector<float>&, int, int>(), py::arg("focal_baselines"),
           py::arg("height") = robot_deploy::kModelHeight,
           py::arg("width") = robot_deploy::kModelWidth)
      .def(
          "filter_cuda",
          &robot_deploy::NativeDepthFilter::filter_cuda,
          py::arg("disparity_pointer"),
          py::arg("depth_pointer"),
          py::arg("stream_pointer"));
  py::class_<robot_deploy::NativeRuntime>(module, "NativeRuntime")
      .def(
          py::init([](const std::string& perception, const std::string& robot,
                      const std::string& maps, bool graph, bool prior_only) {
            return std::make_unique<robot_deploy::NativeRuntime>(
                perception, robot, maps, graph, false, prior_only);
          }),
          py::arg("perception_artifacts"),
          py::arg("robot_model_file"),
          py::arg("calibration_map"),
          py::arg("enable_cuda_graph") = true,
          py::arg("prior_only") = false)
      .def(
          "infer_rgb",
          &robot_deploy::NativeRuntime::infer_rgb,
          py::arg("left_rgb"),
          py::arg("right_rgb"),
          py::arg("robot_joints") = py::none(),
          py::arg("camera_from_base") = py::none(),
          py::arg("intrinsics") = py::none())
      .def(
          "infer_cuda",
          &robot_deploy::NativeRuntime::infer_cuda,
          py::arg("robot_joints") = py::none(),
          py::arg("camera_from_base") = py::none(),
          py::arg("intrinsics") = py::none())
      .def(
          "open_camera",
          &robot_deploy::NativeRuntime::open_camera,
          py::arg("device"),
          py::arg("calibration_map"),
          py::arg("fps") = 60)
      .def(
          "capture",
          &robot_deploy::NativeRuntime::capture,
          py::arg("robot_joints") = py::none(),
          py::arg("camera_from_base") = py::none(),
          py::arg("intrinsics") = py::none())
      .def(
          "robot_sphere_mask_fullres",
          &robot_deploy::NativeRuntime::robot_sphere_mask_fullres)
      .def("close_camera", &robot_deploy::NativeRuntime::close_camera)
      .def("reset_tracker", &robot_deploy::NativeRuntime::reset_tracker)
      .def("set_detection_regions", &robot_deploy::NativeRuntime::set_detection_regions)
      .def("set_robot_mask_dilation", &robot_deploy::NativeRuntime::set_robot_mask_dilation)
      .def(
          "reset_depth_history",
          &robot_deploy::NativeRuntime::reset_depth_history)
      .def("configure_foundation_refresh", &robot_deploy::NativeRuntime::configure_foundation_refresh)
      .def("request_foundation_refresh", &robot_deploy::NativeRuntime::request_foundation_refresh)
      .def("foundation_refresh_stats", &robot_deploy::NativeRuntime::foundation_refresh_stats)
      .def("set_hq_depth_only", &robot_deploy::NativeRuntime::set_hq_depth_only)
      .def(
          "set_tracker_config",
          &robot_deploy::NativeRuntime::set_tracker_config,
          py::arg("maximum_missed_frames"),
          py::arg("focused_maximum_missed_frames"),
          py::arg("base_center_distance"),
          py::arg("maximum_center_distance"),
          py::arg("minimum_feature_similarity"),
          py::arg("focused_track_id") = -1)
      .def_property_readonly(
          "calibration", &robot_deploy::NativeRuntime::calibration)
      .def_property_readonly(
          "robot_joint_names",
          &robot_deploy::NativeRuntime::robot_joint_names)
      .def_property_readonly(
          "cuda_buffers", &robot_deploy::NativeRuntime::cuda_buffers)
      .def_property_readonly(
          "cuda_stream", &robot_deploy::NativeRuntime::cuda_stream)
      .def_property_readonly(
          "cuda_graph_enabled",
          &robot_deploy::NativeRuntime::cuda_graph_enabled);
  robot_deploy::bind_mapping_runtime(module);
  robot_deploy::bind_planning_runtime(module);
}
