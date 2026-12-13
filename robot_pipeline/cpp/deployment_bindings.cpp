// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/deployment.h>
#include "binding_tensor.h"
#include <pybind11/stl/filesystem.h>
namespace py = pybind11;
PYBIND11_MODULE(_deployment, module) {
  using namespace robot_deploy;
  auto execution = py::module_::import("robot_pipeline._execution");
  module.attr("ExecutionMode") = execution.attr("ExecutionMode");
  module.attr("ExecutionSpeeds") = execution.attr("ExecutionSpeeds");
  py::class_<PerceptionSettings>(module, "PerceptionSettings")
      .def(py::init<>())
      .def_readwrite("object_score", &PerceptionSettings::object_score)
      .def_readwrite("robot_score", &PerceptionSettings::robot_score)
      .def_readwrite("object_mask", &PerceptionSettings::object_mask)
      .def_readwrite("robot_mask", &PerceptionSettings::robot_mask)
      .def_readwrite("robot_dilation", &PerceptionSettings::robot_dilation)
      .def_readwrite("decay", &PerceptionSettings::decay)
      .def_readwrite("minimum_weight", &PerceptionSettings::minimum_weight)
      .def_readwrite("tracker_memory", &PerceptionSettings::tracker_memory)
      .def_readwrite("selected_tracker_memory", &PerceptionSettings::selected_tracker_memory)
      .def_readwrite("tracker_center_distance", &PerceptionSettings::tracker_center_distance)
      .def_readwrite("tracker_reacquire_distance", &PerceptionSettings::tracker_reacquire_distance)
      .def_readwrite("tracker_similarity", &PerceptionSettings::tracker_similarity);

  py::class_<PlanningSettings>(module, "PlanningSettings")
      .def(py::init<>())
      .def_readwrite("denoiser", &PlanningSettings::denoiser)
      .def_readwrite("candidates", &PlanningSettings::candidates)
      .def_readwrite("minimum_points_in_volume", &PlanningSettings::minimum_points_in_volume)
      .def_readwrite("minimum_attachment_points", &PlanningSettings::minimum_attachment_points)
      .def_readwrite("approach_offset", &PlanningSettings::approach_offset)
      .def_readwrite("lift_offset", &PlanningSettings::lift_offset)
      .def_readwrite("grasp_score", &PlanningSettings::grasp_score)
      .def_readwrite("selection_radius", &PlanningSettings::selection_radius)
      .def_readwrite("refine", &PlanningSettings::refine)
      .def_readwrite("record_stereo", &PlanningSettings::record_stereo);
  py::class_<ViewSettings>(module, "ViewSettings")
      .def(py::init<>())
      .def_readwrite("mode", &ViewSettings::mode)
      .def_readwrite("probability_class", &ViewSettings::probability_class)
      .def_readwrite("slice_axis", &ViewSettings::slice_axis)
      .def_readwrite("slice_index", &ViewSettings::slice_index)
      .def_readwrite("slice_range", &ViewSettings::slice_range)
      .def_readwrite("integrate", &ViewSettings::integrate)
      .def_readwrite("run", &ViewSettings::run)
      .def_readwrite("show_objects", &ViewSettings::show_objects)
      .def_readwrite("show_robot", &ViewSettings::show_robot);
  py::class_<ObjectStatus>(module, "ObjectStatus")
      .def_readonly("id", &ObjectStatus::id)
      .def_readonly("instance_slot", &ObjectStatus::instance_slot)
      .def_readonly("class_id", &ObjectStatus::class_id)
      .def_readonly("bounds", &ObjectStatus::bounds);
  py::class_<DeploymentStatus>(module, "Status")
      .def_readonly("phase", &DeploymentStatus::phase)
      .def_readonly("error", &DeploymentStatus::error)
      .def_readonly("bundle_identity", &DeploymentStatus::bundle_identity)
      .def_readonly("mode", &DeploymentStatus::mode)
      .def_readonly("run_record", &DeploymentStatus::run_record)
      .def_readonly("latency_record", &DeploymentStatus::latency_record)
      .def_readonly("last_stereo_capture", &DeploymentStatus::last_stereo_capture)
      .def_readonly("camera_fps", &DeploymentStatus::camera_fps)
      .def_readonly("rgb_to_esdf_ms", &DeploymentStatus::rgb_to_esdf_ms)
      .def_readonly("camera_to_esdf_ms", &DeploymentStatus::camera_to_esdf_ms)
      .def_readonly("rgb_queue_age_ms", &DeploymentStatus::rgb_queue_age_ms)
      .def_readonly("rgb_to_inference_ms", &DeploymentStatus::rgb_to_inference_ms)
      .def_readonly("inference_to_mapping_ms", &DeploymentStatus::inference_to_mapping_ms)
      .def_readonly("mapping_to_esdf_ms", &DeploymentStatus::mapping_to_esdf_ms)
      .def_readonly("esdf_ms", &DeploymentStatus::esdf_ms)
      .def_readonly("pending_plan", &DeploymentStatus::pending_plan)
      .def_readonly("controller", &DeploymentStatus::controller)
      .def_readonly("objects", &DeploymentStatus::objects)
      .def_readonly("planning_active", &DeploymentStatus::planning_active)
      .def_readonly("planning_scene_generation", &DeploymentStatus::planning_scene_generation)
      .def_readonly("pose_preview_token", &DeploymentStatus::pose_preview_token)
      .def_readonly("busy", &DeploymentStatus::busy)
      .def_readonly("pose_preview_valid", &DeploymentStatus::pose_preview_valid)
      .def_readonly("pose_preview_joints", &DeploymentStatus::pose_preview_joints)
      .def_readonly("pose_preview_error", &DeploymentStatus::pose_preview_error)
      .def_readonly("perception_calls", &DeploymentStatus::perception_calls)
      .def_readonly("mapping_calls", &DeploymentStatus::mapping_calls)
      .def_readonly("esdf_calls", &DeploymentStatus::esdf_calls)
      .def_readonly("grasp_calls", &DeploymentStatus::grasp_calls)
      .def_readonly("planning_calls", &DeploymentStatus::planning_calls)
      .def_readonly("ik_calls", &DeploymentStatus::ik_calls)
      .def_readonly("frame", &DeploymentStatus::frame)
      .def_readonly("scene_generation", &DeploymentStatus::scene_generation)
      .def_readonly("camera_count", &DeploymentStatus::camera_count)
      .def_readonly("ready", &DeploymentStatus::ready)
      .def_readonly("active", &DeploymentStatus::active)
      .def_readonly("automatic", &DeploymentStatus::automatic)
      .def_readonly("single_pick", &DeploymentStatus::single_pick)
      .def_readonly("retiming_enabled", &DeploymentStatus::retiming_enabled)
      .def_readonly("detection_regions", &DeploymentStatus::detection_regions)
      .def_readonly("camera_intrinsics", &DeploymentStatus::camera_intrinsics)
      .def_readonly("perception", &DeploymentStatus::perception)
      .def_readonly("view", &DeploymentStatus::view)
      .def_readonly("planning", &DeploymentStatus::planning)
      .def_readonly("speeds", &DeploymentStatus::speeds)
      .def_readonly("tool_pose", &DeploymentStatus::tool_pose)
      .def_readonly("drop_pose", &DeploymentStatus::drop_pose)
      .def_readonly("measured_joints", &DeploymentStatus::measured_joints)
      .def_readonly("view_revision", &DeploymentStatus::view_revision)
      .def_readonly("volume_dimensions", &DeploymentStatus::volume_dimensions)
      .def_readonly("volume_origin", &DeploymentStatus::volume_origin)
      .def_readonly("esdf_shape", &DeploymentStatus::esdf_shape)
      .def_readonly("occupied_voxels", &DeploymentStatus::occupied_voxels)
      .def_readonly("attachment_points", &DeploymentStatus::attachment_points)
      .def_readonly("attachment_source", &DeploymentStatus::attachment_source)
      .def_readonly("rejected_frames", &DeploymentStatus::rejected_frames)
      .def_readonly("dropped_views", &DeploymentStatus::dropped_views)
      .def_readonly("inference_ms", &DeploymentStatus::inference_ms)
      .def_readonly("mapping_ms", &DeploymentStatus::mapping_ms)
      .def_readonly("grasp_ms", &DeploymentStatus::grasp_ms)
      .def_readonly("planning_ms", &DeploymentStatus::planning_ms);
  py::class_<FrameLease>(module, "FrameLease")
      .def("__bool__", [](const FrameLease& lease) { return bool(lease); })
      .def("buffers", [](const FrameLease& lease) {
        py::dict out;
        if (!lease) return out;
        auto owner =
            py::capsule(new FrameLease(lease), [](void* p) { delete static_cast<FrameLease*>(p); });
        const auto& view = lease.view();
        py::list images;
        for (const auto& image : view.images) {
          py::dict d;
          const int display_width = image.rotation_quarters % 2 ? image.height : image.width;
          const int display_height = image.rotation_quarters % 2 ? image.width : image.height;
          d["rotation_quarters"] = image.rotation_quarters;
          d["rgb"] = bindings::tensor(
              native::cuda_buffer_descriptor(image.rgb, {image.height, image.width, 3}, "uint8",
                                             image.width * image.height * 3),
              owner);
          d["rgba"] = bindings::tensor(
              native::cuda_buffer_descriptor(image.rgba, {image.height, image.width, 4}, "uint8",
                                             image.width * image.height * 4),
              owner);
          d["depth"] = bindings::tensor(
              native::cuda_buffer_descriptor(image.depth, {image.height, image.width}, "float32",
                                             image.width * image.height * 4),
              owner);
          d["rgba_clockwise"] = bindings::tensor(
              native::cuda_buffer_descriptor(image.rgba_clockwise, {display_height, display_width, 4},
                                             "uint8", image.width * image.height * 4), owner);
          d["mask_clockwise"] = bindings::tensor(
              native::cuda_buffer_descriptor(image.mask_clockwise, {display_height, display_width},
                                             "uint32", image.width * image.height * 4), owner);
          d["boxes_clockwise"] = bindings::tensor(native::cuda_buffer_descriptor(
              image.boxes_clockwise, {image.box_count, 4}, "float32", image.box_count * 16), owner);
          d["boxes_rgba"] = bindings::tensor(native::cuda_buffer_descriptor(
              image.boxes_rgba, {image.box_count, 4}, "uint8", image.box_count * 4), owner);
          images.append(d);
        }
        py::dict visual;
        for (const auto& buffer : view.visual_buffers)
          visual[py::str(buffer.name)] = bindings::tensor(native::cuda_buffer_descriptor(
              buffer.pointer, buffer.shape, buffer.dtype.c_str(), buffer.bytes), owner);
        out["visual"] = visual;
        out["images"] = images;
        out["frame"] = view.frame;
        out["perception"] = py::cast(view.perception);
        out["preview_phase_dt"] = view.preview_phase_dt;
        out["preview_generation"] = view.preview_generation;
        out["preview_joints"] = bindings::tensor(
            native::cuda_buffer_descriptor(view.preview_joints, {view.preview_steps, 7}, "float32",
                                           view.preview_steps * 28),
            owner);
        out["voxels"] =
            bindings::tensor(native::cuda_buffer_descriptor(view.voxels, {view.voxel_count, 4},
                                                            "float32", view.voxel_count * 16),
                             owner);
        out["voxel_rgba"] =
            bindings::tensor(native::cuda_buffer_descriptor(view.voxel_rgba, {view.voxel_count, 4},
                                                            "uint8", view.voxel_count * 4),
                             owner);
        out["slice_voxels"] = bindings::tensor(
            native::cuda_buffer_descriptor(view.slice_voxels, {view.slice_count, 4},
                                           "float32", view.slice_count * 16), owner);
        out["slice_rgba"] = bindings::tensor(
            native::cuda_buffer_descriptor(view.slice_rgba, {view.slice_count, 4},
                                           "uint8", view.slice_count * 4), owner);
        return out;
      });
  py::class_<Deployment>(module, "Deployment")
      .def(py::init<const std::filesystem::path&, ExecutionMode>(), py::arg("bundle"),
           py::arg("mode") = ExecutionMode::Preview, py::call_guard<py::gil_scoped_release>())
      .def("set_speeds", &Deployment::set_speeds, py::call_guard<py::gil_scoped_release>())
      .def("set_perception", &Deployment::set_perception, py::arg("regions"), py::arg("settings") = py::none(), py::call_guard<py::gil_scoped_release>())
      .def("set_view", &Deployment::set_view, py::call_guard<py::gil_scoped_release>())
      .def("set_planning", &Deployment::set_planning, py::call_guard<py::gil_scoped_release>())
      .def("clear_plan", &Deployment::clear_plan, py::call_guard<py::gil_scoped_release>())
      .def("set_gripper", &Deployment::set_gripper, py::call_guard<py::gil_scoped_release>())
      .def("clear_attachment", &Deployment::clear_attachment, py::call_guard<py::gil_scoped_release>())
      .def("set_drop_pose", &Deployment::set_drop_pose, py::call_guard<py::gil_scoped_release>())
      .def("capture_stereo", &Deployment::capture_stereo, py::call_guard<py::gil_scoped_release>())
      .def("set_task_recording", &Deployment::set_task_recording, py::arg("enabled"),
           py::call_guard<py::gil_scoped_release>())
      .def("set_raw_stereo_recording", py::overload_cast<bool, unsigned>(&Deployment::set_raw_stereo_recording),
           py::arg("enabled"), py::arg("fps") = 10, py::call_guard<py::gil_scoped_release>())
      .def("raw_stereo_metadata", &Deployment::raw_stereo_metadata)
      .def("raw_stereo_dropped", &Deployment::raw_stereo_dropped)
      .def("take_raw_stereo", [](Deployment& d) -> py::object {
        auto frame = d.take_raw_stereo();
        if (!frame) return py::none();
        py::dict out;
        out["yuyv"] = py::bytes(reinterpret_cast<const char*>(frame->yuyv.data()), frame->yuyv.size());
        out["width"] = frame->width; out["height"] = frame->height;
        out["capture_timestamp_ns"] = frame->timestamp_ns;
        out["usb_read_monotonic_ns"] = frame->usb_read_ns;
        out["sequence"] = frame->sequence;
        out["timestamp_monotonic"] = frame->timestamp_monotonic;
        out["timestamp_source_soe"] = frame->timestamp_source_soe;
        out["queue_dropped_total"] = frame->dropped;
        return out;
      })
      .def("prepare_home", &Deployment::prepare_home, py::call_guard<py::gil_scoped_release>())
      .def("prepare_pose", &Deployment::prepare_pose, py::arg("pose"), py::arg("drop_goalset") = false, py::call_guard<py::gil_scoped_release>())
      .def("prepare_pick", &Deployment::prepare_pick, py::call_guard<py::gil_scoped_release>())
      .def("execute", &Deployment::execute, py::call_guard<py::gil_scoped_release>())
      .def("preview_pose", &Deployment::preview_pose, py::call_guard<py::gil_scoped_release>())
      .def("prepare_random_pick", &Deployment::prepare_random_pick, py::call_guard<py::gil_scoped_release>())
      .def("finish_auto", &Deployment::finish_auto, py::call_guard<py::gil_scoped_release>())
      .def("start_auto", &Deployment::start_auto, py::call_guard<py::gil_scoped_release>())
      .def("go_home", &Deployment::go_home, py::call_guard<py::gil_scoped_release>())
      .def("save_settings", &Deployment::save_settings)
      .def("stop", &Deployment::stop, py::call_guard<py::gil_scoped_release>())
      .def("reset_fault", &Deployment::reset_fault, py::call_guard<py::gil_scoped_release>())
      .def("status", &Deployment::status, py::call_guard<py::gil_scoped_release>())
      .def("acquire_view", &Deployment::acquire_view, py::call_guard<py::gil_scoped_release>());
}
