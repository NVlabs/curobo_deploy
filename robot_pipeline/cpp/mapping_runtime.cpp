// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "mapping_runtime.h"
#include "scene_core.h"
#include "binding_tensor.h"
namespace robot_deploy {
namespace py = pybind11;
inline py::object output_value(const native::DeviceTensor& t) { return bindings::tensor(t); }
inline py::object output_value(const native::TensorSet& t) { return bindings::tensors(t); }
template <class T>
py::object output_value(const T& v) {
  return py::cast(v);
}
inline py::dict host_arrays(const scene_native::HostTensors& values) {
  py::dict result;
  for (const auto& [key, t] : values) {
    py::array array(py::dtype(t.dtype), t.shape);
    if (array.nbytes() != std::int64_t(t.bytes.size()))
      throw std::runtime_error("Host tensor extent mismatch");
    if (!t.bytes.empty()) std::memcpy(array.mutable_data(), t.bytes.data(), t.bytes.size());
    result[py::str(key)] = array;
  }
  return result;
}
inline py::dict as_dict(const native::DeviceTensor& t) { return bindings::tensor(t); }
inline py::dict as_dict(const native::TensorSet& t) { return bindings::tensors(t); }
inline py::dict as_dict(const scene_native::MappingStats& value) {
  py::dict d;
  d["frame"] = output_value(value.frame);
  d["occupied_voxels"] = output_value(value.occupied_voxels);
  d["required_voxels"] = output_value(value.required_voxels);
  d["truncated"] = output_value(value.truncated);
  d["total_ms"] = output_value(value.total_ms);
  d["tsdf_ms"] = output_value(value.tsdf_ms);
  d["esdf_ms"] = output_value(value.esdf_ms);
  d["input_pack_ms"] = output_value(value.input_pack_ms);
  d["planning_buffer_in_esdf_graph"] = output_value(value.planning_buffer_in_esdf_graph);
  d["esdf_updated"] = output_value(value.esdf_updated);
  d["usb_read_to_planning_esdf_ms"] = output_value(value.usb_read_to_planning_esdf_ms);
  d["inference_to_mapping_ms"] = output_value(value.inference_to_mapping_ms);
  d["mapping_to_planning_esdf_ms"] = output_value(value.mapping_to_planning_esdf_ms);
  d["buffers"] = output_value(value.buffers);
  return d;
}
inline py::dict as_dict(const scene_native::SceneConfig& value) {
  py::dict d;
  d["camera_count"] = output_value(value.camera_count);
  d["image_shape"] = output_value(value.image_shape);
  d["volume_dimensions"] = output_value(value.volume_dimensions);
  d["origin"] = output_value(value.origin);
  d["voxel_size"] = output_value(value.voxel_size);
  d["esdf_shape"] = output_value(value.esdf_shape);
  d["esdf_voxel_size"] = output_value(value.esdf_voxel_size);
  d["semantic_classes"] = output_value(value.semantic_classes);
  d["instance_grid_size"] = output_value(value.instance_grid_size);
  d["planning_excludes_class"] = output_value(value.planning_excludes_class);
  d["minimum_tsdf_weight"] = output_value(value.minimum_tsdf_weight);
  d["decay_factor"] = output_value(value.decay_factor);
  d["frustum_decay_factor"] = output_value(value.frustum_decay_factor);
  d["accumulator_w_max"] = output_value(value.accumulator_w_max);
  return d;
}
inline py::dict as_dict(const scene_native::SelectedInstance& value) {
  py::dict d;
  d["selection_distance_m"] = output_value(value.selection_distance_m);
  d["instance_slot"] = output_value(value.instance_slot);
  d["track_id"] = output_value(value.track_id);
  d["total_voxels"] = output_value(value.total_voxels);
  d["foreground_voxels"] = output_value(value.foreground_voxels);
  d["sampled_points"] = output_value(value.sampled_points);
  d["semantic_probabilities"] = output_value(value.semantic_probabilities);
  d["points"] = output_value(value.points);
  return d;
}
inline py::dict as_dict(const scene_native::MotionConfig& value) {
  py::dict d;
  d["joint_count"] = output_value(value.joint_count);
  d["trajectory_steps"] = output_value(value.trajectory_steps);
  d["phase_count"] = output_value(value.phase_count);
  d["maximum_grasps"] = output_value(value.maximum_grasps);
  d["attachment_sphere_capacity"] = output_value(value.attachment_sphere_capacity);
  d["world_from_robot"] = output_value(value.world_from_robot);
  d["default_joint_position"] = output_value(value.default_joint_position);
  return d;
}
inline py::dict as_dict(const scene_native::GraspPlan& value) {
  py::dict d;
  d["status"] = output_value(value.status);
  d["goalset_index"] = output_value(value.goalset_index);
  d["other_objects_esdf_stream_ms"] = output_value(value.other_objects_esdf_stream_ms);
  d["full_esdf_stream_ms"] = output_value(value.full_esdf_stream_ms);
  d["esdf_build_wall_ms"] = output_value(value.esdf_build_wall_ms);
  d["phase_success"] = output_value(value.phase_success);
  d["trajectory_dt"] = output_value(value.trajectory_dt);
  d["used_rrt"] = output_value(value.used_rrt);
  d["rrt_iterations"] = output_value(value.rrt_iterations);
  d["elapsed_ms"] = output_value(value.elapsed_ms);
  d["buffers"] = output_value(value.buffers);
  return d;
}
inline py::dict as_dict(const scene_native::SimplePlan& value) {
  py::dict d;
  d["success"] = output_value(value.success);
  d["cost"] = output_value(value.cost);
  d["collision_cost"] = output_value(value.collision_cost);
  d["trajectory_dt"] = output_value(value.trajectory_dt);
  d["used_rrt"] = output_value(value.used_rrt);
  d["rrt_iterations"] = output_value(value.rrt_iterations);
  d["elapsed_ms"] = output_value(value.elapsed_ms);
  d["position_error"] = output_value(value.position_error);
  d["orientation_error"] = output_value(value.orientation_error);
  d["planning_attempts"] = output_value(value.planning_attempts);
  d["drop_goal_count"] = output_value(value.drop_goal_count);
  d["drop_goal_index"] = output_value(value.drop_goal_index);
  d["failure_stage"] = output_value(value.failure_stage);
  d["buffers"] = output_value(value.buffers);
  return d;
}
inline py::dict as_dict(const scene_native::AttachmentStatus& value) {
  py::dict d;
  d["state"] = output_value(value.state);
  d["instance_slot"] = output_value(value.instance_slot);
  d["track_id"] = output_value(value.track_id);
  d["point_count"] = output_value(value.point_count);
  d["gathered_point_count"] = output_value(value.gathered_point_count);
  d["voxel_point_count"] = output_value(value.voxel_point_count);
  d["voxel_evaluated"] = output_value(value.voxel_evaluated);
  d["evidence_source"] = output_value(value.evidence_source);
  d["sphere_count"] = output_value(value.sphere_count);
  d["attached_detection_count"] = output_value(value.attached_detection_count);
  return d;
}
inline py::dict as_dict(const scene_native::GraspPreview& value) {
  py::dict d;
  d["positions"] = output_value(value.positions);
  d["phase_dt"] = output_value(value.phase_dt);
  return d;
}
inline py::dict as_dict(const scene_native::DropGoalset& value) {
  py::dict d;
  d["goal_count"] = output_value(value.goal_count);
  d["robot_from_goals"] = output_value(value.robot_from_goals);
  d["esdf_generation"] = output_value(value.esdf_generation);
  d["elapsed_ms"] = output_value(value.elapsed_ms);
  return d;
}
inline py::dict as_dict(const scene_native::HostTensors& values) { return host_arrays(values); }
inline py::dict as_dict(const scene_native::GatherDebug& v) {
  auto d = host_arrays(v.arrays);
  d["status"] = as_dict(v.status);
  d["tsdf_generation"] = v.tsdf_generation;
  d["esdf_generation"] = v.esdf_generation;
  return d;
}
inline py::dict as_dict(const scene_native::TaskObservation& v) {
  py::dict d;
  py::list objects;
  for (const auto& o : v.instances) {
    py::dict a;
    a["track_id"] = o.track_id;
    a["slot"] = o.slot;
    a["class_id"] = o.class_id;
    a["bounds"] = o.bounds;
    objects.append(a);
  }
  d["timestamp_ns"] = v.timestamp_ns;
  d["instances"] = objects;
  return d;
}
inline py::dict as_dict(const scene_native::DownloadedPlan& v) {
  auto d = host_arrays(v.arrays);
  d["trajectory_dt"] = v.trajectory_dt;
  py::list phases;
  for (const auto& p : v.retimed_phases) {
    py::dict a;
    a["spatial_controls"] = p.spatial_controls;
    a["timing_controls"] = p.timing_controls;
    a["duration"] = p.duration;
    a["execution_speed_scale"] = p.execution_speed_scale;
    phases.append(a);
  }
  d["retimed_phases"] = phases;
  return d;
}
class NativeMapperRuntime : public scene_native::NativeMapperRuntime {
 public:
  using scene_native::NativeMapperRuntime::NativeMapperRuntime;
  py::dict integrate(
      const py::dict& outputs,
      py::array_t<float, py::array::c_style | py::array::forcecast> intrinsics,
      py::array_t<float, py::array::c_style | py::array::forcecast> world_from_camera,
      float object_score_threshold, float robot_score_threshold,
      bool compute_esdf, int display_mode,
      int probability_class, std::int64_t usb_read_timestamp_ns,
      std::int64_t inference_completed_timestamp_ns) {
    auto outputs_input = bindings::tensor_inputs(outputs);
    bindings::HostInput<float> intrinsics_input(intrinsics);
    bindings::HostInput<float> world_from_camera_input(world_from_camera);
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::integrate(
          outputs_input, intrinsics_input.view, world_from_camera_input.view,
          object_score_threshold, robot_score_threshold, compute_esdf, display_mode, probability_class,
          usb_read_timestamp_ns, inference_completed_timestamp_ns);
    }();
    return as_dict(result);
  }
  py::dict set_slice(int axis, int slice_index, float distance_range) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::set_slice(axis, slice_index, distance_range);
    }();
    return as_dict(result);
  }
  py::dict cuda_buffers() const {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::cuda_buffers();
    }();
    return as_dict(result);
  }
  py::dict config() const {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::config();
    }();
    return as_dict(result);
  }
  py::dict selected_instance_points(std::array<float, 3> world_position, int maximum_points,
                                    float maximum_distance) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::selected_instance_points(
          world_position, maximum_points, maximum_distance);
    }();
    return as_dict(result);
  }
  py::dict configure_motion(const std::string& artifact_directory,
                            const std::array<float, 16>& world_from_robot, int maximum_grasps) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::configure_motion(artifact_directory,
                                                                 world_from_robot, maximum_grasps);
    }();
    return as_dict(result);
  }
  py::dict plan_grasp(std::uintptr_t grasp_transforms, int grasp_count,
                      const std::array<float, 16>& world_from_source,
                      std::uintptr_t current_joint_position, float approach_offset,
                      float lift_offset, bool lift_in_robot_z, bool double_pass_constrained_phases,
                      int selected_instance_slot, int selected_track_id) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::plan_grasp(
          grasp_transforms, grasp_count, world_from_source, current_joint_position, approach_offset,
          lift_offset, lift_in_robot_z, double_pass_constrained_phases, selected_instance_slot,
          selected_track_id);
    }();
    return as_dict(result);
  }
  py::dict plan_home(std::uintptr_t current_joint_position) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::plan_home(current_joint_position);
    }();
    return as_dict(result);
  }
  py::dict prepare_attachment(std::uintptr_t world_points, int point_count, int instance_slot,
                              int track_id, std::uintptr_t source_from_grasp,
                              const std::array<float, 16>& world_from_source) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::prepare_attachment(
          world_points, point_count, instance_slot, track_id, source_from_grasp, world_from_source);
    }();
    return as_dict(result);
  }
  py::dict attach_geometry(const std::vector<py::dict>& views, int minimum_points) {
    std::vector<native::TensorSet> input;
    for (const auto& view : views) input.push_back(bindings::tensor_inputs(view));
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::attach_geometry(input, minimum_points);
    }();
    return as_dict(result);
  }
  py::dict set_attachment_spheres(const std::vector<std::array<float, 4>>& spheres) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::set_attachment_spheres(spheres);
    }();
    return as_dict(result);
  }
  py::dict release_attachment() {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::release_attachment();
    }();
    return as_dict(result);
  }
  py::dict attachment_status() const {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::attachment_status();
    }();
    return as_dict(result);
  }
  py::dict render_color(py::array_t<float, py::array::c_style | py::array::forcecast> intrinsics,
                        py::array_t<float, py::array::c_style | py::array::forcecast> world,
                        int height, int width) {
    bindings::HostInput<float> intrinsics_input(intrinsics);
    bindings::HostInput<float> world_input(world);
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::render_color(intrinsics_input.view,
                                                             world_input.view, height, width);
    }();
    return as_dict(result);
  }
  py::dict download_gather_debug() {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::download_gather_debug();
    }();
    return as_dict(result);
  }
  py::dict task_observations() {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::task_observations();
    }();
    return as_dict(result);
  }
  py::dict set_measured_joints(const std::vector<float>& joints) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::set_measured_joints(joints);
    }();
    return as_dict(result);
  }
  py::dict task_preview() {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::task_preview();
    }();
    return as_dict(result);
  }
  py::dict grasp_preview(float open_position, float closed_position, float close_duration) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::grasp_preview(open_position, closed_position,
                                                              close_duration);
    }();
    return as_dict(result);
  }
  py::dict preview_task_joint_position(int sample) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::preview_task_joint_position(sample);
    }();
    return as_dict(result);
  }
  py::dict download_task_plan() {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::download_task_plan();
    }();
    return as_dict(result);
  }
  py::dict prepare_drop_goalset(const std::array<float, 16>& world_from_goal, bool force) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::prepare_drop_goalset(world_from_goal, force);
    }();
    return as_dict(result);
  }
  py::dict plan_pose(const std::array<float, 16>& world_from_goal,
                     std::uintptr_t current_joint_position, bool drop_goalset) {
    auto result = [&] {
      py::gil_scoped_release release;
      return scene_native::NativeMapperRuntime::plan_pose(world_from_goal, current_joint_position,
                                                          drop_goalset);
    }();
    return as_dict(result);
  }
};
void bind_mapping_runtime(py::module_& module) {
  py::class_<NativeMapperRuntime>(module, "NativeMapperRuntime")
      .def(py::init<const std::string&, int>(), py::arg("artifact_directory"),
           py::arg("maximum_display_voxels") = 500000)
      .def("load_static_seed", &NativeMapperRuntime::load_static_seed)
      .def("integrate", &NativeMapperRuntime::integrate, py::arg("outputs"), py::arg("intrinsics"),
           py::arg("world_from_camera"), py::arg("object_score_threshold") = 0.5F,
           py::arg("robot_score_threshold") = 0.5F,
           py::arg("compute_esdf") = true, py::arg("display_mode") = 0,
           py::arg("probability_class") = 2, py::arg("usb_read_timestamp_ns") = -1,
           py::arg("inference_completed_timestamp_ns") = -1)
      .def("set_slice", &NativeMapperRuntime::set_slice, py::arg("axis"), py::arg("slice_index"),
           py::arg("distance_range") = 0.15F)
      .def("reset", &NativeMapperRuntime::reset)
      .def("set_tsdf_runtime_parameters", &NativeMapperRuntime::set_tsdf_runtime_parameters,
           py::arg("decay_factor"), py::arg("minimum_tsdf_weight"))
      .def("voxel_semantics", &NativeMapperRuntime::voxel_semantics, py::arg("index"))
      .def("selected_instance_points", &NativeMapperRuntime::selected_instance_points,
           py::arg("world_position"), py::arg("maximum_points") = 3500,
           py::arg("maximum_distance") = 0.1F)
      .def("configure_motion", &NativeMapperRuntime::configure_motion,
           py::arg("artifact_directory"), py::arg("world_from_robot"),
           py::arg("maximum_grasps") = 100)
      .def("plan_grasp", &NativeMapperRuntime::plan_grasp, py::arg("grasp_transforms"),
           py::arg("grasp_count"), py::arg("world_from_source"),
           py::arg("current_joint_position") = 0, py::arg("approach_offset") = -0.15F,
           py::arg("lift_offset") = -0.15F, py::arg("lift_in_robot_z") = false,
           py::arg("double_pass_constrained_phases") = false, py::arg("selected_instance_slot") = 0,
           py::arg("selected_track_id") = -1)
      .def("plan_pose", &NativeMapperRuntime::plan_pose, py::arg("world_from_goal"),
           py::arg("current_joint_position") = 0, py::arg("drop_goalset") = false)
      .def("prepare_drop_goalset", &NativeMapperRuntime::prepare_drop_goalset,
           py::arg("world_from_goal"), py::arg("force") = false)
      .def_property_readonly("esdf_generation", &NativeMapperRuntime::esdf_generation)
      .def_property_readonly("tsdf_generation", &NativeMapperRuntime::tsdf_generation)
      .def("plan_home", &NativeMapperRuntime::plan_home, py::arg("current_joint_position") = 0)
      .def("set_current_joint_position", &NativeMapperRuntime::set_current_joint_position,
           py::arg("joint_position"))
      .def("prepare_attachment", &NativeMapperRuntime::prepare_attachment, py::arg("world_points"),
           py::arg("point_count"), py::arg("instance_slot"), py::arg("track_id"),
           py::arg("source_from_grasp"), py::arg("world_from_source"))
      .def("attach_geometry", &NativeMapperRuntime::attach_geometry,
           py::arg("views"), py::arg("minimum_points"))
      .def("release_attachment", &NativeMapperRuntime::release_attachment)
      .def("set_attachment_spheres", &NativeMapperRuntime::set_attachment_spheres)
      .def("render_color", &NativeMapperRuntime::render_color)
      .def("download_gather_debug", &NativeMapperRuntime::download_gather_debug)
      .def("enable_task_observations", &NativeMapperRuntime::enable_task_observations)
      .def("task_observations", &NativeMapperRuntime::task_observations)
      .def("set_measured_joints", &NativeMapperRuntime::set_measured_joints)
      .def("set_execution_speed_scale", &NativeMapperRuntime::set_execution_speed_scale,
           py::arg("scale"), py::arg("grasp_insertion_scale") = 0.8F)
      .def("tool_pose", &NativeMapperRuntime::tool_pose)
      .def("download_task_plan", &NativeMapperRuntime::download_task_plan)
      .def("task_preview", &NativeMapperRuntime::task_preview)
      .def("grasp_preview", &NativeMapperRuntime::grasp_preview, py::arg("open_position"),
           py::arg("closed_position"), py::arg("close_duration") = 0.6F)
      .def("preview_task_joint_position", &NativeMapperRuntime::preview_task_joint_position)
      .def("attachment_status", &NativeMapperRuntime::attachment_status)
      .def("esdf_slice_distance", &NativeMapperRuntime::esdf_slice_distance, py::arg("index"))
      .def_property_readonly("cuda_buffers", &NativeMapperRuntime::cuda_buffers)
      .def_property_readonly("config", &NativeMapperRuntime::config)
      .def_property_readonly("cuda_stream", &NativeMapperRuntime::cuda_stream);
}

}  // namespace robot_deploy
