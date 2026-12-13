// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "viz/viewer.hpp"
#include "viz/robot.hpp"
#include "robot_support.hpp"
#include "cuda_array.hpp"
#include "cuda_owners.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace viz {
namespace {

using detail::CudaArray;
using detail::select_stream;
using detail::merge_producer_stream;

struct PythonCudaPointView {
  std::uintptr_t pointer = 0;
  py::ssize_t count = 0;
  std::uintptr_t stream = 0;

  py::dict cuda_array_interface() const {
    py::dict result;
    result["shape"] = py::make_tuple(count, 3);
    result["strides"] = py::none();
    result["typestr"] = "<f4";
    result["data"] = py::make_tuple(pointer, false);
    result["version"] = 3;
    if (stream == 0) {
      result["stream"] = py::none();
    } else {
      result["stream"] = stream;
    }
    return result;
  }
};

template <typename T>
T required_option(const py::dict& options, const char* key) {
  if (!options.contains(key)) {
    throw py::key_error(std::string("missing detection scene option: ") + key);
  }
  return py::cast<T>(options[key]);
}

py::dict detection_object_dict(const DetectionSceneObject& object) {
  py::dict result;
  result["source_index"] = object.source_index;
  result["camera_index"] = object.camera_index;
  result["track_id"] = object.track_id;
  result["class_id"] = object.class_id;
  result["score"] = object.score;
  result["box_xyxy"] = py::make_tuple(
      static_cast<int>(object.box_2d.x_min),
      static_cast<int>(object.box_2d.y_min),
      static_cast<int>(object.box_2d.x_max),
      static_cast<int>(object.box_2d.y_max));
  result["mask_pixels"] = object.mask_pixels;
  result["point_count"] = object.point_count;
  result["representative_pixel"] = py::make_tuple(
      object.representative_x, object.representative_y);
  result["box_3d_index"] = object.box_3d_index;
  if (object.box_3d_index >= 0) {
    result["box_center"] = std::vector<float>(
        object.box_3d.center, object.box_3d.center + 3);
    result["box_half_extent"] = std::vector<float>(
        object.box_3d.half_extent, object.box_3d.half_extent + 3);
    result["box_quaternion_xyzw"] = std::vector<float>(
        object.box_3d.quaternion_xyzw,
        object.box_3d.quaternion_xyzw + 4);
  }
  return result;
}

py::dict detection_scene_dict(const DetectionSceneResult& scene) {
  py::list objects;
  for (const DetectionSceneObject& object : scene.objects) {
    objects.append(detection_object_dict(object));
  }
  const DetectionSceneStats& stats = scene.stats;
  py::dict stats_dict;
  stats_dict["decoded_detections"] = stats.decoded_detections;
  stats_dict["decoded_objects"] = stats.decoded_objects;
  stats_dict["visible_objects"] = stats.visible_objects;
  stats_dict["visible_object_ids"] = stats.visible_object_ids;
  stats_dict["point_count"] = stats.point_count;
  stats_dict["valid_depth_count"] = stats.valid_depth_count;
  stats_dict["robot_point_count"] = stats.robot_point_count;
  stats_dict["robot_mask_pixels"] = stats.robot_mask_pixels;
  stats_dict["object_mask_pixels"] = stats.object_mask_pixels;
  stats_dict["robot_visible"] = stats.robot_visible;
  stats_dict["focus_visible"] = stats.focus_visible;
  int box_count = 0;
  for (const DetectionSceneObject& object : scene.objects) {
    box_count = std::max(box_count, object.box_3d_index + 1);
  }
  stats_dict["boxes_3d"] = box_count;
  py::dict result;
  result["objects"] = std::move(objects);
  result["stats"] = std::move(stats_dict);
  return result;
}

py::object detection_selection_object(
    const std::optional<DetectionSceneSelection>& selection) {
  if (!selection.has_value()) return py::none();
  py::dict result;
  result["source_index"] = selection->source_index;
  result["track_id"] = selection->track_id;
  result["class_id"] = selection->class_id;
  result["score"] = selection->score;
  result["pixel"] = py::make_tuple(selection->image_x, selection->image_y);
  result["world_point"] = selection->world_point;
  result["camera_point"] = selection->camera_point;
  return std::move(result);
}

class PythonViewer {
 public:
  PythonViewer(int width, int height, std::string title, int cuda_device,
               float point_size)
      : viewer_([&] {
          ViewerConfig config;
          config.width = width;
          config.height = height;
          config.title = std::move(title);
          config.cuda_device = cuda_device;
          config.point_size = point_size;
          return config;
        }()) {}

  void set_point_cloud(py::object xyz_object, py::object rgba_object,
                       py::object stream_object) {
    CudaArray xyz(std::move(xyz_object));
    xyz.require_type('f', 4, "xyz");
    xyz.require_shape({-1, 3}, "xyz");
    xyz.require_c_contiguous(sizeof(float), "xyz");
    PointCloudView view;
    view.xyz = reinterpret_cast<const float*>(xyz.pointer);
    view.count = static_cast<std::size_t>(xyz.shape[0]);

    std::vector<py::object> owners;
    owners.push_back(xyz.owner);
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "rgba");
      rgba->require_shape({xyz.shape[0], 4}, "rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "rgba");
      merge_producer_stream(xyz, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(xyz, stream_object);
    guarded_update(stream, [&] { viewer_.set_point_cloud(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  void set_sparse_voxels(py::object object, py::object rgba_object,
                         py::object stream_object) {
    CudaArray array(std::move(object));
    array.require_type('f', 4, "voxels");
    array.require_shape({-1, 4}, "voxels");
    array.require_c_contiguous(sizeof(float), "voxels");
    SparseVoxelView view;
    view.voxels = reinterpret_cast<const SparseVoxel*>(array.pointer);
    view.count = static_cast<std::size_t>(array.shape[0]);
    std::vector<py::object> owners{array.owner};
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "rgba");
      rgba->require_shape({array.shape[0], 4}, "rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "rgba");
      merge_producer_stream(array, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(array, stream_object);
    guarded_update(stream, [&] { viewer_.set_sparse_voxels(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  void set_esdf_slice(py::object object, py::object rgba_object,
                      py::object stream_object) {
    CudaArray array(std::move(object));
    array.require_type('f', 4, "voxels");
    array.require_shape({-1, 4}, "voxels");
    array.require_c_contiguous(sizeof(float), "voxels");
    SparseVoxelView view;
    view.voxels = reinterpret_cast<const SparseVoxel*>(array.pointer);
    view.count = static_cast<std::size_t>(array.shape[0]);
    std::vector<py::object> owners{array.owner};
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "rgba");
      rgba->require_shape({array.shape[0], 4}, "rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "rgba");
      merge_producer_stream(array, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(array, stream_object);
    guarded_update(stream, [&] { viewer_.set_esdf_slice(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  void set_image(py::object object, py::object stream_object) {
    CudaArray array(std::move(object));
    array.require_type('u', 1, "image");
    array.require_shape({-1, -1, 4}, "image");
    const std::size_t row_bytes = static_cast<std::size_t>(array.shape[1]) * 4U;
    const std::size_t pitch = array.row_pitch(sizeof(std::uint8_t), row_bytes);
    const cudaStream_t stream = select_stream(array, stream_object);
    ImageView view{reinterpret_cast<const std::uint8_t*>(array.pointer),
                   static_cast<int>(array.shape[1]), static_cast<int>(array.shape[0]),
                   pitch};
    guarded_update(stream, [&] { viewer_.set_image(view, stream); });
    pending_.retain(stream, {array.owner});
  }

  void set_mask(py::object object, py::object stream_object,
                std::uint32_t robot_label, std::uint32_t label_offset) {
    CudaArray array(std::move(object));
    array.require_type('u', 4, "mask");
    array.require_shape({-1, -1}, "mask");
    const std::size_t row_bytes =
        static_cast<std::size_t>(array.shape[1]) * sizeof(std::uint32_t);
    const std::size_t pitch = array.row_pitch(sizeof(std::uint32_t), row_bytes);
    const cudaStream_t stream = select_stream(array, stream_object);
    MaskView view{reinterpret_cast<const std::uint32_t*>(array.pointer),
                  static_cast<int>(array.shape[1]), static_cast<int>(array.shape[0]),
                  pitch, robot_label, label_offset};
    guarded_update(stream, [&] { viewer_.set_mask(view, stream); });
    pending_.retain(stream, {array.owner});
  }

  void set_boxes_2d(py::object object, py::object rgba_object,
                    py::object stream_object) {
    CudaArray array(std::move(object));
    array.require_type('f', 4, "boxes_2d");
    array.require_shape({-1, 4}, "boxes_2d");
    array.require_c_contiguous(sizeof(float), "boxes_2d");
    Box2DView view;
    view.boxes = reinterpret_cast<const Box2D*>(array.pointer);
    view.count = static_cast<std::size_t>(array.shape[0]);
    std::vector<py::object> owners{array.owner};
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "2D box rgba");
      rgba->require_shape({array.shape[0], 4}, "2D box rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "2D box rgba");
      merge_producer_stream(array, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(array, stream_object);
    guarded_update(stream, [&] { viewer_.set_boxes_2d(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  void set_boxes_3d(py::object object, py::object rgba_object,
                    py::object stream_object) {
    CudaArray array(std::move(object));
    array.require_type('f', 4, "boxes_3d");
    array.require_shape({-1, 10}, "boxes_3d");
    array.require_c_contiguous(sizeof(float), "boxes_3d");
    Box3DView view;
    view.boxes = reinterpret_cast<const Box3D*>(array.pointer);
    view.count = static_cast<std::size_t>(array.shape[0]);
    std::vector<py::object> owners{array.owner};
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "3D box rgba");
      rgba->require_shape({array.shape[0], 4}, "3D box rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "3D box rgba");
      merge_producer_stream(array, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(array, stream_object);
    guarded_update(stream, [&] { viewer_.set_boxes_3d(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  py::dict update_detection_scene(
      py::object rgb_object, py::object depth_object,
      py::object boxes_object, py::object scores_object,
      py::object valid_object, py::object class_ids_object,
      py::object track_ids_object, py::object roi_object,
      py::object robot_score_object, py::object robot_probability_object,
      const std::vector<std::array<float, 4>>& camera_intrinsics,
      const std::vector<std::array<float, 16>>& world_from_camera_cv,
      const py::dict& options, py::object stream_object) {
    CudaArray rgb(std::move(rgb_object));
    CudaArray depth(std::move(depth_object));
    CudaArray boxes(std::move(boxes_object));
    CudaArray scores(std::move(scores_object));
    CudaArray valid(std::move(valid_object));
    CudaArray class_ids(std::move(class_ids_object));
    CudaArray track_ids(std::move(track_ids_object));
    CudaArray roi(std::move(roi_object));
    CudaArray robot_score(std::move(robot_score_object));
    CudaArray robot_probability(std::move(robot_probability_object));
    rgb.require_type('u', 1, "scene RGB");
    rgb.require_shape({-1, -1, 3}, "scene RGB");
    rgb.require_c_contiguous(sizeof(std::uint8_t), "scene RGB");
    depth.require_type('f', 4, "scene depth");
    depth.require_shape({rgb.shape[0], rgb.shape[1]}, "scene depth");
    depth.require_c_contiguous(sizeof(float), "scene depth");
    boxes.require_type('f', 4, "scene boxes");
    boxes.require_shape({-1, 4}, "scene boxes");
    boxes.require_c_contiguous(sizeof(float), "scene boxes");
    const py::ssize_t capacity = boxes.shape[0];
    scores.require_type('f', 4, "scene scores");
    scores.require_shape({capacity}, "scene scores");
    valid.require_type('i', 4, "scene validity");
    valid.require_shape({capacity}, "scene validity");
    class_ids.require_type('i', 4, "scene class IDs");
    class_ids.require_shape({capacity}, "scene class IDs");
    track_ids.require_type('i', 4, "scene track IDs");
    track_ids.require_shape({capacity}, "scene track IDs");
    roi.require_type('f', 4, "scene ROI probabilities");
    roi.require_shape({capacity, -1, -1}, "scene ROI probabilities");
    roi.require_c_contiguous(sizeof(float), "scene ROI probabilities");
    robot_score.require_type('f', 4, "scene robot score");
    robot_score.require_shape({1}, "scene robot score");
    robot_probability.require_type('f', 4, "scene robot probability");
    robot_probability.require_shape(
        {rgb.shape[0], rgb.shape[1]}, "scene robot probability");
    robot_probability.require_c_contiguous(
        sizeof(float), "scene robot probability");
    if (camera_intrinsics.empty() ||
        camera_intrinsics.size() != world_from_camera_cv.size() ||
        rgb.shape[1] % static_cast<py::ssize_t>(camera_intrinsics.size()) != 0) {
      throw py::value_error(
          "scene cameras must equally partition the composite image");
    }
    const std::array<const CudaArray*, 9> other_arrays{
        &depth, &boxes, &scores, &valid, &class_ids, &track_ids, &roi,
        &robot_score, &robot_probability};
    for (const CudaArray* array : other_arrays) {
      merge_producer_stream(rgb, *array, stream_object);
    }
    DetectionSceneView view;
    view.rgb = reinterpret_cast<const std::uint8_t*>(rgb.pointer);
    view.depth = reinterpret_cast<const float*>(depth.pointer);
    view.boxes_xyxy = reinterpret_cast<const float*>(boxes.pointer);
    view.scores = reinterpret_cast<const float*>(scores.pointer);
    view.valid = reinterpret_cast<const std::int32_t*>(valid.pointer);
    view.class_ids = reinterpret_cast<const std::int32_t*>(class_ids.pointer);
    view.track_ids = reinterpret_cast<const std::int32_t*>(track_ids.pointer);
    view.roi_probabilities = reinterpret_cast<const float*>(roi.pointer);
    view.robot_score = reinterpret_cast<const float*>(robot_score.pointer);
    view.robot_probability =
        reinterpret_cast<const float*>(robot_probability.pointer);
    view.width = static_cast<int>(rgb.shape[1]);
    view.height = static_cast<int>(rgb.shape[0]);
    view.detection_capacity = static_cast<int>(capacity);
    view.roi_height = static_cast<int>(roi.shape[1]);
    view.roi_width = static_cast<int>(roi.shape[2]);
    view.cameras.reserve(camera_intrinsics.size());
    const std::vector<bool> camera_visibility =
        required_option<std::vector<bool>>(options, "camera_visibility");
    if (camera_visibility.size() != camera_intrinsics.size()) {
      throw py::value_error("camera visibility must match scene cameras");
    }
    for (std::size_t index = 0; index < camera_intrinsics.size(); ++index) {
      DetectionCamera camera;
      camera.fx = camera_intrinsics[index][0];
      camera.fy = camera_intrinsics[index][1];
      camera.cx = camera_intrinsics[index][2];
      camera.cy = camera_intrinsics[index][3];
      camera.visible = camera_visibility[index] ? 1 : 0;
      std::copy(world_from_camera_cv[index].begin(),
                world_from_camera_cv[index].end(),
                camera.world_from_camera_cv);
      view.cameras.push_back(camera);
    }
    view.show_objects = required_option<bool>(options, "show_objects");
    view.show_selected_track_only =
        required_option<bool>(options, "show_selected_track_only");
    view.suppress_robot_overlap_objects =
        required_option<bool>(options, "suppress_robot_overlap_objects");
    view.draw_3d_boxes = required_option<bool>(options, "draw_3d_boxes");
    view.show_3d_labels = required_option<bool>(options, "show_3d_labels");
    view.semantic_view = required_option<bool>(options, "semantic_view");
    view.robot_points_only = options.contains("robot_points_only") &&
        py::cast<bool>(options["robot_points_only"]);
    view.color_by_camera = required_option<bool>(options, "color_by_camera");
    view.update_image = !options.contains("update_image") ||
        py::cast<bool>(options["update_image"]);
    view.focused_track_id =
        required_option<std::int32_t>(options, "focused_track_id");
    view.object_score_threshold =
        required_option<float>(options, "object_score_threshold");
    view.robot_score_threshold =
        required_option<float>(options, "robot_score_threshold");
    view.object_mask_threshold =
        required_option<float>(options, "object_mask_threshold");
    view.robot_mask_threshold =
        required_option<float>(options, "robot_mask_threshold");
    view.maximum_object_robot_overlap =
        required_option<float>(options, "max_object_robot_overlap");
    view.mask_alpha = required_option<float>(options, "mask_alpha");
    view.minimum_depth = required_option<float>(options, "depth_min");
    view.maximum_depth = required_option<float>(options, "depth_max");
    view.point_size = required_option<float>(options, "point_size");
    view.point_stride = required_option<int>(options, "point_stride");
    view.minimum_3d_box_points =
        required_option<int>(options, "min_3d_box_points");
    const cudaStream_t stream = select_stream(rgb, stream_object);
    DetectionSceneResult result;
    guarded_update(stream, [&] {
      result = viewer_.update_detection_scene(view, stream);
    });
    return detection_scene_dict(result);
  }

  py::object resolve_detection_selection(const Selection& selection) {
    return detection_selection_object(
        viewer_.resolve_detection_selection(selection));
  }

  py::object resolve_detection_pixel(int x, int y) {
    return detection_selection_object(viewer_.resolve_detection_pixel(x, y));
  }

  py::object resolve_detection_track(std::int32_t track_id) {
    return detection_selection_object(
        viewer_.resolve_detection_track(track_id));
  }

  py::object detection_points_camera(std::int32_t track_id,
                                     std::size_t maximum_points,
                                     py::object stream_object) {
    const std::uintptr_t stream_value = stream_object.is_none()
                                            ? 0U
                                            : py::cast<std::uintptr_t>(
                                                  stream_object);
    DevicePointView view = viewer_.detection_points_camera(
        track_id, maximum_points,
        reinterpret_cast<cudaStream_t>(stream_value));
    if (view.xyz == nullptr) return py::none();
    return py::cast(PythonCudaPointView{
        reinterpret_cast<std::uintptr_t>(view.xyz),
        static_cast<py::ssize_t>(view.count), stream_value});
  }

  void set_mesh_geometry(py::object vertices_object, py::object faces_object,
                         py::object stream_object) {
    CudaArray vertices(std::move(vertices_object));
    CudaArray faces(std::move(faces_object));
    vertices.require_type('f', 4, "mesh vertices");
    vertices.require_shape({-1, 3}, "mesh vertices");
    vertices.require_c_contiguous(sizeof(float), "mesh vertices");
    faces.require_type('u', 4, "mesh faces");
    faces.require_shape({-1, 3}, "mesh faces");
    faces.require_c_contiguous(sizeof(std::uint32_t), "mesh faces");
    merge_producer_stream(vertices, faces, stream_object);
    const cudaStream_t stream = select_stream(vertices, stream_object);
    MeshGeometryView view{
        reinterpret_cast<const float*>(vertices.pointer),
        reinterpret_cast<const std::uint32_t*>(faces.pointer),
        static_cast<std::size_t>(vertices.shape[0]),
        static_cast<std::size_t>(faces.shape[0]),
    };
    guarded_update(stream, [&] { viewer_.set_mesh_geometry(view, stream); });
    pending_.retain(stream, {vertices.owner, faces.owner});
  }

  void set_mesh_instances(py::object transforms_object, py::object rgba_object,
                          py::object stream_object) {
    CudaArray transforms(std::move(transforms_object));
    transforms.require_type('f', 4, "mesh transforms");
    transforms.require_shape({-1, 4, 4}, "mesh transforms");
    transforms.require_c_contiguous(sizeof(float), "mesh transforms");
    MeshInstanceView view;
    view.transforms = reinterpret_cast<const float*>(transforms.pointer);
    view.count = static_cast<std::size_t>(transforms.shape[0]);
    std::vector<py::object> owners{transforms.owner};
    std::optional<CudaArray> rgba;
    if (!rgba_object.is_none()) {
      rgba.emplace(std::move(rgba_object));
      rgba->require_type('u', 1, "mesh instance rgba");
      rgba->require_shape({transforms.shape[0], 4}, "mesh instance rgba");
      rgba->require_c_contiguous(sizeof(std::uint8_t), "mesh instance rgba");
      merge_producer_stream(transforms, *rgba, stream_object);
      view.rgba = reinterpret_cast<const std::uint8_t*>(rgba->pointer);
      owners.push_back(rgba->owner);
    }
    const cudaStream_t stream = select_stream(transforms, stream_object);
    guarded_update(stream, [&] { viewer_.set_mesh_instances(view, stream); });
    pending_.retain(stream, std::move(owners));
  }

  std::vector<std::int32_t> set_scored_mesh_instances(
      py::object transforms_object, py::object scores_object,
      const std::array<float, 16>& world_from_source,
      std::size_t maximum_instances, float minimum_score,
      py::object stream_object) {
    CudaArray transforms(std::move(transforms_object));
    CudaArray scores(std::move(scores_object));
    transforms.require_type('f', 4, "scored mesh transforms");
    transforms.require_shape({-1, 4, 4}, "scored mesh transforms");
    transforms.require_c_contiguous(sizeof(float), "scored mesh transforms");
    scores.require_type('f', 4, "mesh instance scores");
    scores.require_shape({transforms.shape[0]}, "mesh instance scores");
    scores.require_c_contiguous(sizeof(float), "mesh instance scores");
    merge_producer_stream(transforms, scores, stream_object);
    ScoredMeshInstanceView view;
    view.transforms = reinterpret_cast<const float*>(transforms.pointer);
    view.scores = reinterpret_cast<const float*>(scores.pointer);
    view.count = static_cast<std::size_t>(transforms.shape[0]);
    view.world_from_source = world_from_source;
    const cudaStream_t stream = select_stream(transforms, stream_object);
    std::vector<std::int32_t> result;
    guarded_update(stream, [&] {
      result = viewer_.set_scored_mesh_instances(
          view, maximum_instances, minimum_score, stream);
    });
    pending_.retain(stream, {transforms.owner, scores.owner});
    return result;
  }

  void load_robot(const std::string& asset_path, std::size_t trajectory_steps,
                  float trajectory_alpha,
                  const std::array<float, 16>& world_from_robot) {
    detail::require_curobo();
    robot_.reset();
    viewer_.clear_robot();
    RobotConfig config;
    config.asset_path = asset_path;
    config.trajectory_steps = trajectory_steps;
    config.trajectory_alpha = trajectory_alpha;
    config.world_from_robot = world_from_robot;
    robot_ = std::make_unique<Robot>(viewer_, std::move(config));
  }

  void set_robot_spheres(py::object object, const std::array<float,16>& world,
                         py::object stream_object) {
    CudaArray spheres(std::move(object));
    spheres.require_type('f', 4, "robot spheres");
    spheres.require_shape({-1, 4}, "robot spheres");
    spheres.require_c_contiguous(sizeof(float), "robot spheres");
    const cudaStream_t stream = select_stream(spheres, stream_object);
    guarded_update(stream, [&] {
      viewer_.set_robot_spheres(reinterpret_cast<const float*>(spheres.pointer),
                                spheres.shape[0], world, stream);
    });
    pending_.retain(stream, {spheres.owner});
  }
  void clear_robot_spheres() { viewer_.clear_robot_spheres(); }
  void set_robot_spheres_visible(bool visible, py::object stream_object) {
    require_robot();
    const cudaStream_t stream = stream_object.is_none()
                                    ? nullptr
                                    : reinterpret_cast<cudaStream_t>(
                                          py::cast<std::uintptr_t>(stream_object));
    guarded_update(stream, [&] { robot_->set_spheres_visible(visible, stream); });
  }

  void set_robot_joint_state(py::object positions_object,
                             py::object stream_object) {
    require_robot();
    if (py::isinstance<py::array>(positions_object)) {
      auto positions = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(
          positions_object);
      if (!positions || positions.ndim() != 1 ||
          positions.shape(0) != static_cast<py::ssize_t>(robot_->joint_count()))
        throw py::value_error("host robot joint state must be convertible to float32 [joint_count]");
      const cudaStream_t stream = stream_object.is_none()
                                      ? nullptr
                                      : reinterpret_cast<cudaStream_t>(
                                            py::cast<std::uintptr_t>(stream_object));
      guarded_update(stream, [&] {
        robot_->set_state_host(positions.data(), robot_->joint_count(), stream);
      });
      return;
    }
    CudaArray positions(std::move(positions_object));
    positions.require_type('f', 4, "robot joint state");
    positions.require_shape(
        {static_cast<py::ssize_t>(robot_->joint_count())}, "robot joint state");
    positions.require_c_contiguous(sizeof(float), "robot joint state");
    const cudaStream_t stream = select_stream(positions, stream_object);
    guarded_update(stream, [&] {
      robot_->set_state(
          RobotJointStateView{reinterpret_cast<const float*>(positions.pointer),
                              robot_->joint_count()},
          stream);
    });
    pending_.retain(stream, {positions.owner});
  }

  void set_robot_target_joint_state(py::object positions_object,
                                   py::object stream_object) {
    require_robot();
    if (py::isinstance<py::array>(positions_object)) {
      auto positions = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(positions_object);
      if (!positions || positions.ndim() != 1 || positions.shape(0) != static_cast<py::ssize_t>(robot_->joint_count()))
        throw py::value_error("host robot joint target requires float32 [joint_count]");
      const cudaStream_t stream = stream_object.is_none() ? nullptr : reinterpret_cast<cudaStream_t>(py::cast<std::uintptr_t>(stream_object));
      guarded_update(stream, [&] { robot_->set_target_host(positions.data(), robot_->joint_count(), stream); });
      return;
    }
    CudaArray positions(std::move(positions_object));
    positions.require_type('f', 4, "robot joint target");
    positions.require_shape(
        {static_cast<py::ssize_t>(robot_->joint_count())}, "robot joint target");
    positions.require_c_contiguous(sizeof(float), "robot joint target");
    const cudaStream_t stream = select_stream(positions, stream_object);
    guarded_update(stream, [&] {
      robot_->set_target(
          RobotJointStateView{reinterpret_cast<const float*>(positions.pointer),
                              robot_->joint_count()}, stream);
    });
    pending_.retain(stream, {positions.owner});
  }

  std::array<float, 16> robot_link_transform(std::size_t index, py::object stream_object) {
    require_robot();
    const cudaStream_t stream = stream_object.is_none() ? nullptr :
        reinterpret_cast<cudaStream_t>(py::cast<std::uintptr_t>(stream_object));
    return robot_->link_transform(index, stream);
  }
  void set_robot_joint_focus(std::array<float, 3> center, float radius,
                            std::size_t parent, std::size_t child) {
    require_robot();
    viewer_.set_robot_joint_focus(center, radius, parent, child);
  }
  void clear_robot_joint_focus() { viewer_.clear_robot_joint_focus(); }

  void set_robot_joint_trajectory(py::object positions_object,
                                  py::object stream_object) {
    require_robot();
    if (py::isinstance<py::array>(positions_object)) {
      auto positions = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(
          positions_object);
      if (!positions || positions.ndim() != 2 || positions.shape(0) <= 0 ||
          positions.shape(0) > static_cast<py::ssize_t>(robot_->trajectory_steps()) ||
          positions.shape(1) != static_cast<py::ssize_t>(robot_->joint_count()))
        throw py::value_error("host robot trajectory must be convertible to float32 [steps, joint_count]");
      const cudaStream_t stream = stream_object.is_none()
                                      ? nullptr
                                      : reinterpret_cast<cudaStream_t>(
                                            py::cast<std::uintptr_t>(stream_object));
      guarded_update(stream, [&] {
        robot_->set_trajectory_host(positions.data(),
                                    static_cast<std::size_t>(positions.shape(0)),
                                    robot_->joint_count(), stream);
      });
      return;
    }
    CudaArray positions(std::move(positions_object));
    positions.require_type('f', 4, "robot joint trajectory");
    positions.require_shape(
        {-1,
         static_cast<py::ssize_t>(robot_->joint_count())},
        "robot joint trajectory");
    if (positions.shape[0] <= 0 ||
        static_cast<std::size_t>(positions.shape[0]) >
            robot_->trajectory_steps()) {
      throw py::value_error(
          "robot joint trajectory steps must be in [1, configured capacity]");
    }
    positions.require_c_contiguous(sizeof(float), "robot joint trajectory");
    const cudaStream_t stream = select_stream(positions, stream_object);
    guarded_update(stream, [&] {
      robot_->set_trajectory(
          RobotJointTrajectoryView{
              reinterpret_cast<const float*>(positions.pointer),
              static_cast<std::size_t>(positions.shape[0]),
              robot_->joint_count()},
          stream);
    });
    pending_.retain(stream, {positions.owner});
  }

  void set_robot_pose(const std::array<float, 16>& world_from_robot,
                      py::object stream_object) {
    require_robot();
    const cudaStream_t stream = stream_object.is_none()
                                    ? nullptr
                                    : reinterpret_cast<cudaStream_t>(
                                          py::cast<std::uintptr_t>(stream_object));
    robot_->set_world_from_robot(world_from_robot, stream);
  }

  std::vector<std::string> robot_joint_names() const {
    require_robot();
    return robot_->joint_names();
  }

  std::vector<std::string> robot_link_names() const {
    require_robot();
    return robot_->link_names();
  }

  bool render(bool present) {
    pending_.release_completed();
    py::gil_scoped_release release;
    return viewer_.render(present);
  }

  bool is_open() const { return viewer_.is_open(); }
  void close() { viewer_.close(); }
  int framebuffer_width() const { return viewer_.framebuffer_width(); }
  int framebuffer_height() const { return viewer_.framebuffer_height(); }
  py::array_t<std::uint8_t> capture_rgba() const {
    const py::ssize_t height = viewer_.framebuffer_height();
    const py::ssize_t width = viewer_.framebuffer_width();
    py::array_t<std::uint8_t> result({height, width, py::ssize_t{4}});
    viewer_.capture_rgba(
        result.mutable_data(),
        static_cast<std::size_t>(height * width * py::ssize_t{4}));
    return result;
  }
  py::tuple capture_h264(int fps, int bitrate_bps, bool force_idr) {
    H264Frame frame;
    {
      py::gil_scoped_release release;
      frame = viewer_.capture_h264(fps, bitrate_bps, force_idr);
    }
    return py::make_tuple(
        py::bytes(reinterpret_cast<const char*>(frame.data.data()),
                  static_cast<py::ssize_t>(frame.data.size())),
        frame.timestamp_us, frame.keyframe);
  }
  void inject_mouse_move(int x, int y) { viewer_.inject_mouse_move(x, y); }
  void inject_mouse_button(int button, bool pressed, int x, int y) {
    viewer_.inject_mouse_button(button, pressed, x, y);
  }
  void inject_mouse_wheel(int direction, int x, int y) {
    viewer_.inject_mouse_wheel(direction, x, y);
  }
  void inject_key(int key, bool pressed) {
    if (key < 0 || key > 255) {
      throw py::value_error("key must be in [0, 255]");
    }
    viewer_.inject_key(static_cast<std::uint8_t>(key), pressed);
  }
  std::optional<Selection> poll_selection() { return viewer_.poll_selection(); }
  void set_selected(SelectionType type, std::uint32_t index) {
    viewer_.set_selected(type, index);
  }
  void clear_selected() { viewer_.clear_selected(); }
  void set_camera(float x, float y, float z, float distance, float yaw, float pitch) {
    viewer_.set_camera(x, y, z, distance, yaw, pitch);
  }
  void clear_point_cloud() { viewer_.clear_point_cloud(); }
  void clear_sparse_voxels() { viewer_.clear_sparse_voxels(); }
  void clear_esdf_slice() { viewer_.clear_esdf_slice(); }
  void clear_image() { viewer_.clear_image(); }
  void clear_mask() { viewer_.clear_mask(); }
  void clear_boxes_2d() { viewer_.clear_boxes_2d(); }
  void clear_boxes_3d() { viewer_.clear_boxes_3d(); }
  void clear_instanced_mesh() { viewer_.clear_instanced_mesh(); }
  void clear_robot_state() {
    if (robot_) robot_->clear_state();
    else viewer_.clear_robot_state();
  }
  void clear_robot_target() { viewer_.clear_robot_target(); }
  void clear_robot_trajectory() {
    if (robot_) robot_->clear_trajectory();
    else viewer_.clear_robot_trajectory();
  }
  void play_robot_trajectory(const std::vector<float>& phase_dt,
                             std::size_t steps_per_phase) {
    require_robot();
    viewer_.play_robot_trajectory(phase_dt, steps_per_phase);
  }
  void clear_robot() {
    robot_.reset();
    viewer_.clear_robot();
  }
  void configure_ui_section(std::string section, std::string tab, int order,
                            bool initially_open) {
    viewer_.configure_ui_section(std::move(section), std::move(tab), order,
                                 initially_open);
  }
  void add_ui_checkbox(std::string key, std::string label, bool initial_value,
                       std::string section) {
    viewer_.add_ui_checkbox(std::move(key), std::move(label), initial_value,
                            std::move(section));
  }
  void add_ui_slider_float(std::string key, std::string label, float minimum,
                           float maximum, float step, float initial_value,
                           std::string section) {
    viewer_.add_ui_slider_float(std::move(key), std::move(label), minimum,
                                maximum, step, initial_value,
                                std::move(section));
  }
  void add_ui_slider_int(std::string key, std::string label, int minimum,
                         int maximum, int step, int initial_value,
                         std::string section) {
    viewer_.add_ui_slider_int(std::move(key), std::move(label), minimum,
                              maximum, step, initial_value,
                              std::move(section));
  }
  void add_ui_combo(std::string key, std::string label,
                    std::vector<std::string> items, int initial_index,
                    std::string section) {
    viewer_.add_ui_combo(std::move(key), std::move(label), std::move(items),
                         initial_index, std::move(section));
  }
  void add_ui_button(std::string key, std::string label, std::string section) {
    viewer_.add_ui_button(std::move(key), std::move(label), std::move(section));
  }
  void add_ui_text(std::string key, std::string label, std::string value,
                   std::string section) {
    viewer_.add_ui_text(std::move(key), std::move(label), std::move(value),
                        std::move(section));
  }
  bool ui_checkbox(const std::string& key) const { return viewer_.ui_checkbox(key); }
  std::map<std::string, double> ui_values() const { return viewer_.ui_values(); }
  void set_ui_defaults(std::map<std::string, double> values) {
    viewer_.set_ui_defaults(std::move(values));
  }
  float ui_float(const std::string& key) const { return viewer_.ui_float(key); }
  int ui_int(const std::string& key) const { return viewer_.ui_int(key); }
  void set_ui_int(const std::string& key, int value) { viewer_.set_ui_int(key, value); }
  void set_ui_float(const std::string& key, float value) { viewer_.set_ui_float(key, value); }
  int ui_combo(const std::string& key) const { return viewer_.ui_combo(key); }
  bool consume_ui_button(const std::string& key) {
    return viewer_.consume_ui_button(key);
  }
  void set_ui_combo(const std::string& key, int index) {
    viewer_.set_ui_combo(key, index);
  }
  void set_ui_text(const std::string& key, std::string value) {
    viewer_.set_ui_text(key, std::move(value));
  }
  void set_point_size(float pixels) { viewer_.set_point_size(pixels); }
  void add_image_region(std::string key, std::string label, int camera_index,
                        int camera_count, std::array<std::uint8_t, 4> color) {
    viewer_.add_image_region(std::move(key), std::move(label), camera_index, camera_count, color);
  }
  void begin_image_region(const std::string& key) { viewer_.begin_image_region(key); }
  void reset_image_region(const std::string& key) { viewer_.reset_image_region(key); }
  void set_image_region(const std::string& key, std::vector<std::array<float, 2>> polygon) { viewer_.set_image_region(key, std::move(polygon)); }
  std::vector<std::array<float, 2>> image_region(const std::string& key) const { return viewer_.image_region(key); }
  bool image_region_editing() const { return viewer_.image_region_editing(); }
  void set_status_label(std::array<float, 3> position, std::string text) { viewer_.set_status_label(position, std::move(text)); }
  void set_selection_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum) { viewer_.set_selection_bounds(minimum, maximum); }
  void clear_selection_bounds() { viewer_.clear_selection_bounds(); }
  void set_image_regions_visible(bool visible) { viewer_.set_image_regions_visible(visible); }
  void set_ui_checkbox(const std::string& key, bool value) { viewer_.set_ui_checkbox(key, value); }
  void set_mask_alpha(float alpha) { viewer_.set_mask_alpha(alpha); }
  void set_semantic_view(bool enabled) { viewer_.set_semantic_view(enabled); }
  void set_world_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum) {
    viewer_.set_world_bounds(minimum, maximum);
  }
  void set_world_bounds_visible(bool visible) { viewer_.set_world_bounds_visible(visible); }
  void set_grid_visible(bool visible) { viewer_.set_grid_visible(visible); }
  void set_world_labels(const std::vector<std::array<float, 3>>& positions,
                        const std::vector<std::string>& texts) {
    if (positions.size() != texts.size()) {
      throw py::value_error("world label positions and texts must have equal length");
    }
    std::vector<WorldLabel> labels;
    labels.reserve(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index) {
      labels.push_back(WorldLabel{positions[index], texts[index]});
    }
    viewer_.set_world_labels(std::move(labels));
  }
  void clear_world_labels() { viewer_.clear_world_labels(); }
  void set_robot_joint_telemetry(
      const std::vector<std::size_t>& links, const std::vector<std::string>& names,
      const std::vector<std::array<float, 5>>& values,
      const std::vector<std::string>& velocity_units) {
    if (links.size() != names.size() || links.size() != values.size() ||
        links.size() != velocity_units.size())
      throw py::value_error("joint telemetry arrays must have equal length");
    std::vector<JointTelemetry> telemetry;
    for (std::size_t i = 0; i < links.size(); ++i)
      telemetry.push_back(JointTelemetry{links[i], names[i], values[i][0], values[i][1],
          values[i][2], values[i][3], values[i][4], velocity_units[i]});
    viewer_.set_robot_joint_telemetry(std::move(telemetry));
  }
  void set_axis_marker(const std::array<float, 3>& position, int axis,
                       float minimum, float maximum, float step, float size) {
    viewer_.set_axis_marker(
        AxisMarker{position, axis, minimum, maximum, step, size});
  }
  void clear_axis_marker() { viewer_.clear_axis_marker(); }
  std::optional<float> poll_axis_marker() {
    return viewer_.poll_axis_marker();
  }
  void cancel_image_region() { viewer_.cancel_image_region(); }
  void set_ui_profile(std::string profile) { viewer_.set_ui_profile(std::move(profile)); }
  void set_ui_enabled(const std::string& key, bool enabled) { viewer_.set_ui_enabled(key, enabled); }
  void set_ui_visible(const std::string& key, bool visible) { viewer_.set_ui_visible(key, visible); }
  void set_image_focus(bool focused) { viewer_.set_image_focus(focused); }
  void set_activity_cards(std::vector<std::pair<std::string,std::string>> cards) { viewer_.set_activity_cards(std::move(cards)); }
  void set_pose_marker(const std::array<float, 16>& world_from_marker,
                       float size, float translation_step,
                       float rotation_step_degrees, bool world_axes, bool rotation_enabled) {
    PoseMarker marker;
    marker.world_from_marker = world_from_marker;
    marker.size = size;
    marker.world_axes = world_axes;
    marker.rotation_enabled = rotation_enabled;
    marker.translation_step = translation_step;
    marker.rotation_step_radians =
        rotation_step_degrees * 3.14159265358979323846F / 180.0F;
    viewer_.set_pose_marker(marker);
  }
  void clear_pose_marker() { viewer_.clear_pose_marker(); }
  std::optional<std::array<float, 16>> poll_pose_marker() {
    return viewer_.poll_pose_marker();
  }

 private:
  template <typename Function>
  void guarded_update(cudaStream_t stream, Function&& function) {
    try {
      function();
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
  }

  void require_robot() const {
    detail::require_curobo();
    if (!robot_) throw std::runtime_error("load_robot must be called first");
  }

  Viewer viewer_;
  detail::CudaOwners pending_;
  std::unique_ptr<Robot> robot_;
};

}  // namespace
}  // namespace viz

PYBIND11_MODULE(_viz, module) {
  using namespace viz;
  module.doc() = "GPU-native interactive visualization";
  module.def("has_curobo", &has_curobo,
             "Whether this viewer was built with cuRobo robot kinematics.");

  py::enum_<SelectionType>(module, "SelectionType")
      .value("NONE", SelectionType::None)
      .value("POINT", SelectionType::Point)
      .value("VOXEL", SelectionType::Voxel)
      .value("BOX3D", SelectionType::Box3D)
      .value("BOX2D", SelectionType::Box2D)
      .value("MASK2D", SelectionType::Mask2D)
      .value("MESH_INSTANCE", SelectionType::MeshInstance)
      .value("ROBOT_LINK", SelectionType::RobotLink)
      .value("ESDF_VOXEL", SelectionType::EsdfVoxel)
      .export_values();

  py::class_<Selection>(module, "Selection")
      .def_readonly("type", &Selection::type)
      .def_readonly("index", &Selection::index)
      .def_readonly("window_x", &Selection::window_x)
      .def_readonly("window_y", &Selection::window_y)
      .def_readonly("image_x", &Selection::image_x)
      .def_readonly("image_y", &Selection::image_y)
      .def_readonly("depth", &Selection::depth)
      .def_readonly("world_position", &Selection::world_position)
      .def_property_readonly("type_name", [](const Selection& selection) {
        return selection_type_name(selection.type);
      })
      .def("__repr__", [](const Selection& selection) {
        std::ostringstream text;
        text << "Selection(type='" << selection_type_name(selection.type)
             << "', index=" << selection.index << ", window=("
             << selection.window_x << ", " << selection.window_y << ")";
        if (selection.image_x >= 0) {
          text << ", image=(" << selection.image_x << ", " << selection.image_y << ")";
        }
        text << ")";
        return text.str();
      });

  py::class_<PythonCudaPointView>(module, "_CudaPointView")
      .def_property_readonly("__cuda_array_interface__",
                             &PythonCudaPointView::cuda_array_interface)
      .def_property_readonly(
          "count", [](const PythonCudaPointView& view) { return view.count; });

  py::class_<PythonViewer>(module, "Viewer")
      .def(py::init<int, int, std::string, int, float>(),
           py::arg("width") = 1280, py::arg("height") = 720,
           py::arg("title") = "Viz", py::arg("cuda_device") = -1,
           py::arg("point_size") = 4.0F)
      .def("set_point_cloud", &PythonViewer::set_point_cloud,
           py::arg("xyz"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("set_sparse_voxels", &PythonViewer::set_sparse_voxels,
           py::arg("voxels"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("set_esdf_slice", &PythonViewer::set_esdf_slice,
           py::arg("voxels"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("set_image", &PythonViewer::set_image,
           py::arg("image"), py::arg("stream") = py::none())
      .def("set_mask", &PythonViewer::set_mask,
           py::arg("mask"), py::arg("stream") = py::none(),
           py::arg("robot_label") = 0U, py::arg("label_offset") = 0U)
      .def("set_boxes_2d", &PythonViewer::set_boxes_2d,
           py::arg("boxes"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("set_boxes_3d", &PythonViewer::set_boxes_3d,
           py::arg("boxes"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("update_detection_scene", &PythonViewer::update_detection_scene,
           py::arg("rgb"), py::arg("depth"), py::arg("boxes_xyxy"),
           py::arg("scores"), py::arg("valid"), py::arg("class_ids"),
           py::arg("track_ids"), py::arg("roi_probabilities"),
           py::arg("robot_score"), py::arg("robot_probability"),
           py::arg("camera_intrinsics"), py::arg("world_from_camera_cv"), py::arg("options"),
           py::arg("stream") = py::none())
      .def("resolve_detection_selection",
           &PythonViewer::resolve_detection_selection,
           py::arg("selection"))
      .def("resolve_detection_pixel", &PythonViewer::resolve_detection_pixel,
           py::arg("x"), py::arg("y"))
      .def("resolve_detection_track", &PythonViewer::resolve_detection_track,
           py::arg("track_id"))
      .def("detection_points_camera",
           &PythonViewer::detection_points_camera, py::arg("track_id"),
           py::arg("maximum_points"), py::arg("stream") = py::none(),
           py::keep_alive<0, 1>())
      .def("set_mesh_geometry", &PythonViewer::set_mesh_geometry,
           py::arg("vertices"), py::arg("faces"),
           py::arg("stream") = py::none())
      .def("set_mesh_instances", &PythonViewer::set_mesh_instances,
           py::arg("transforms"), py::arg("rgba") = py::none(),
           py::arg("stream") = py::none())
      .def("set_scored_mesh_instances",
           &PythonViewer::set_scored_mesh_instances,
           py::arg("transforms"), py::arg("scores"),
           py::arg("world_from_source"), py::arg("maximum_instances"),
           py::arg("minimum_score"), py::arg("stream") = py::none())
      .def("load_robot", &PythonViewer::load_robot,
           py::arg("asset_path"), py::arg("trajectory_steps") = 32,
           py::arg("trajectory_alpha") = 0.12F,
           py::arg("world_from_robot") = std::array<float, 16>{
               1.0F, 0.0F, 0.0F, 0.0F,
               0.0F, 1.0F, 0.0F, 0.0F,
               0.0F, 0.0F, 1.0F, 0.0F,
               0.0F, 0.0F, 0.0F, 1.0F})
      .def("set_robot_joint_state", &PythonViewer::set_robot_joint_state,
           py::arg("positions"), py::arg("stream") = py::none())
      .def("set_robot_target_joint_state", &PythonViewer::set_robot_target_joint_state,
           py::arg("positions"), py::arg("stream") = py::none())
      .def("robot_link_transform", &PythonViewer::robot_link_transform,
           py::arg("link_index"), py::arg("stream") = py::none())
      .def("set_robot_joint_focus", &PythonViewer::set_robot_joint_focus,
           py::arg("center"), py::arg("radius"), py::arg("parent_link"), py::arg("child_link"))
      .def("clear_robot_joint_focus", &PythonViewer::clear_robot_joint_focus)
      .def("set_robot_spheres", &PythonViewer::set_robot_spheres,
           py::arg("spheres"), py::arg("world_from_robot"),
           py::arg("stream") = py::none())
      .def("clear_robot_spheres", &PythonViewer::clear_robot_spheres)
      .def("set_robot_spheres_visible", &PythonViewer::set_robot_spheres_visible,
           py::arg("visible"), py::arg("stream") = py::none())
      .def("set_robot_joint_trajectory",
           &PythonViewer::set_robot_joint_trajectory,
           py::arg("positions"), py::arg("stream") = py::none())
      .def("set_robot_pose", &PythonViewer::set_robot_pose,
           py::arg("world_from_robot"), py::arg("stream") = py::none())
      .def("robot_joint_names", &PythonViewer::robot_joint_names)
      .def("robot_link_names", &PythonViewer::robot_link_names)
      .def("clear_point_cloud", &PythonViewer::clear_point_cloud)
      .def("clear_sparse_voxels", &PythonViewer::clear_sparse_voxels)
      .def("clear_esdf_slice", &PythonViewer::clear_esdf_slice)
      .def("clear_image", &PythonViewer::clear_image)
      .def("clear_mask", &PythonViewer::clear_mask)
      .def("clear_boxes_2d", &PythonViewer::clear_boxes_2d)
      .def("clear_boxes_3d", &PythonViewer::clear_boxes_3d)
      .def("clear_instanced_mesh", &PythonViewer::clear_instanced_mesh)
      .def("clear_robot_state", &PythonViewer::clear_robot_state)
      .def("clear_robot_target", &PythonViewer::clear_robot_target)
      .def("clear_robot_trajectory", &PythonViewer::clear_robot_trajectory)
      .def("play_robot_trajectory", &PythonViewer::play_robot_trajectory,
           py::arg("phase_dt"), py::arg("steps_per_phase"))
      .def("clear_robot", &PythonViewer::clear_robot)
      .def("configure_ui_section", &PythonViewer::configure_ui_section,
           py::arg("section"), py::arg("tab"), py::arg("order"),
           py::arg("initially_open"))
      .def("add_ui_checkbox", &PythonViewer::add_ui_checkbox,
           py::arg("key"), py::arg("label"), py::arg("initial_value"),
           py::arg("section") = "")
      .def("add_ui_slider_float", &PythonViewer::add_ui_slider_float,
           py::arg("key"), py::arg("label"), py::arg("minimum"),
           py::arg("maximum"), py::arg("step"), py::arg("initial_value"),
           py::arg("section") = "")
      .def("add_ui_slider_int", &PythonViewer::add_ui_slider_int,
           py::arg("key"), py::arg("label"), py::arg("minimum"),
           py::arg("maximum"), py::arg("step"), py::arg("initial_value"),
           py::arg("section") = "")
      .def("add_ui_combo", &PythonViewer::add_ui_combo,
           py::arg("key"), py::arg("label"), py::arg("items"),
           py::arg("initial_index"), py::arg("section") = "")
      .def("add_ui_button", &PythonViewer::add_ui_button,
           py::arg("key"), py::arg("label"), py::arg("section") = "")
      .def("add_ui_text", &PythonViewer::add_ui_text,
           py::arg("key"), py::arg("label"), py::arg("value"),
           py::arg("section") = "")
      .def("ui_checkbox", &PythonViewer::ui_checkbox, py::arg("key"))
      .def("ui_values", &PythonViewer::ui_values)
      .def("set_ui_defaults", &PythonViewer::set_ui_defaults)
      .def("ui_float", &PythonViewer::ui_float, py::arg("key"))
      .def("ui_int", &PythonViewer::ui_int, py::arg("key"))
      .def("set_ui_int", &PythonViewer::set_ui_int, py::arg("key"), py::arg("value"))
      .def("set_ui_float", &PythonViewer::set_ui_float, py::arg("key"), py::arg("value"))
      .def("ui_combo", &PythonViewer::ui_combo, py::arg("key"))
      .def("consume_ui_button", &PythonViewer::consume_ui_button,
           py::arg("key"))
      .def("set_ui_combo", &PythonViewer::set_ui_combo,
           py::arg("key"), py::arg("index"))
      .def("set_ui_profile", [](PythonViewer& v, std::string profile) { v.set_ui_profile(std::move(profile)); })
      .def("set_ui_enabled", &PythonViewer::set_ui_enabled)
      .def("set_ui_visible", &PythonViewer::set_ui_visible)
      .def("cancel_image_region", &PythonViewer::cancel_image_region)
      .def("set_image_focus", &PythonViewer::set_image_focus)
      .def("set_activity_cards", &PythonViewer::set_activity_cards)
      .def("set_ui_text", &PythonViewer::set_ui_text,
           py::arg("key"), py::arg("value"))
      .def("set_point_size", &PythonViewer::set_point_size, py::arg("pixels"))
      .def("add_image_region", &PythonViewer::add_image_region,
           py::arg("key"), py::arg("label"), py::arg("camera_index"), py::arg("camera_count"), py::arg("color"))
      .def("begin_image_region", &PythonViewer::begin_image_region)
      .def("reset_image_region", &PythonViewer::reset_image_region)
      .def("set_image_region", &PythonViewer::set_image_region)
      .def("set_status_label", &PythonViewer::set_status_label)
      .def("set_selection_bounds", &PythonViewer::set_selection_bounds)
      .def("clear_selection_bounds", &PythonViewer::clear_selection_bounds)
      .def("image_region", &PythonViewer::image_region)
      .def("image_region_editing", &PythonViewer::image_region_editing)
      .def("set_image_regions_visible", &PythonViewer::set_image_regions_visible)
      .def("set_ui_checkbox", &PythonViewer::set_ui_checkbox)
      .def("set_mask_alpha", &PythonViewer::set_mask_alpha, py::arg("alpha"))
      .def("set_semantic_view", &PythonViewer::set_semantic_view,
           py::arg("enabled"))
      .def("set_selected", &PythonViewer::set_selected,
           py::arg("type"), py::arg("index"))
      .def("clear_selected", &PythonViewer::clear_selected)
      .def("set_world_labels", &PythonViewer::set_world_labels,
           py::arg("positions"), py::arg("texts"))
      .def("clear_world_labels", &PythonViewer::clear_world_labels)
      .def("set_robot_joint_telemetry", &PythonViewer::set_robot_joint_telemetry,
           py::arg("link_indices"), py::arg("names"), py::arg("values"), py::arg("velocity_units"),
           "Live FK labels; values are reported torque, estimated command torque, velocity, torque limit, velocity limit.")
      .def("set_axis_marker", &PythonViewer::set_axis_marker,
           py::arg("position"), py::arg("axis"), py::arg("minimum"),
           py::arg("maximum"), py::arg("step"), py::arg("size") = 0.12F)
      .def("clear_axis_marker", &PythonViewer::clear_axis_marker)
      .def("poll_axis_marker", &PythonViewer::poll_axis_marker)
      .def("set_pose_marker", &PythonViewer::set_pose_marker,
           py::arg("world_from_marker"), py::arg("size") = 0.18F,
           py::arg("translation_step") = 0.005F,
           py::arg("rotation_step_degrees") = 2.0F,
           py::arg("world_axes") = false, py::arg("rotation_enabled") = true)
      .def("clear_pose_marker", &PythonViewer::clear_pose_marker)
      .def("poll_pose_marker", &PythonViewer::poll_pose_marker)
      .def("set_world_bounds", &PythonViewer::set_world_bounds)
      .def("set_world_bounds_visible", &PythonViewer::set_world_bounds_visible)
      .def("set_grid_visible", &PythonViewer::set_grid_visible)
      .def("set_camera", &PythonViewer::set_camera,
           py::arg("target_x"), py::arg("target_y"), py::arg("target_z"),
           py::arg("distance"), py::arg("yaw"), py::arg("pitch"))
      .def("render", &PythonViewer::render, py::arg("present") = true)
      .def_property_readonly("framebuffer_width",
                             &PythonViewer::framebuffer_width)
      .def_property_readonly("framebuffer_height",
                             &PythonViewer::framebuffer_height)
      .def("capture_rgba", &PythonViewer::capture_rgba)
      .def("capture_h264", &PythonViewer::capture_h264,
           py::arg("fps") = 15, py::arg("bitrate_bps") = 8'000'000,
           py::arg("force_idr") = false)
      .def("inject_mouse_move", &PythonViewer::inject_mouse_move,
           py::arg("x"), py::arg("y"))
      .def("inject_mouse_button", &PythonViewer::inject_mouse_button,
           py::arg("button"), py::arg("pressed"), py::arg("x"),
           py::arg("y"))
      .def("inject_mouse_wheel", &PythonViewer::inject_mouse_wheel,
           py::arg("direction"), py::arg("x"), py::arg("y"))
      .def("inject_key", &PythonViewer::inject_key, py::arg("key"),
           py::arg("pressed"))
      .def("poll_selection", &PythonViewer::poll_selection)
      .def("is_open", &PythonViewer::is_open)
      .def("close", &PythonViewer::close);
}
