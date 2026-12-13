// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace viz {

// Reports the capability compiled into this library; does not initialize CUDA.
bool has_curobo() noexcept;

namespace detail {
struct RobotGeometryView;
struct RobotStateView;
struct RobotTrajectoryView;
}  // namespace detail

// All coordinates are world-space, right-handed, with +Z up. Image row zero is
// the top row. Device pointers must belong to the CUDA device used by Viewer.

struct PointCloudView {
  const float* xyz = nullptr;             // tightly packed [count, 3], float32
  const std::uint8_t* rgba = nullptr;     // optional [count, 4], uint8
  std::size_t count = 0;
};

struct SparseVoxel {
  float center_x;
  float center_y;
  float center_z;
  float size;
};

struct SparseVoxelView {
  const SparseVoxel* voxels = nullptr;    // [count]
  const std::uint8_t* rgba = nullptr;     // optional per-voxel [count, 4]
  std::size_t count = 0;
};

struct ImageView {
  const std::uint8_t* rgba = nullptr;     // [height, width, 4], uint8
  int width = 0;
  int height = 0;
  std::size_t pitch_bytes = 0;            // zero means width * 4
};

struct MaskView {
  const std::uint32_t* labels = nullptr;  // [height, width], zero is background
  int width = 0;
  int height = 0;
  std::size_t pitch_bytes = 0;            // zero means width * sizeof(uint32_t)
  std::uint32_t robot_label = 0;         // zero disables the red robot overlay
  std::uint32_t label_offset = 0;        // decode instance IDs for stable colors
};

struct Box2D {
  float x_min;
  float y_min;
  float x_max;
  float y_max;
};

struct Box2DView {
  const Box2D* boxes = nullptr;           // image pixel coordinates, [count]
  std::size_t count = 0;
  const std::uint8_t* rgba = nullptr;     // optional per-box [count, 4]
};

struct Box3D {
  float center[3];
  float half_extent[3];
  float quaternion_xyzw[4];
};

struct Box3DView {
  const Box3D* boxes = nullptr;           // oriented boxes, [count]
  std::size_t count = 0;
  const std::uint8_t* rgba = nullptr;     // optional per-box [count, 4]
};

struct DetectionCamera {
  float fx = 0.0F;
  float fy = 0.0F;
  float cx = 0.0F;
  float cy = 0.0F;
  std::int32_t visible = 1;
  float world_from_camera_cv[16]{
      1.0F, 0.0F, 0.0F, 0.0F,
      0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F,
      0.0F, 0.0F, 0.0F, 1.0F};
};

// One narrow CUDA contract for live RGB-D detector views. Camera images are
// concatenated horizontally with equal widths. Boxes are normalized in this
// composite image. All array inputs are tightly packed and device-resident.
struct DetectionSceneView {
  const std::uint8_t* rgb = nullptr;       // [height, width, 3], uint8
  const float* depth = nullptr;            // [height, width], float32
  const float* boxes_xyxy = nullptr;       // normalized [capacity, 4], float32
  const float* scores = nullptr;           // [capacity], float32
  const std::int32_t* valid = nullptr;      // [capacity], int32
  const std::int32_t* class_ids = nullptr;  // [capacity], int32; object=0
  const std::int32_t* track_ids = nullptr;  // [capacity], int32
  const float* roi_probabilities = nullptr;
  const float* robot_score = nullptr;       // device scalar
  const float* robot_probability = nullptr; // [height, width], float32
  int width = 0;
  int height = 0;
  int detection_capacity = 0;
  int roi_width = 0;
  int roi_height = 0;
  std::vector<DetectionCamera> cameras;
  bool show_objects = true;
  bool show_selected_track_only = false;
  bool suppress_robot_overlap_objects = true;
  bool draw_3d_boxes = true;
  bool show_3d_labels = true;
  bool semantic_view = false;
  bool robot_points_only = false;
  bool color_by_camera = false;
  // Disable when the caller supplies a separate, rotated camera inset.
  bool update_image = true;
  std::int32_t focused_track_id = -1;
  float object_score_threshold = 0.5F;
  float robot_score_threshold = 0.5F;
  float object_mask_threshold = 0.5F;
  float robot_mask_threshold = 0.5F;
  float maximum_object_robot_overlap = 0.5F;
  float mask_alpha = 0.42F;
  float minimum_depth = 0.2F;
  float maximum_depth = 8.0F;
  float point_size = 4.0F;
  int point_stride = 1;
  int minimum_3d_box_points = 32;
};

struct DetectionSceneObject {
  std::int32_t source_index = -1;
  std::int32_t camera_index = -1;
  std::int32_t track_id = -1;
  std::int32_t class_id = -1;
  float score = 0.0F;
  Box2D box_2d{};
  int mask_pixels = 0;
  int point_count = 0;
  int representative_x = -1;
  int representative_y = -1;
  int box_3d_index = -1;
  Box3D box_3d{};
};

struct DetectionSceneStats {
  int decoded_detections = 0;
  int decoded_objects = 0;
  int visible_objects = 0;
  int visible_object_ids = 0;
  int point_count = 0;
  int valid_depth_count = 0;
  int robot_point_count = 0;
  int robot_mask_pixels = 0;
  int object_mask_pixels = 0;
  bool robot_visible = false;
  bool focus_visible = false;
};

struct DetectionSceneResult {
  std::vector<DetectionSceneObject> objects;
  DetectionSceneStats stats{};
};

struct DetectionSceneSelection {
  std::int32_t source_index = -1;
  std::int32_t track_id = -1;
  std::int32_t class_id = -1;
  float score = 0.0F;
  int image_x = -1;
  int image_y = -1;
  std::array<float, 3> world_point{};
  std::array<float, 3> camera_point{};
};

struct DevicePointView {
  const float* xyz = nullptr;
  std::size_t count = 0;
};

struct MeshGeometryView {
  const float* vertices = nullptr;         // tightly packed [vertex_count, 3]
  const std::uint32_t* triangle_indices = nullptr;  // [triangle_count, 3]
  std::size_t vertex_count = 0;
  std::size_t triangle_count = 0;
};

struct MeshInstanceView {
  const float* transforms = nullptr;       // row-major [count, 4, 4]
  const std::uint8_t* rgba = nullptr;      // optional [count, 4]
  std::size_t count = 0;
};

struct ScoredMeshInstanceView {
  const float* transforms = nullptr;       // source-space [count, 4, 4]
  const float* scores = nullptr;           // score-sorted [count]
  std::size_t count = 0;
  std::array<float, 16> world_from_source{
      1.0F, 0.0F, 0.0F, 0.0F,
      0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F,
      0.0F, 0.0F, 0.0F, 1.0F};
};

struct WorldLabel {
  std::array<float, 3> position{};
  std::string text;
};

// Screen-space controller feedback, usable without a robot model or cuRobo.
// Link indices are checked when a model is loaded. Limits normalize the display.
struct JointTelemetry {
  std::size_t link_index = 0;
  std::string name;
  float reported_torque = 0, commanded_torque = 0, velocity = 0;
  float torque_limit = 1, velocity_limit = 1;
  std::string velocity_unit = "rad/s";
};

// A compact one-degree-of-freedom world-space control. It is intended for
// planes and scalar scene parameters: dragging the handle moves position along
// axis, clamps it to [minimum, maximum], and snaps it to step.
struct AxisMarker {
  std::array<float, 3> position{};
  int axis = 2;
  float minimum = -1.0F;
  float maximum = 1.0F;
  float step = 0.01F;
  float size = 0.12F;
};

// A local-frame six-degree-of-freedom target control. The first three handles
// translate along the marker axes; the three rings rotate about those axes.
// Transforms are row-major rigid world-from-marker matrices.
struct PoseMarker {
  std::array<float, 16> world_from_marker{
      1.0F, 0.0F, 0.0F, 0.0F,
      0.0F, 1.0F, 0.0F, 0.0F,
      0.0F, 0.0F, 1.0F, 0.0F,
      0.0F, 0.0F, 0.0F, 1.0F};
  float size = 0.18F;
  float translation_step = 0.005F;
  float rotation_step_radians = 0.034906585F;
  bool world_axes = false;
  bool rotation_enabled = true;
};

struct H264Frame {
  std::vector<std::uint8_t> data;  // Annex-B access unit, including SPS/PPS on IDR
  std::uint64_t timestamp_us = 0;
  bool keyframe = false;
};

enum class SelectionType : std::uint32_t {
  None = 0,
  Point = 1,
  Voxel = 2,
  Box3D = 3,
  Box2D = 4,
  Mask2D = 5,
  MeshInstance = 6,
  RobotLink = 7,
  EsdfVoxel = 8,
};

struct Selection {
  SelectionType type = SelectionType::None;
  std::uint32_t index = 0;  // source index; for masks this is the label value
  int window_x = 0;
  int window_y = 0;
  int image_x = -1;
  int image_y = -1;
  float depth = 1.0F;
  // Hit position in the rendered world's coordinate frame; absent for 2D/misses.
  std::optional<std::array<float, 3>> world_position;
};

struct ViewerConfig {
  int width = 1280;
  int height = 720;
  std::string title = "Viz";
  int cuda_device = -1;  // -1 uses the current CUDA device
  float point_size = 4.0F;
};

class Viewer {
 public:
  explicit Viewer(ViewerConfig config = {});
  ~Viewer();

  Viewer(const Viewer&) = delete;
  Viewer& operator=(const Viewer&) = delete;
  Viewer(Viewer&&) = delete;
  Viewer& operator=(Viewer&&) = delete;

  // Update calls enqueue device-to-device copies on stream. Calling them on the
  // same stream that produced the source data requires no CPU synchronization.
  // All Viewer methods must be called from the thread that constructed Viewer.
  void set_point_cloud(PointCloudView view, cudaStream_t stream = nullptr);
  void set_sparse_voxels(SparseVoxelView view, cudaStream_t stream = nullptr);

  /** Set a second colored voxel layer, picked as SelectionType::EsdfVoxel. */
  void set_esdf_slice(SparseVoxelView view, cudaStream_t stream = nullptr);
  void set_image(ImageView view, cudaStream_t stream = nullptr);
  void set_mask(MaskView view, cudaStream_t stream = nullptr);
  void set_boxes_2d(Box2DView view, cudaStream_t stream = nullptr);
  void set_boxes_3d(Box3DView view, cudaStream_t stream = nullptr);
  // Builds and stages a complete detector scene. This is the authoritative
  // RGB-D visualization path; Python bindings only validate CUDA views and
  // translate the small returned metadata.
  DetectionSceneResult update_detection_scene(
      DetectionSceneView view, cudaStream_t stream = nullptr);
  std::optional<DetectionSceneSelection> resolve_detection_selection(
      Selection selection);
  std::optional<DetectionSceneSelection> resolve_detection_pixel(int x, int y);
  std::optional<DetectionSceneSelection> resolve_detection_track(
      std::int32_t track_id);
  DevicePointView detection_points_camera(
      std::int32_t track_id, std::size_t maximum_points,
      cudaStream_t stream = nullptr);
  void set_mesh_geometry(MeshGeometryView view, cudaStream_t stream = nullptr);
  void set_mesh_instances(MeshInstanceView view, cudaStream_t stream = nullptr);
  // Transforms, threshold-filters, colors, and stages score-sorted instances
  // without framework-side tensor operations. Returns source indices in draw
  // order for click reporting.
  std::vector<std::int32_t> set_scored_mesh_instances(
      ScoredMeshInstanceView view, std::size_t maximum_instances,
      float minimum_score, cudaStream_t stream = nullptr);

  // Robot-frame CUDA float32 [count,4] (xyz,r), independent of mesh previews.
  void set_robot_spheres(const float* spheres, std::size_t count,
                         const std::array<float, 16>& world_from_robot,
                         cudaStream_t stream = nullptr);
  void clear_robot_spheres();
  // Fixed torque/velocity bars for up to six angular joints (no gripper).
  // Empty clears; telemetry expires after 0.5 s without fresh feedback.
  void set_robot_joint_telemetry(std::vector<JointTelemetry> telemetry);

  void clear_point_cloud();
  void clear_sparse_voxels();
  void clear_esdf_slice();
  void clear_image();
  void clear_mask();
  void clear_boxes_2d();
  void clear_boxes_3d();
  void clear_instanced_mesh();
  void clear_robot_state();
  void clear_robot_target();
  // Clip robot meshes to two links and a sphere around an inspected joint.
  void set_robot_joint_focus(std::array<float, 3> center, float radius,
                              std::size_t parent_link, std::size_t child_link);
  void clear_robot_joint_focus();
  void clear_robot_trajectory();
  // Play a green, single-state preview once, holding the final pose. Rendering only.
  void play_robot_trajectory(const std::vector<float>& phase_dt,
                             std::size_t steps_per_phase);
  void clear_robot();

  // Immediate-mode controls are identified by stable application keys. Tabs
  // group related sections; sections remain collapsible within each tab.
  void configure_ui_section(std::string section, std::string tab, int order,
                            bool initially_open);
  void add_ui_checkbox(std::string key, std::string label, bool initial_value,
                       std::string section = {});
  void add_ui_slider_float(std::string key, std::string label,
                           float minimum, float maximum, float step,
                           float initial_value, std::string section = {});
  void add_ui_slider_int(std::string key, std::string label,
                         int minimum, int maximum, int step,
                         int initial_value, std::string section = {});
  void add_ui_combo(std::string key, std::string label,
                    std::vector<std::string> items, int initial_index,
                    std::string section = {});
  void add_ui_button(std::string key, std::string label,
                     std::string section = {});
  void add_ui_text(std::string key, std::string label, std::string value,
                   std::string section = {});
  bool ui_checkbox(std::string const& key) const;
  // Scalar controls only: never persist buttons, pending actions, or text.
  std::map<std::string, double> ui_values() const;
  void set_ui_defaults(std::map<std::string, double> values);
  float ui_float(std::string const& key) const;
  int ui_int(std::string const& key) const;
  void set_ui_int(std::string const& key, int value);
  void set_ui_float(std::string const& key, float value);
  int ui_combo(std::string const& key) const;
  bool consume_ui_button(std::string const& key);
  void set_ui_combo(std::string const& key, int index);
  void set_ui_text(std::string const& key, std::string value);
  // Empty profile displays all debug tabs. A named profile shows one compact tab.
  void set_ui_profile(std::string profile);
  void set_ui_enabled(std::string const& key, bool enabled);
  void set_ui_visible(std::string const& key, bool visible);
  void set_image_focus(bool focused);
  void set_activity_cards(std::vector<std::pair<std::string, std::string>> cards);

  // Rectangular image ROIs use normalized coordinates in one camera tile.
  // Drawing is local to the native viewer and also accepts browser input.
  void add_image_region(std::string key, std::string label,
                        int camera_index, int camera_count,
                        std::array<std::uint8_t, 4> color);
  void begin_image_region(std::string const& key);
  void cancel_image_region();
  void reset_image_region(std::string const& key);
  void set_image_region(std::string const& key, std::vector<std::array<float, 2>> polygon);
  std::vector<std::array<float, 2>> image_region(std::string const& key) const;
  bool image_region_editing() const;
  void set_image_regions_visible(bool visible);
  void set_ui_checkbox(std::string const& key, bool value);

  void set_point_size(float pixels);
  void set_mask_alpha(float alpha);
  // Semantic mode changes only renderer presentation. Applications can supply
  // semantic point/box colors without maintaining a second viewer path.
  void set_semantic_view(bool enabled);
  void set_world_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum);
  void set_world_bounds_visible(bool visible);
  // Independent, non-pickable task highlight; unaffected by detection visibility.
  void set_selection_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum);
  void clear_selection_bounds();
  void set_grid_visible(bool visible);
  void set_world_labels(std::vector<WorldLabel> labels);
  void clear_world_labels();
  // Independent of frame-by-frame detection labels. Empty text hides it.
  void set_status_label(std::array<float, 3> position, std::string text);
  void set_axis_marker(AxisMarker marker);
  void clear_axis_marker();
  std::optional<float> poll_axis_marker();
  void set_pose_marker(PoseMarker marker);
  void clear_pose_marker();
  std::optional<std::array<float, 16>> poll_pose_marker();

  // Processes input, renders one frame, and swaps the local window.
  // Returns false after the window is closed.
  // Render the shared capture framebuffer. Desktop presentation is optional;
  // streaming uses the same texture without waiting for the monitor.
  bool render(bool present = true);
  bool is_open() const;
  void close();

  // Capture the complete rendered framebuffer, including labels and UI, as
  // top-origin RGBA8. Capture is synchronous and must follow render().
  int framebuffer_width() const;
  int framebuffer_height() const;
  void capture_rgba(std::uint8_t* destination,
                    std::size_t destination_bytes) const;

  // Encode the complete rendered window from its OpenGL texture with
  // NVENC. This is a synchronous, zero-frame-queue Linux path intended for a
  // low-latency browser transport. bitrate_bps is the VBR average; the peak is
  // 1.5x and the VBV is limited to two peak-rate frames. A GPU blit converts
  // OpenGL orientation to top-row first; clients must not flip the image.
  H264Frame capture_h264(int fps = 15, int bitrate_bps = 8'000'000,
                         bool force_idr = false);

  // Inject top-origin window events. Browser transports should queue network
  // events and invoke these methods on the viewer thread before render().
  // Mouse buttons follow the browser convention: 0 left, 1 middle, 2 right.
  void inject_mouse_move(int x, int y);
  void inject_mouse_button(int button, bool pressed, int x, int y);
  void inject_mouse_wheel(int direction, int x, int y);
  void inject_key(std::uint8_t key, bool pressed);

  std::optional<Selection> poll_selection();
  // Programmatic selection keeps a tracked primitive highlighted as compact
  // instance ordering changes between frames.
  void set_selected(SelectionType type, std::uint32_t index);
  void clear_selected();
  void set_camera(float target_x, float target_y, float target_z,
                  float distance, float yaw_radians, float pitch_radians);

 private:
  friend class Robot;
  // Only cuRobo FK may supply articulated link transforms to the renderer.
  void set_robot_geometry(detail::RobotGeometryView view, cudaStream_t stream);
  void set_robot_state(detail::RobotStateView view, cudaStream_t stream);
  void set_robot_target(detail::RobotStateView view, cudaStream_t stream);
  void set_robot_trajectory(detail::RobotTrajectoryView view, cudaStream_t stream);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

const char* selection_type_name(SelectionType type) noexcept;

}  // namespace viz
