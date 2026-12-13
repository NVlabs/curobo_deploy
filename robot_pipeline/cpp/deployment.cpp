// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <robot_deploy/deployment.h>
#include <robot_deploy/attachment_geometry.h>
#include <robot_deploy/task_executor.h>
#include "deployment_bundle.h"
#include "deployment_view.h"
#include "image_orientation.h"
#include "camera_controls.h"
#include "perception_core.h"
#include "scene_core.h"
#include "binary_io.h"
#include "run_record.h"
#include "grasp_selection.h"
#include <graspgenx/runtime.h>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <optional>
#include <thread>
#include <pthread.h>
#include <cstring>
#include <cstdlib>

namespace robot_deploy {
namespace {
using native::CaptureResult;
using native::HostView;
using native::TensorSet;
using scene_native::NativeMapperRuntime;
constexpr std::array<float, 16> identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
constexpr std::size_t pixels = 1280 * 720, rgb_bytes = 3 * pixels;
std::filesystem::path saved_drop_path(const DeploymentBundle& bundle) {
  const char* state = std::getenv("ROBOT_PIPELINE_STATE_DIR");
  return state && *state ? std::filesystem::path(state) / "robot/operator_drop_pose.json"
                         : bundle.root / "records/operator_drop_pose.json";
}
std::uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
std::uintptr_t address(const native::DeviceTensor& t) {
  return reinterpret_cast<std::uintptr_t>(t.pointer);
}
class PlanningFailure : public std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct ReplayFrame {
  std::vector<std::uint8_t> left, right;
  std::vector<float> joints;
  std::vector<std::uint64_t> timestamps;
};
class Replay {
 public:
  Replay(const std::filesystem::path& path, int cameras)
      : file(path, std::ios::binary), views(cameras) {
    char magic[8];
    read(magic, 8);
    std::array<std::uint32_t, 4> header{};
    read(header.data(), sizeof(header));
    if (std::string(magic, 8) != "RDREP001" || header[0] != unsigned(views) || header[1] != 1280 ||
        header[2] != 720 || !header[3])
      throw std::invalid_argument("Invalid native replay header");
    count = header[3];
    const auto expected = 24ULL + count * (views * 8ULL + views * 7 * 4ULL + 2 * views * rgb_bytes);
    if (std::filesystem::file_size(path) != expected)
      throw std::invalid_argument("Native replay length mismatch");
  }
  ReplayFrame next() {
    if (index == count) {
      file.clear();
      file.seekg(24);
      index = 0;
    }
    ReplayFrame frame;
    frame.timestamps.resize(views);
    frame.joints.resize(views * 7);
    frame.left.resize(views * rgb_bytes);
    frame.right.resize(views * rgb_bytes);
    read(frame.timestamps.data(), views * 8);
    read(frame.joints.data(), views * 7 * 4);
    read(frame.left.data(), frame.left.size());
    read(frame.right.data(), frame.right.size());
    ++index;
    for (float q : frame.joints)
      if (!std::isfinite(q)) throw std::invalid_argument("Nonfinite replay joints");
    for (auto t : frame.timestamps)
      if (!t) throw std::invalid_argument("Replay requires timestamp provenance");
    return frame;
  }

 private:
  void read(void* p, std::size_t n) {
    if (!file.read(static_cast<char*>(p), n)) throw std::runtime_error("Truncated native replay");
  }
  std::ifstream file;
  int views;
  std::uint32_t count{}, index{};
};
struct Snapshot {
  Snapshot(int cameras, std::size_t preview_bytes, int maximum_slice) {
    for (int view = 0; view < cameras; ++view) {
      buffers.push_back(std::make_unique<native::DeviceBuffer>(rgb_bytes));
      buffers.push_back(std::make_unique<native::DeviceBuffer>(pixels * 4));
      buffers.push_back(std::make_unique<native::DeviceBuffer>(pixels * 4));
      buffers.push_back(std::make_unique<native::DeviceBuffer>(pixels * 4));
      buffers.push_back(std::make_unique<native::DeviceBuffer>(pixels * 4));
      buffers.push_back(std::make_unique<native::DeviceBuffer>((native::kMaxObjects + 1) * 16));
      buffers.push_back(std::make_unique<native::DeviceBuffer>((native::kMaxObjects + 1) * 4));
    }
    buffers.push_back(std::make_unique<native::DeviceBuffer>(preview_bytes));
    buffers.push_back(std::make_unique<native::DeviceBuffer>(2000000ULL * 16));
    buffers.push_back(std::make_unique<native::DeviceBuffer>(2000000ULL * 4));
    buffers.push_back(std::make_unique<native::DeviceBuffer>(maximum_slice * 16ULL));
    buffers.push_back(std::make_unique<native::DeviceBuffer>(maximum_slice * 4ULL));
  }
  FrameView view;
  std::vector<std::unique_ptr<native::DeviceBuffer>> buffers;
  ~Snapshot() { cudaSetDevice(0); }
  void copy(const void* src, std::size_t bytes, std::size_t& slot, cudaStream_t stream) {
    if (slot >= buffers.size() || bytes > buffers[slot]->bytes)
      throw std::runtime_error("Frame exceeds bounded view storage");
    if (bytes)
      native::check_cuda(
          cudaMemcpyAsync(buffers[slot]->pointer, src, bytes, cudaMemcpyDeviceToDevice, stream),
          "copy leased deployment view");
    ++slot;
  }
  void visual(const std::string& name, const native::DeviceTensor& source, std::size_t& index,
              cudaStream_t stream) {
    if (source.bytes > 32ULL * 1024 * 1024) throw std::runtime_error("Oversized display buffer");
    if (index == buffers.size()) buffers.push_back(std::make_unique<native::DeviceBuffer>(source.bytes));
    if (buffers[index]->bytes < source.bytes) buffers[index] = std::make_unique<native::DeviceBuffer>(source.bytes);
    copy(source.pointer, source.bytes, index, stream);
    view.visual_buffers.push_back({name, source.dtype, buffers[index - 1]->pointer, source.shape, source.bytes});
  }
};
// Perception owns the live mapper and all capture state. Planning reads frozen inputs.
// Only native-planning uses these engines and their stream. The mapper writes
// fixed inputs only while this owner is idle, then signals ready.
class FrozenPlanner {
 public:
  FrozenPlanner(const DeploymentBundle& bundle, const scene_native::NativeMapperRuntime& mapper)
      : b(bundle), scene(mapper, scene_native::NativeMapperRuntime::PlanningOnly{}) {
    graspgenx::RuntimeConfig config;
    config.artifact_directory = b.grasp;
    config.denoiser = graspgenx::DenoiserType::kDdpm;
    config.diffusion_grasps = 100;
    config.obb_grasps = 50;
    config.minimum_points_in_volume = b.policy.minimum_points_in_volume;
    std::ifstream embeddings(b.embeddings, std::ios::binary);
    std::array<float, 1025> data{};
    if (!embeddings.read(reinterpret_cast<char*>(data.data()), sizeof(data)) ||
        embeddings.peek() != EOF)
      throw std::invalid_argument("Gripper embedding requires 1025 float32 values");
    for (float f : data)
      if (!std::isfinite(f)) throw std::invalid_argument("Nonfinite gripper embedding");
    if (data[1024] <= 0) throw std::invalid_argument("Invalid gripper depth");
    config.gripper_depth = data[1024];
    grasps = std::make_unique<graspgenx::Runtime>(config);
    grasps->SetGripperEmbeddings(data.data(), data.data() + 512);
    grasps->SetGraspVolume(b.grasp_volume_bounds.data());
    info = scene.configure_motion(b.motion.string(), identity, 100);
    stream = reinterpret_cast<cudaStream_t>(scene.cuda_stream());
    native::check_cuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create planner handoff event");
    points = std::make_unique<native::DeviceBuffer>(scene_native::kMaximumAttachmentPoints * 3 * sizeof(float));
  }
  ~FrozenPlanner() {
    native::finish_stream(stream);
    if (ready) cudaEventDestroy(ready);
  }
  void set_planning(const PlanningSettings& controls) {
    grasps->SetMinimumPointsInVolume(controls.minimum_points_in_volume);
    planning = controls;
  }
  void begin(const std::array<float, 7>& joints, const PlanningSettings& controls,
             const std::vector<std::array<float, 4>>& spheres, ExecutionSpeeds speeds) {
    preview = {}; displayed_grasps = {}; displayed_scores = {};
    selected_grasp = -1; grasp_ms = planning_ms = 0;
    native::check_cuda(cudaStreamWaitEvent(stream, ready), "wait for frozen scene");
    set_planning(controls);
    scene.set_measured_joints(std::vector<float>(joints.begin(), joints.end()));
    if (spheres.empty()) scene.release_attachment(); else scene.set_attachment_spheres(spheres);
    scene.set_execution_speed_scale(speeds.arm, speeds.grasp_insertion);
  }
  RetimedPlan prepare(ExecutionSpeeds speeds) {
    const auto started = now_ns();
    ++grasp_calls;
    grasps->InferDeviceAsync(selected.points.data<float>(), selected.sampled_points, 0,
                             grasp_sequence, stream);
    grasp_sequence += graspgenx::DenoisingStepCount(graspgenx::DenoiserType::kDdpm) * 100 * 3;
    native::check_cuda(cudaStreamSynchronize(stream), "wait for native grasp generation");
    grasp_ms = (now_ns() - started) / 1.e6F;
    auto output = grasps->outputs();
    displayed_grasps = native::cuda_buffer_descriptor(output.grasps, {output.grasp_count, 4, 4},
                                                       "float32", output.grasp_count * 64);
    displayed_scores = native::cuda_buffer_descriptor(output.confidence, {output.grasp_count},
                                                       "float32", output.grasp_count * 4);
    std::array<bool, 4> overflow{};
    native::check_cuda(cudaMemcpy(overflow.data(), output.ptv3_topology_overflow, sizeof(overflow),
                                  cudaMemcpyDeviceToHost),
                       "check grasp topology overflow");
    if (std::any_of(overflow.begin(), overflow.end(), [](bool v) { return v; }))
      throw std::runtime_error("Grasp topology overflow");
    std::vector<float> confidence(output.grasp_count);
    native::check_cuda(cudaMemcpy(confidence.data(), output.confidence,
                                  confidence.size() * sizeof(float), cudaMemcpyDeviceToHost),
                       "download grasp confidence");
    std::vector<unsigned char> valid(output.grasp_count);
    native::check_cuda(cudaMemcpy(valid.data(), output.valid, valid.size(), cudaMemcpyDeviceToHost),
                       "download grasp validity");
    int accepted = 0;
    for (int i = 0; i < output.grasp_count; ++i) {
      if (!std::isfinite(confidence[i]) || (i && confidence[i] > confidence[i - 1] + 1e-6F))
        throw std::runtime_error("Invalid or unsorted grasp confidence");
      if (valid[i] && confidence[i] >= planning.grasp_score) ++accepted;
    }
    if (!accepted) throw PlanningFailure("No grasp meets the object occupancy and confidence thresholds");
    // Outputs stay read-only until this job is retired. Publish before motion
    // planning; the perception owner copies them into its display buffers.
    grasp_preview_ready.store(true, std::memory_order_release);
    scene.set_execution_speed_scale(speeds.arm, speeds.grasp_insertion);
    ++planning_calls;
    const auto result = scene.plan_grasp(reinterpret_cast<std::uintptr_t>(output.grasps),
                                         std::min(planning.candidates, accepted), identity, 0,
                                         planning.approach_offset, planning.lift_offset, true,
                                         false, selected.instance_slot, selected.track_id);
    planning_ms = result.elapsed_ms;
    if (result.status != 0 || std::any_of(result.phase_success.begin(), result.phase_success.end(),
                                          [](auto s) { return !s; }))
      throw PlanningFailure("No feasible retimed grasp: status " +
                               std::to_string(result.status));
    auto plan = scene.executable_plan(speeds);
    const auto animation = scene.grasp_preview(-.045F, 0.F, .5F);
    preview = animation.positions;
    preview_phase_dt = animation.phase_dt;
    preview_phase_dt[0] /= speeds.arm;
    preview_phase_dt[1] /= speeds.arm * speeds.grasp_insertion;
    preview_phase_dt[3] /= speeds.arm;
    ++preview_generation;
    if (result.goalset_index < 0 || result.goalset_index >= output.grasp_count)
      throw std::runtime_error("Invalid selected grasp index");
    selected_grasp = result.goalset_index;
    return plan;
  }
  RetimedPlan home(ExecutionSpeeds speeds) {
    ++planning_calls;
    const auto result = scene.plan_home(0);
    planning_ms = result.elapsed_ms;
    if (!result.success) throw PlanningFailure("No collision-checked home path");
    preview = scene.task_preview(); preview_phase_dt = {result.trajectory_dt / speeds.arm};
    return scene.executable_plan(speeds, PhaseKind::Home);
  }
  RetimedPlan pose(const std::array<float, 16>& goal, bool drop_goalset, ExecutionSpeeds speeds) {
    ++planning_calls;
    const auto result = scene.plan_pose(goal, 0, drop_goalset);
    planning_ms = result.elapsed_ms;
    if (!result.success) throw PlanningFailure("No collision-checked retimed path to the target pose");
    preview = scene.task_preview(); preview_phase_dt = {result.trajectory_dt / speeds.arm};
    return scene.executable_plan(speeds, PhaseKind::Transfer);
  }
  const DeploymentBundle& b;
  scene_native::NativeMapperRuntime scene;
  scene_native::MotionConfig info;
  std::unique_ptr<graspgenx::Runtime> grasps;
  std::unique_ptr<native::DeviceBuffer> points;
  scene_native::SelectedInstance selected;
  PlanningSettings planning;
  native::DeviceTensor preview, displayed_grasps, displayed_scores;
  std::vector<float> preview_phase_dt;
  std::uint64_t preview_generation{}, grasp_sequence{};
  int selected_grasp{-1};
  float grasp_ms{}, planning_ms{};
  cudaStream_t stream{};
  cudaEvent_t ready{};
  std::atomic<bool> grasp_preview_ready{false};
  std::atomic<std::uint64_t> grasp_calls{0}, planning_calls{0}, ik_calls{0};
};

class Pipeline {
 public:
  explicit Pipeline(const DeploymentBundle& bundle) : b(bundle), scene(b.mapper.string(), 2000000, true) {
    drop_pose = b.drop;
    planning.grasp_score = b.policy.grasp_score;
    planning.minimum_points_in_volume = b.policy.minimum_points_in_volume;
    auto override_path = saved_drop_path(b);
    if (!std::filesystem::exists(override_path)) override_path = b.root / "records/operator_drop_pose.json";
    if (std::filesystem::exists(override_path)) {
      nlohmann::json saved;
      std::ifstream(override_path) >> saved;
      if (saved.at("version") != 1 || saved.at("frame") != "robot_base" || saved.at("tool_frame") != "franka_gripper")
        throw std::invalid_argument("Invalid saved drop pose contract");
      drop_pose = saved.at("robot_from_tool").get<std::array<float, 16>>();
      scene_native::validate_rigid_transform(drop_pose, "saved drop pose");
    }
    const int n = b.cameras.size();
    if (scene.camera_count() != n) throw std::invalid_argument("Mapper camera count mismatch");
    auto model = load_robot_kinematics_model(b.robot);
    if (model.joint_count != 7)
      throw std::invalid_argument("Perception requires seven ordered joints");
    std::vector<float> baselines;
    for (const auto& camera : b.cameras) {
      baselines.push_back(camera.baseline);
      transforms.insert(transforms.end(), camera.camera_from_robot.begin(),
                        camera.camera_from_robot.end());
      world_transforms.insert(world_transforms.end(), camera.robot_from_camera.begin(),
                              camera.robot_from_camera.end());
      intrinsics.insert(intrinsics.end(), camera.intrinsics.begin(), camera.intrinsics.end());
    }
    if (!b.replay.empty()) replay = std::make_unique<Replay>(b.replay, n);
    single = std::make_unique<native::NativeRuntime>(b.perception.string(), b.robot.string(),
                                                     b.cameras[0].rectification.string(), true, true, true);
    single->set_detection_regions(b.regions);
    if (!replay)
      single->open_camera(b.cameras[0].device, b.cameras[0].rectification.string(), b.fps, raw_stereo);
    if (!replay) {
      for (const auto& camera : b.cameras)
        if (!camera.camera_settings.empty()) set_camera_controls(camera.device, camera.camera_settings);
    }
    held = std::make_unique<AttachmentGeometryRuntime>(b.held_geometry, b.cameras.size());
    scene.load_static_seed(b.static_seed.string());
    scene.configure_geometry(identity);
    planner = std::make_unique<FrozenPlanner>(b, scene);
    const auto motion_config = planner->info;
    scene.enable_task_observations(true);
    settings.object_score = b.policy.object_score;
    settings.robot_score = b.policy.robot_score;
    settings.robot_dilation = b.policy.robot_dilation;
    settings.decay = b.policy.decay;
    settings.minimum_weight = b.policy.minimum_weight;
    scene.set_tsdf_runtime_parameters(settings.decay, settings.minimum_weight);
    dilation(settings.robot_dilation);
    const auto shape = scene.config().esdf_shape;
    const int maximum_slice = std::max({shape[0] * shape[1], shape[1] * shape[2], shape[0] * shape[2]});
    view_settings.slice_index = shape[2] / 2;
    scene.set_slice(2, view_settings.slice_index, view_settings.slice_range);
    stream = reinterpret_cast<cudaStream_t>(scene.cuda_stream());
    if (!b.visual_gripper.empty()) {
      std::ifstream file(b.visual_gripper, std::ios::binary);
      char magic[8];
      std::uint32_t vertices{}, faces{};
      file.read(magic, 8).read(reinterpret_cast<char*>(&vertices), 4).read(reinterpret_cast<char*>(&faces), 4);
      if (!file || std::string(magic, 8) != "RDMSH001" || !vertices || !faces || vertices > 1000000 || faces > 1000000 ||
          std::filesystem::file_size(b.visual_gripper) != 16ULL + 12ULL * (vertices + faces))
        throw std::invalid_argument("Invalid packaged gripper display mesh");
      std::vector<float> xyz(vertices * 3);
      std::vector<std::uint32_t> triangles(faces * 3);
      file.read(reinterpret_cast<char*>(xyz.data()), xyz.size() * 4);
      file.read(reinterpret_cast<char*>(triangles.data()), triangles.size() * 4);
      for (float value : xyz) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite display mesh");
      for (auto value : triangles) if (value >= vertices) throw std::invalid_argument("Invalid display mesh index");
      mesh_vertices = std::make_unique<native::DeviceBuffer>(xyz.size() * 4);
      mesh_faces = std::make_unique<native::DeviceBuffer>(triangles.size() * 4);
      native::check_cuda(cudaMemcpyAsync(mesh_vertices->pointer, xyz.data(), xyz.size() * 4, cudaMemcpyHostToDevice, stream), "upload display vertices");
      native::check_cuda(cudaMemcpyAsync(mesh_faces->pointer, triangles.data(), triangles.size() * 4, cudaMemcpyHostToDevice, stream), "upload display faces");
      native::check_cuda(cudaStreamSynchronize(stream), "complete display geometry");
    }
    for (int i = 0; i < 3; ++i)
      slots.push_back(std::make_shared<Snapshot>(n, 4ULL * motion_config.trajectory_steps * 7 * 4, maximum_slice));
  }
  void configure(const std::vector<std::vector<float>>& regions,
                 const PerceptionSettings& controls) {
    settings = controls;
    single->set_detection_regions(regions);
    single->set_tracker_config(settings.tracker_memory, settings.selected_tracker_memory,
        settings.tracker_center_distance, settings.tracker_reacquire_distance, settings.tracker_similarity, -1);
    dilation(settings.robot_dilation);
    scene.set_tsdf_runtime_parameters(settings.decay, settings.minimum_weight);
    scene.reset();
    // Mapper reset restores its retained static seed automatically.
    preview = {};
    displayed_grasps = {};
    displayed_scores = {};
  }
  void set_view(const ViewSettings& controls) {
    view_settings = controls;
    scene.set_display(controls.mode, controls.probability_class);
    scene.set_slice(controls.slice_axis, controls.slice_index, controls.slice_range);
  }
  void set_planning(const PlanningSettings& controls) { planning = controls; }
  bool task_recording_enabled() const { return task_recording.load() || planning.record_stereo; }
  void dilation(int radius) {
    single->set_robot_mask_dilation(radius);
    active_robot_dilation = radius;
  }
  bool observe(const std::optional<ControllerFeedback>& feedback, bool force_map = false,
               bool allow_live_map = true) {
    const auto matched = get_feedback ? get_feedback() : feedback;
    std::array<float, 7> joints = b.initial_joints;
    std::optional<ReplayFrame> recorded;
    if (replay) {
      recorded = replay->next();
      auto v = std::max_element(recorded->timestamps.begin(), recorded->timestamps.end()) -
               recorded->timestamps.begin();
      std::copy_n(recorded->joints.data() + v * 7, 7, joints.begin());
    } else if (matched)
      for (int i = 0; i < 7; ++i) joints[i] = matched->position[i];
    native::HostView<float> q{
        recorded ? recorded->joints.data() : joints.data(),
        std::vector<std::int64_t>{7}};
    // Update feedback/FK while waiting for RGB, keeping it outside the image's
    // inference-to-ESDF path. The same measured joints still label this frame.
    if (recorded)
      observation = single->infer_offline(
          {recorded->left.data(), {720, 1280, 3}}, {recorded->right.data(), {720, 1280, 3}}, q,
          {transforms.data(), {4, 4}}, {intrinsics.data(), {3, 3}});
    else
      observation = single->capture(q, {transforms.data(), {4, 4}}, {intrinsics.data(), {3, 3}});
    ++perception_calls;
    views = {observation.buffers.outputs};
    outputs = views[0];
    observation_robot_dilation = active_robot_dilation;
    if (recorded) {
      observation.capture_timestamp_ns = recorded->timestamps;
      observation.usb_read_timestamp_ns =
          *std::max_element(recorded->timestamps.begin(), recorded->timestamps.end());
    }
    if (!recorded &&
        (!observation.capture_timestamp_monotonic ||
         observation.capture_timestamp_ns.size() != b.cameras.size() ||
         std::any_of(observation.capture_timestamp_ns.begin(),
                     observation.capture_timestamp_ns.end(), [](auto t) { return !t; }))) {
      return false;
    }
    if (!recorded && matched) {
      const auto t = observation.usb_read_timestamp_ns;
      if (std::max(t, matched->sample_ns) - std::min(t, matched->sample_ns) > 50000000) {
          return false;
      }
    }
    const auto tool = held->tool_link();
    scene.set_tool_pose_buffers(views[0].at("robot_link_positions").data<float>() + tool * 3,
                               views[0].at("robot_link_quaternions").data<float>() + tool * 4);
    measured = joints;
    feedback_available = bool(recorded) || bool(matched);
    if (force_map || (allow_live_map && view_settings.integrate)) {
      ++mapping_calls;
      mapping = scene.integrate(outputs, {intrinsics.data(), {int(b.cameras.size()), 3, 3}},
                                {world_transforms.data(), {int(b.cameras.size()), 4, 4}},
                                settings.object_score, settings.robot_score,
                                true, view_settings.mode, view_settings.probability_class, observation.usb_read_timestamp_ns,
                                observation.inference_completed_timestamp_ns);
      last_queue_age_ms = observation.usb_queue_age_ms;
      last_rgb_to_inference_ms = observation.usb_read_to_inference_ms;
      last_camera_to_esdf_ms = -1.;
      if (!replay && observation.capture_timestamp_monotonic && !observation.capture_timestamp_ns.empty()) {
        const auto capture = *std::min_element(observation.capture_timestamp_ns.begin(), observation.capture_timestamp_ns.end());
        if (mapping.planning_esdf_ready_ns >= capture)
          last_camera_to_esdf_ms = (mapping.planning_esdf_ready_ns - capture) / 1.e6;
      }
      if (record_latency) record_latency(frame + 1, observation, mapping);
    }
    observed_tool_pose = scene.tool_pose();
    objects = scene.task_observations();
    ++frame;
    return true;
  }
  void fresh_map(const std::optional<ControllerFeedback>& feedback) {
    if (!observe(feedback, true))
      throw std::runtime_error(
          "Observation/feedback or camera timestamps exceed existing skew limits");
  }
  ObjectId capture_planning(ObjectId& object, bool pick, bool automatic) {
    dilation(settings.robot_dilation);
    fresh_map(get_feedback ? get_feedback() : std::nullopt);
    if (!feedback_available) throw std::logic_error("Planning requires measured feedback or recorded joints");
    planner->selected = {};
    if (pick) {
      if (object < 0) {
        std::vector<ObjectId> candidates;
        for (const auto& instance : objects.instances)
          if (instance.class_id == 0) candidates.push_back(instance.track_id);
        if (candidates.empty()) throw PlanningFailure("Waiting for a pickable object inside the detection region");
        std::mt19937 generator(std::random_device{}());
        object = candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(generator)];
      }
      auto found =
          std::find_if(objects.instances.begin(), objects.instances.end(),
                       [&](const auto& i) { return i.track_id == object && i.class_id == 0; });
      if (found == objects.instances.end())
        throw PlanningFailure("Object is absent from the current scene");
      std::array<float, 3> center{};
      for (int i = 0; i < 3; ++i) center[i] = .5F * (found->bounds[i] + found->bounds[i + 3]);
      try {
        selected = scene.selected_instance_points(center, b.policy.input_points, planning.selection_radius);
        object = resolve_grasp_object(object, selected.track_id, selected.instance_slot,
                                      selected.sampled_points, automatic);
      } catch (const std::invalid_argument& error) {
        throw PlanningFailure(error.what());
      }
      single->set_tracker_config(settings.tracker_memory, settings.selected_tracker_memory,
          settings.tracker_center_distance, settings.tracker_reacquire_distance, settings.tracker_similarity, object);
      if (task_recording_enabled() && record_stereo) record_stereo("before_pick");
      planner->selected = selected;
      native::check_cuda(cudaMemcpyAsync(planner->points->pointer, selected.points.pointer,
          selected.sampled_points * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream), "freeze selected points");
      planner->selected.points = native::cuda_buffer_descriptor(planner->points->pointer,
          {selected.sampled_points, 3}, "float32", selected.sampled_points * 3 * sizeof(float));
    }
    scene.export_planning_snapshot(planner->scene, pick ? selected.instance_slot : 0, planner->ready);
    return object;
  }
  native::DeviceTensor preserve_display(native::DeviceTensor value,
                                        std::unique_ptr<native::DeviceBuffer>& storage) {
      if (!value.pointer) return value;
      if (!storage || storage->bytes < value.bytes) storage = std::make_unique<native::DeviceBuffer>(value.bytes);
      native::check_cuda(cudaMemcpyAsync(storage->pointer, value.pointer, value.bytes,
          cudaMemcpyDeviceToDevice, stream), "preserve completed planning display");
      value.pointer = storage->pointer; return value;
  }
  RunRecord::GraspDisplay adopt_grasps(bool selected_only) {
    auto poses = planner->displayed_grasps, scores = planner->displayed_scores;
    const auto output = planner->grasps->outputs();
    const auto first = selected_only ? planner->selected_grasp : 0;
    if (selected_only) {
      poses = native::cuda_buffer_descriptor(output.grasps + planner->selected_grasp * 16,
                                             {1, 4, 4}, "float32", 64);
      scores = native::cuda_buffer_descriptor(output.confidence + planner->selected_grasp,
                                              {1}, "float32", 4);
    }
    displayed_grasps = preserve_display(poses, grasp_storage);
    displayed_scores = preserve_display(scores, score_storage);
    grasp_ms = planner->grasp_ms; ++preview_generation;
    RunRecord::GraspDisplay captured;
    if (poses.pointer && scores.pointer) {
      const auto count = static_cast<std::size_t>(poses.shape[0]);
      captured.poses.resize(count);
      captured.confidence.resize(count);
      captured.source_indices.resize(count);
      captured.valid.resize(count);
      native::FailureCleanup finish_capture([&] { native::finish_stream(stream); });
      auto download = [&](auto& values, const void* address) {
        native::check_cuda(cudaMemcpyAsync(values.data(), address,
            values.size() * sizeof(values.front()), cudaMemcpyDeviceToHost, stream),
            "stage recorded grasp display");
      };
      download(captured.poses, poses.pointer);
      download(captured.confidence, scores.pointer);
      download(captured.source_indices, output.source_indices + first);
      download(captured.valid, output.valid + first);
      // Retire the copies before the host arrays or the inference output can be reused.
      native::check_cuda(cudaStreamSynchronize(stream), "preserve grasp display");
    } else {
      native::check_cuda(cudaStreamSynchronize(stream), "preserve grasp display");
    }
    return captured;
  }
  RunRecord::GraspDisplay adopt_plan(bool pick) {
    preview = preserve_display(planner->preview, preview_storage);
    preview_phase_dt = planner->preview_phase_dt; ++preview_generation;
    grasp_ms = planner->grasp_ms; planning_ms = planner->planning_ms;
    RunRecord::GraspDisplay captured;
    if (pick) {
      captured = adopt_grasps(true);
      const auto output = planner->grasps->outputs();
      scene.prepare_attachment(address(planner->selected.points), planner->selected.sampled_points,
          planner->selected.instance_slot, planner->selected.track_id,
          reinterpret_cast<std::uintptr_t>(output.grasps + planner->selected_grasp * 16), identity);
    }
    native::check_cuda(cudaStreamSynchronize(stream), "retire planning output lease");
    return captured;
  }
  scene_native::AttachmentStatus attach(const std::optional<ControllerFeedback>& feedback) {
    native::FailureCleanup restore([this] {
      try {
        dilation(settings.robot_dilation);
      } catch (...) {
      }
    });
    // Integrate fresh held-object observations with the temporary radius before
    // gathering connected voxels. Restore the user's slider before remapping.
    if (task_recording_enabled() && record_stereo) record_stereo("held_before_refresh");
    dilation(kHeldObjectRobotMaskDilation);
    fresh_map(feedback);
    if (task_recording_enabled() && record_stereo) record_stereo("held_refresh_1");
    if (!observe(feedback, true)) throw std::runtime_error("Attachment observation rejected");
    if (task_recording_enabled() && record_stereo) record_stereo("held_refresh_2");
    std::vector<AttachmentGeometryInput> input;
    for (const auto& view : views) {
      const auto& p = view.at("robot_link_positions");
      const auto& q = view.at("robot_link_quaternions");
      input.push_back({p.data<float>(), q.data<float>(), p.bytes, q.bytes,
                       reinterpret_cast<cudaStream_t>(single->cuda_stream())});
    }
    auto prediction = held->capture(input);
    std::vector<TensorSet> masks;
    for (std::size_t i = 0; i < prediction.views.size(); ++i) {
      const auto& h = prediction.views[i];
      TensorSet m;
      auto add = [&](const char* key, const void* p, std::size_t count,
                     const char* dtype = "float32") {
        m[key] = native::cuda_buffer_descriptor(p, {std::int64_t(count)}, dtype, count * 4);
      };
      add("tool_position", h.tool_position, 3);
      add("tool_quaternion", h.tool_quaternion, 4);
      add("fingertip_points", h.fingertip_points, 6);
      add("fingertip_links", h.fingertip_links, 2, "int32");
      add("link_positions", h.link_positions, h.link_count * 3);
      add("link_quaternions", h.link_quaternions, h.link_count * 4);
      masks.push_back(std::move(m));
    }
    auto result = scene.attach_geometry(masks, planning.minimum_attachment_points);
    if (task_recording_enabled() && record_stereo) record_stereo("held_gather_result");
    dilation(settings.robot_dilation);
    fresh_map(feedback);
    if (!observe(feedback, true)) throw std::runtime_error("Postattachment observation rejected");
    if (task_recording_enabled() && record_stereo) record_stereo("held_restored");
    return result;
  }
  std::shared_ptr<Snapshot> snapshot() {
    for (auto& slot : slots)
      if (slot.use_count() == 1) {
        std::size_t index = 0;
        slot->view.images.clear();
        slot->view.visual_buffers.clear();
        int camera = 0;
        for (const auto& view : views) {
          const auto& rgb = view.at("left_rgb");
          const auto& depth = view.at("depth_m");
          slot->copy(rgb.pointer, rgb_bytes, index, stream);
          auto* r = slot->buffers[index - 1]->as<std::uint8_t>();
          slot->copy(depth.pointer, pixels * 4, index, stream);
          auto* d = slot->buffers[index - 1]->as<float>();
          slot->copy(nullptr, 0, index, stream);
          auto* rgba = slot->buffers[index - 1]->as<std::uint8_t>();
          slot->copy(nullptr, 0, index, stream);
          auto* clockwise = slot->buffers[index - 1]->as<std::uint8_t>();
          const int rotation = image_rotation_quarters(b.cameras[camera].robot_from_camera);
          copy_view_rgba(r, rgba, clockwise, 1280, 720, rotation, stream);
          native::check_cuda(cudaGetLastError(), "prepare leased RGBA view");
          slot->copy(nullptr, 0, index, stream);
          auto* mask = slot->buffers[index - 1]->as<std::uint32_t>();
          MappingSegmentationInput input{};
          input.boxes_xyxy = static_cast<const float*>(outputs.at("object_mask_boxes_xyxy").pointer);
          input.scores = static_cast<const float*>(outputs.at("object_scores").pointer);
          input.valid = static_cast<const std::int32_t*>(outputs.at("object_valid_int32").pointer);
          input.class_ids = static_cast<const std::int32_t*>(outputs.at("object_class_ids").pointer);
          input.track_ids = static_cast<const std::int32_t*>(outputs.at("object_track_ids").pointer);
          input.roi_probabilities = static_cast<const float*>(outputs.at("object_mask_roi_probabilities").pointer);
          input.robot_score = static_cast<const float*>(outputs.at("robot_scores").pointer);
          input.robot_probability = static_cast<const float*>(outputs.at("robot_mask_fullres_probabilities").pointer);
          input.detection_capacity = views.size() * native::kMaxObjects;
          input.roi_size = native::kRoiSize;
          copy_view_mask(input, settings, view_settings, mask, camera, views.size(), rotation, stream);
          native::check_cuda(cudaGetLastError(), "prepare leased detection mask");
          slot->copy(nullptr, 0, index, stream);
          auto* boxes = slot->buffers[index - 1]->as<float>();
          slot->copy(nullptr, 0, index, stream);
          auto* colors = slot->buffers[index - 1]->as<std::uint8_t>();
          copy_view_boxes(input, settings, view_settings, outputs.at("object_boxes_xyxy").data<float>(),
              outputs.at("robot_boxes_xyxy").data<float>(),
              boxes, colors, camera++, views.size(), rotation, stream);
          native::check_cuda(cudaGetLastError(), "prepare leased detection boxes");
          slot->view.images.push_back({r, rgba, clockwise, mask, d, 1280, 720, boxes, colors, native::kMaxObjects + 1, rotation});
        }
        slot->view.preview_steps = 0;
        slot->view.preview_phase_dt = preview.pointer ? preview_phase_dt : std::vector<float>{};
        slot->view.preview_generation = preview_generation;
        slot->view.preview_joints = nullptr;
        slot->copy(preview.pointer, preview.pointer ? preview.bytes : 0, index, stream);
        if (preview.pointer) {
          slot->view.preview_joints = slot->buffers[index - 1]->as<float>();
          slot->view.preview_steps = preview.shape[0];
        }
        const auto map = scene.cuda_buffers();
        const auto& voxels = map.at("voxels");
        const auto& rgba = map.at("voxel_rgba");
        slot->copy(voxels.pointer, voxels.bytes, index, stream);
        slot->view.voxels = slot->buffers[index - 1]->as<float>();
        slot->copy(rgba.pointer, rgba.bytes, index, stream);
        slot->view.voxel_rgba = slot->buffers[index - 1]->as<std::uint8_t>();
        slot->view.voxel_count = voxels.shape[0];
        const auto& slice = map.at("slice_voxels");
        const auto& colors = map.at("slice_rgba");
        slot->copy(slice.pointer, slice.bytes, index, stream);
        slot->view.slice_voxels = slot->buffers[index - 1]->as<float>();
        slot->copy(colors.pointer, colors.bytes, index, stream);
        slot->view.slice_rgba = slot->buffers[index - 1]->as<std::uint8_t>();
        slot->view.slice_count = slice.shape[0];
        for (const auto& item : std::vector<std::pair<std::string, std::string>>{
                 {"rgb", "left_rgb"}, {"depth", "depth_m"},
                 {"boxes", "object_mask_boxes_xyxy"},
                 {"scores", "object_scores"}, {"valid", "object_valid_int32"},
                 {"classes", "object_class_ids"}, {"tracks", "object_track_ids"},
                 {"roi", "object_mask_roi_probabilities"}, {"robot_score", "robot_scores"},
                 {"robot_probability", "robot_mask_fullres_probabilities"}})
          slot->visual(item.first, outputs.at(item.second), index, stream);
        if (displayed_grasps.pointer) {
          slot->visual("grasp_transforms", displayed_grasps, index, stream);
          slot->visual("grasp_scores", displayed_scores, index, stream);
        }
        if (mesh_vertices) {
          slot->visual("mesh_vertices", native::cuda_buffer_descriptor(mesh_vertices->pointer,
              {std::int64_t(mesh_vertices->bytes / 12), 3}, "float32", mesh_vertices->bytes), index, stream);
          slot->visual("mesh_faces", native::cuda_buffer_descriptor(mesh_faces->pointer,
              {std::int64_t(mesh_faces->bytes / 12), 3}, "uint32", mesh_faces->bytes), index, stream);
        }
        const auto spheres = views[0].find("robot_spheres_base");
        if (spheres != views[0].end()) slot->visual("robot_spheres", spheres->second, index, stream);
        slot->view.frame = frame;
        slot->view.perception = settings;
        native::check_cuda(cudaStreamSynchronize(stream), "finish immutable frame snapshot");
        return slot;
      }
    return {};
  }
  const DeploymentBundle& b;
  NativeMapperRuntime scene;
  std::unique_ptr<native::NativeRuntime> single;
  std::shared_ptr<RawStereoQueue> raw_stereo{std::make_shared<RawStereoQueue>()};
  std::unique_ptr<AttachmentGeometryRuntime> held;
  std::unique_ptr<FrozenPlanner> planner;
  std::unique_ptr<native::DeviceBuffer> preview_storage, grasp_storage, score_storage;
  std::unique_ptr<Replay> replay;
  std::vector<float> transforms, world_transforms, intrinsics;
  native::DeviceTensor preview;
  std::vector<float> preview_phase_dt;
  std::uint64_t preview_generation{};
  native::DeviceTensor displayed_grasps, displayed_scores;
  std::unique_ptr<native::DeviceBuffer> mesh_vertices, mesh_faces;
  std::vector<TensorSet> views;
  TensorSet outputs;
  CaptureResult observation;
  scene_native::MappingStats mapping;
  scene_native::TaskObservation objects;
  scene_native::SelectedInstance selected;
  std::array<float, 7> measured{};
  std::array<float, 16> observed_tool_pose = identity;
  PerceptionSettings settings;
  ViewSettings view_settings;
  PlanningSettings planning;
  std::array<float, 16> drop_pose{};
  std::atomic<bool> task_recording{false};
  bool feedback_available{false};
  std::uint64_t frame{};
  float grasp_ms{}, planning_ms{};
  double last_queue_age_ms{-1.}, last_rgb_to_inference_ms{-1.}, last_camera_to_esdf_ms{-1.};
  cudaStream_t stream{};
  std::vector<std::shared_ptr<Snapshot>> slots;
  std::function<std::optional<ControllerFeedback>()> get_feedback;
  std::function<void(std::uint64_t, const CaptureResult&, const scene_native::MappingStats&)> record_latency;
  std::function<void(const char*)> record_stereo;
  int active_robot_dilation{}, observation_robot_dilation{};
  std::uint64_t perception_calls{}, mapping_calls{};
};
}  // namespace
class Deployment::Impl {
 public:
  struct Request {
    enum Kind { Pick, Home, Configure, Planning, HomePreview, Pose, PosePreview, Gripper,
                ClearAttachment, DropPose, Capture, ClearPlan } kind;
    ObjectId object;
    PlanToken token;
    std::uint64_t epoch;
    std::vector<std::vector<float>> regions;
    PerceptionSettings settings;
    PlanningSettings planning;
    std::array<float, 16> pose{};
    bool flag{};
  };
  struct Prepared {
    PlanToken token;
    ObjectId object;
    std::uint64_t epoch, scene;
    RetimedPlan plan;
    bool pick{true};
    std::uint64_t captured_ns{};
    Request request;
  };
  struct PlanningJob {
    Request request;
    WorkKind work{WorkKind::None};
    std::uint64_t task_token{};
    ExecutionSpeeds speeds;
    PlanningSettings controls;
    std::array<float, 7> joints{};
    std::array<float, 7> planning_joints{};
    std::array<float, 16> observed_tool_pose{};
    std::vector<std::array<float, 4>> spheres;
    std::uint64_t captured_ns{}, scene{};
  };
  struct PlanningResult { PlanningJob job; RetimedPlan plan; std::string error; bool retryable{false}; PoseIkPreview ik; };
  void planning_run() noexcept {
    pthread_setname_np(pthread_self(), "native-planning");
    cudaSetDevice(0);
    while (true) {
      std::optional<PlanningJob> job;
      { std::unique_lock lock(planning_mutex);
        planning_cv.wait(lock, [&] { return quitting || planning_job.has_value(); });
        if (quitting) return;
        job = std::move(planning_job); planning_job.reset();
      }
      PlanningResult result; result.job = *job;
      try {
        auto& planner = *pipeline->planner;
        planner.begin(job->joints, job->controls, job->spheres, job->speeds);
        const auto planning_tool = planner.scene.tool_pose();
        for (int i = 0; i < 16; ++i)
          if (std::abs(planning_tool[i] - job->observed_tool_pose[i]) > .003F)
            throw std::runtime_error("Perception and planning tool frames disagree");
        // Check frame agreement at the observed joints, then plan and retime
        // from the continuous held command reference used by the driver.
        if (job->planning_joints != job->joints)
          planner.scene.set_measured_joints(
              std::vector<float>(job->planning_joints.begin(), job->planning_joints.end()));
        if (job->request.epoch != epoch) throw std::runtime_error("Planning cancelled");
        if (job->request.kind == Request::PosePreview) {
          ++planner.ik_calls;
          result.ik = planner.scene.preview_pose_ik(job->request.pose);
        } else result.plan = job->request.kind == Request::Pick ? planner.prepare(job->speeds)
            : job->request.kind == Request::Pose ? planner.pose(job->request.pose, job->request.flag, job->speeds)
            : planner.home(job->speeds);
        native::check_cuda(cudaStreamSynchronize(planner.stream), "complete planning job");
      } catch (const PlanningFailure& e) { result.error = e.what(); result.retryable = true; }
      catch (const std::exception& e) { result.error = e.what(); }
      // Even cancelled jobs retire all GPU reads before inputs may be refilled.
      native::finish_stream(pipeline->planner->stream);
      { std::lock_guard lock(planning_mutex); planning_result = std::move(result); }
      cv.notify_all();
    }
  }
  void submit_plan(Request request, ExecutionSpeeds current_speeds,
                   WorkKind work = WorkKind::None, std::uint64_t task_token = 0) {
    if (planning_busy) return;
    pipeline->planner->grasp_preview_ready.store(false, std::memory_order_relaxed);
    PlanningJob job; job.request = request; job.work = work; job.task_token = task_token;
    job.speeds = current_speeds; job.controls = pipeline->planning;
    bool auto_selection;
    { std::lock_guard lock(mutex); auto_selection = automatic; }
    if (mode == ExecutionMode::Execute) {
      const auto held = controller->held_planning_position();
      std::copy(held.begin(), held.end(), job.planning_joints.begin());
    }
    try {
      const auto requested_object = request.object;
      request.object = pipeline->capture_planning(request.object, request.kind == Request::Pick, auto_selection);
      job.request = request;
      {
        std::lock_guard lock(mutex);
        if (single_pick && single_pick->token == request.token && epoch == request.epoch)
          single_pick->object = request.object;
      }
      if (request.kind == Request::Pick)
        record->event({{"event", "object_selection"}, {"token", request.token}, {"epoch", request.epoch},
                       {"requested_object", requested_object}, {"object", request.object},
                       {"instance_slot", pipeline->planner->selected.instance_slot},
                       {"sampled_points", pipeline->planner->selected.sampled_points},
                       {"reassigned", requested_object != request.object}});
    } catch (const PlanningFailure& error) {
      job.request = request;
      {
        std::lock_guard lock(mutex);
        if (single_pick && single_pick->token == request.token && epoch == request.epoch)
          single_pick->object = request.object;
      }
      job.scene = pipeline->scene.esdf_generation();
      plan_failed(job, error.what(), true);
      return;
    }
    job.scene = pipeline->planner->scene.esdf_generation();
    if (job.scene <= retry_after_scene)
      throw std::logic_error("Planning snapshot must be newer than the rejected ESDF");
    // capture_planning completes a new observation; compare FK at those joints.
    job.joints = pipeline->measured;
    if (mode != ExecutionMode::Execute) job.planning_joints = job.joints;
    job.observed_tool_pose = pipeline->observed_tool_pose;
    job.spheres = pipeline->scene.attachment_spheres(); job.captured_ns = now_ns();
    record->event({{"event", "planning_attempt"}, {"token", request.token}, {"epoch", request.epoch},
                   {"object", request.object}, {"scene", job.scene}, {"after_scene", retry_after_scene}});
    { std::lock_guard lock(mutex);
      state.planning_scene_generation = pipeline->planner->scene.esdf_generation();
      planning_busy = true;
    }
    grasp_display_request = request;
    { std::lock_guard lock(planning_mutex); planning_job = std::move(job); }
    planning_cv.notify_one();
  }
  void collect_grasp_preview() {
    if (!pipeline->planner->grasp_preview_ready.exchange(false, std::memory_order_acquire)) return;
    if (grasp_display_request.epoch != epoch || quitting) return;
    auto captured = pipeline->adopt_grasps(false);
    { std::lock_guard lock(mutex);
      state.grasp_ms = pipeline->grasp_ms;
      state.phase = "plan_grasp";
    }
    record->grasp_display({{"event", "grasp_display"}, {"stage", "candidates"},
                           {"token", grasp_display_request.token}, {"epoch", grasp_display_request.epoch},
                           {"object", grasp_display_request.object}}, std::move(captured));
    publish();
  }
  void plan_failed(const PlanningJob& job, std::string reason, bool retryable) {
    if (epoch != job.request.epoch) return;
    retry_after_scene = std::max({retry_after_scene, job.scene, pipeline->scene.esdf_generation()});
    if (mode == ExecutionMode::Execute && retryable) {
      try { controller->held_planning_position(); }
      catch (const std::logic_error& error) { retryable = false; reason += "; " + std::string(error.what()); }
    }
    bool single_retry;
    { std::lock_guard lock(mutex); single_retry = single_pick.has_value(); }
    const bool retry_work = retryable && job.work != WorkKind::None &&
        ((job.work == WorkKind::TransferPlan && (single_retry || work_attempts < 6)) ||
         (job.work == WorkKind::HomePlan && now_ns() - work_started_ns < 120000000000ULL));
    if (retry_work && single_retry) executor->retry_plan(job.task_token);
    bool release_failed_transfer = false;
    {
      std::lock_guard lock(mutex);
      release_failed_transfer = automatic && retryable && !retry_work &&
          job.work == WorkKind::TransferPlan && epoch == job.request.epoch;
    }
    if (job.work != WorkKind::None && !retry_work)
      executor->fail_work(job.task_token, reason, release_failed_transfer);
    if (job.request.kind == Request::Pick && controller->status().payload_mass_kg == 0)
      pipeline->scene.release_attachment();
    pipeline->preview = {}; pipeline->displayed_grasps = {}; pipeline->displayed_scores = {};
    ++pipeline->preview_generation;
    if (job.request.kind == Request::Pick)
      record->event({{"event", "grasp_display"}, {"stage", "cleared"},
                     {"token", job.request.token}, {"epoch", job.request.epoch}, {"count", 0}});
    bool retry = retry_work;
    {
      std::lock_guard lock(mutex);
      if (epoch != job.request.epoch) return;
      preparing = false; prepared.reset(); state.pending_plan = 0;
      state.error = reason; state.phase = "error";
      if (retry_work) {
        state.error.clear(); state.phase = "retrying_plan";
      } else if (release_failed_transfer) {
        skip_transfer_object = job.request.object;
        state.error.clear(); state.phase = "release";
      } else if (retryable && job.work == WorkKind::None &&
                 !((job.request.kind == Request::Pose || job.request.kind == Request::Pick) && job.request.flag)) {
        retry = true;
        if (automatic && job.request.kind == Request::Pick) {
          if (auto_loop.planning_failed()) request = Request{Request::Home, -1, ++next_plan, epoch.load()};
          auto_loop.settle(pipeline->scene.tsdf_generation());
          state.phase = "auto_retry";
        } else {
          request = job.request; // Preserve the operator's target and plan token.
          state.phase = "retrying_plan";
        }
        state.error.clear();
      } else {
        automatic = false; state.automatic = false;
        clear_single_pick();
      }
    }
    record->event({{"event", "planning_failure"}, {"token", job.request.token},
                   {"epoch", job.request.epoch}, {"object", job.request.object}, {"scene", job.scene},
                   {"after_scene", retry_after_scene}, {"reason", reason}, {"retry", retry}});
  }
  void collect_plan() {
    std::optional<PlanningResult> result;
    { std::lock_guard lock(planning_mutex); result = std::move(planning_result); planning_result.reset(); }
    if (!result) return;
    // Drain candidates even if motion completed between the first poll and
    // result collection, so they can never overwrite a selected/cleared display.
    collect_grasp_preview();
    const auto& job = result->job;
    const bool current = job.request.epoch == epoch;
    if (job.request.kind == Request::PosePreview) {
      pipeline->scene.unpin_planning_instance();
      std::lock_guard lock(mutex);
      planning_busy = false; preparing = false;
      const bool ik_current = job.request.epoch == epoch;
      state.pose_preview_token = job.request.token;
      state.pose_preview_valid = ik_current && result->error.empty() && result->ik.success;
      state.pose_preview_joints = result->ik.joints;
      state.pose_preview_error = !ik_current ? "Scene changed during IK preview" : state.pose_preview_valid ? "" : result->error.empty() ? "Unreachable or in collision" : result->error;
      if (state.phase == "previewing_pose") state.phase = "observing";
      return;
    }
    if (current && result->error.empty()) {
      auto captured = pipeline->adopt_plan(job.request.kind == Request::Pick);
      if (job.request.kind == Request::Pick)
        record->grasp_display({{"event", "grasp_display"}, {"stage", "selected"},
                               {"token", job.request.token}, {"epoch", job.request.epoch},
                               {"object", job.request.object}, {"scene", job.scene},
                               {"selected_index", pipeline->planner->selected_grasp}}, std::move(captured));
      record->plan(job.request.kind == Request::Pick ? "pick" : job.request.kind == Request::Pose ? "pose" : "home",
                   job.request.token, job.request.epoch, job.request.object, result->plan);
    }
    // Mark the slot idle only after output copies complete, never on cancellation alone.
    pipeline->scene.unpin_planning_instance();
    planning_busy = false;
    if (current && epoch == job.request.epoch && result->error.empty()) {
      std::lock_guard lock(mutex);
      state.grasp_ms = pipeline->grasp_ms; state.planning_ms = pipeline->planning_ms;
    }
    if (!current || epoch != job.request.epoch) {
      if (job.request.kind == Request::Pick && controller->status().payload_mass_kg == 0) {
        pipeline->scene.release_attachment(); pipeline->preview = {};
        pipeline->displayed_grasps = {}; pipeline->displayed_scores = {};
      }
      std::lock_guard lock(mutex);
      preparing = false;
      if (job.request.kind == Request::Pose && job.request.flag && state.phase == "planning_pose") {
        state.phase = "error";
        state.error = "Scene changed during validation. Try saving again.";
      }
      if (job.request.kind == Request::Pick && job.request.flag &&
          (state.phase == "preparing" || state.phase == "plan_grasp")) {
        state.phase = "error";
        state.error = "Scene changed while preparing the pick. Try again.";
      }
      return;
    }
    if (!result->error.empty()) {
      plan_failed(job, result->error, result->retryable);
      return;
    }
    // CPU task admission can reject a completed plan as stale. That is a plan
    // failure, not a perception/GPU failure, and must not end this worker.
    try {
    if (job.work != WorkKind::None) {
      executor->complete_plan(job.task_token, std::move(result->plan));
      return;
    }
    if (job.request.kind == Request::Home) {
      if (mode == ExecutionMode::Execute)
        executor->start_home(std::move(result->plan), [this, expected = job.request.epoch] { return epoch == expected && !quitting; });
      std::lock_guard lock(mutex); preparing = false;
      if (mode != ExecutionMode::Execute && epoch == job.request.epoch) state.phase = "home_preview";
    } else {
      bool auto_execute = false;
      { std::lock_guard lock(mutex);
        if (epoch != job.request.epoch) { preparing = false; return; }
        preparing = false;
        prepared = Prepared{job.request.token, job.request.object, job.request.epoch,
                            result->plan.generation, std::move(result->plan), job.request.kind == Request::Pick,
                            job.captured_ns, job.request};
        state.pending_plan = job.request.token; state.phase = "prepared";
        auto_execute = automatic || (single_pick_execute_requested && single_pick &&
                                    single_pick->token == job.request.token);
      }
      if (auto_execute) execute(job.request.token, true);
    }
    } catch (const std::logic_error& error) {
      plan_failed(job, error.what(), true);
    }
  }
  bool retry_execution(PlanToken token, const std::string& reason) {
    std::lock_guard lock(mutex);
    if (mode != ExecutionMode::Execute || !prepared || prepared->token != token ||
        prepared->epoch != epoch || preparing || planning_busy || request || executor->status().active)
      return false;
    PlanningResult rejected;
    rejected.job.request = prepared->request;
    rejected.job.scene = prepared->scene;
    rejected.error = reason; rejected.retryable = true;
    // Deliver rejection to the perception owner, which retires preview/attachment
    // GPU state and queues the same fresh-map retry used by automatic admission.
    { std::lock_guard pending_lock(planning_mutex);
      if (planning_result) return false;
      planning_result = std::move(rejected);
    }
    prepared.reset(); state.pending_plan = 0; preparing = true;
    state.phase = "retrying_plan"; cv.notify_all();
    return true;
  }

  Impl(const std::filesystem::path& path, ExecutionMode mode)
      : bundle(DeploymentBundle::load(path)), mode(mode) {
    if (mode == ExecutionMode::Execute && !bundle.replay.empty())
      throw std::invalid_argument("Recorded replay cannot execute on hardware");
    record = std::make_unique<RunRecord>(bundle.root, mode);
    native::check_cuda(cudaSetDevice(0), "select deployment GPU");
    pipeline = std::make_unique<Pipeline>(bundle);
    controller = std::make_unique<ControllerClient>(bundle.controller_socket, mode);
    executor = std::make_unique<TaskExecutor>(*controller);
    pipeline->get_feedback = [this] { return feedback(); };
    pipeline->record_latency = [this](auto frame, const auto& observation, const auto& mapping) {
      record->latency(frame, pipeline->scene.esdf_generation(), observation, mapping);
    };
    pipeline->record_stereo = [this](const char* event) {
      auto views = pipeline->views;
      if (pipeline->single) {
        const auto inputs = pipeline->single->cuda_buffers().inputs;
        views[0].insert(inputs.begin(), inputs.end());
      }
      nlohmann::json cameras = nlohmann::json::array();
      for (const auto& camera : bundle.cameras)
        cameras.push_back({{"identity", camera.identity}, {"intrinsics", camera.intrinsics},
                           {"robot_from_camera", camera.robot_from_camera}, {"camera_settings", camera.camera_settings}});
      const bool held_debug = std::string(event).starts_with("held_") || std::string(event) == "manual";
      auto debug = held_debug ? pipeline->scene.download_gather_debug(true) : scene_native::GatherDebug{};
      const auto config = pipeline->scene.config();
      const auto attachment = pipeline->scene.attachment_status();
      nlohmann::json metadata{
          {"schema", "robot_deploy.task_capture/1"}, {"monotonic_ns", now_ns()},
          {"frame", pipeline->frame}, {"epoch", epoch.load()}, {"object", active_pick_object},
          {"task_token", executor->status().token}, {"measured_joints", pipeline->measured},
          {"tsdf_generation", pipeline->scene.tsdf_generation()}, {"esdf_generation", pipeline->scene.esdf_generation()},
          {"configured_robot_dilation", pipeline->settings.robot_dilation},
          {"observation_robot_dilation", pipeline->observation_robot_dilation},
          {"robot_mask_threshold", pipeline->settings.robot_mask}, {"robot_score_threshold", pipeline->settings.robot_score},
          {"minimum_attachment_points", pipeline->planning.minimum_attachment_points},
          {"minimum_tsdf_weight", config.minimum_tsdf_weight}, {"decay_factor", config.decay_factor},
          {"frustum_decay_factor", config.frustum_decay_factor}, {"voxel_size", config.voxel_size},
          {"grid_origin", config.origin}, {"volume_dimensions", config.volume_dimensions},
          {"block_size", pipeline->scene.mapper_block_size()},
          {"raw_tsdf_roi_half_extent_m", .30F}, {"raw_tsdf_channels", {"sdf_m", "weight"}},
          {"tool_pose_world", pipeline->scene.tool_pose()}, {"world_from_robot", identity},
          {"attachment", {{"state", attachment.state}, {"source", attachment.evidence_source},
                          {"fitting_method", "cluster"}, {"sphere_budget", 32},
              {"track_id", attachment.track_id}, {"instance_slot", attachment.instance_slot},
              {"points", attachment.gathered_point_count}, {"voxel_evaluated", attachment.voxel_evaluated}}},
          {"gather", {{"initial_radius_m", .03F}, {"neighbor_radius_m", .01F},
              {"maximum_expansion_m", .10F}, {"maximum_iterations", 32}, {"synthetic_seed_count", 2},
              {"input_voxel_count", pipeline->scene.mapped_voxel_count()}}}};
      const auto feedback = this->feedback();
      if (feedback) metadata["feedback"] = {{"sample_ns", feedback->sample_ns},
          {"position", feedback->position}, {"state", feedback->state}, {"fault", feedback->fault}};
      metadata.update({{"cameras", cameras}, {"bundle_identity", bundle.identity},
          {"capture_timestamp_ns", pipeline->observation.capture_timestamp_ns},
          {"capture_sequence", pipeline->observation.capture_sequence},
          {"usb_rgb_ns", pipeline->observation.usb_read_timestamp_ns}, {"depth_source", "nn"}});
      const auto path = record->stereo(event, views, metadata, pipeline->stream, std::move(debug.arrays));
      std::lock_guard lock(mutex);
      state.last_stereo_capture = path.string();
    };
    state.run_record = record->path.string();
    state.latency_record = record->latency_path.string();
    state.bundle_identity = bundle.identity;
    state.mode = mode;
    state.camera_count = bundle.cameras.size();
    for (const auto& camera : bundle.cameras) state.camera_intrinsics.push_back(camera.intrinsics);
    state.camera_fps = bundle.replay.empty() ? bundle.fps : 0;
    state.detection_regions = bundle.regions;
    state.perception = pipeline->settings;
    state.view = pipeline->view_settings;
    state.planning = pipeline->planning;
    state.drop_pose = pipeline->drop_pose;
    state.tool_pose = identity;
    state.measured_joints = bundle.initial_joints;
    state.speeds = speeds;
    const auto config = pipeline->scene.config();
    state.volume_dimensions = config.volume_dimensions;
    state.volume_origin = config.origin;
    state.esdf_shape = config.esdf_shape;
    state.phase = "observing";
    try {
      planning_worker = std::thread([this] { planning_run(); });
      worker = std::thread([this] { run(); });
    } catch (...) {
      quitting = true; planning_cv.notify_all();
      if (planning_worker.joinable()) planning_worker.join();
      throw;
    }
  }
  ~Impl() {
    quitting = true;
    ++epoch;
    try {
      executor->stop();
    } catch (...) {
    }
    cv.notify_all();
    planning_cv.notify_all();
    if (worker.joinable()) worker.join();
    if (planning_worker.joinable()) planning_worker.join();
    record->finish();
    executor.reset();
    controller.reset();
    pipeline.reset();
  }
  // Call with mutex held so cancellation retires every single-pick flag.
  void clear_single_pick() {
    single_pick.reset();
    single_pick_started = single_pick_execute_requested = false;
  }
  void require_idle(bool allow_automatic = false) {
    if (quitting || stopping || executor->status().active || request || preparing || planning_busy ||
        single_pick || (automatic && !allow_automatic))
      throw std::logic_error("Deployment must be idle");
    if (fatal) throw std::logic_error(state.error);
  }
  void require_observation() {
    if (!record->error().empty()) throw std::logic_error(record->error());
    if (!state.ready) throw std::logic_error("A completed observation is required");
    if (mode == ExecutionMode::Execute) {
      const auto c = controller->status();
      if (!c.feedback || !c.error.empty() || c.pending || c.feedback->fault ||
          c.feedback->state != 1 || c.feedback->accepted != c.feedback->applied ||
          now_ns() < c.feedback->sample_ns || now_ns() - c.feedback->sample_ns > 250000000)
        throw std::logic_error("Fresh acknowledged fault-free Holding required");
    }
  }
  void stop() {
    {
      std::lock_guard lock(mutex);
      // Cancel queued work and automatic selection atomically. The perception
      // owner retires an in-flight preparation before accepting another one.
      ++epoch;
      stopping = true;
      request.reset();
      prepared.reset();
      automatic = false;
      clear_single_pick();
      auto_loop.stop();
      state.pending_plan = 0;
      state.active = false;
      state.automatic = false;
      state.phase = "stopped";
    }
    executor->stop();
    std::lock_guard lock(mutex);
    stopping = false;
    cv.notify_all();
  }
  void reset_fault() {
    {
      std::lock_guard lock(mutex);
      if (mode != ExecutionMode::Execute) throw std::logic_error("Preview cannot reset robot faults");
      if (quitting || stopping || fatal) throw std::logic_error("Deployment cannot reset controller fault");
      const auto c = controller->status();
      if (!c.feedback || c.feedback->state != 5 || !c.feedback->fault ||
          now_ns() < c.feedback->sample_ns || now_ns() - c.feedback->sample_ns > 250000000)
        throw std::logic_error("Reset requires fresh protective-stop feedback; hard faults require driver restart");
      if (executor->status().phase == "resetting_fault")
        throw std::logic_error("Wait for the reset acknowledgement");
      ++epoch;
      stopping = true;
      request.reset(); prepared.reset();
      automatic = false; auto_loop.stop();
      clear_single_pick();
      state.pending_plan = 0; state.active = false; state.automatic = false;
    }
    try {
      executor->reset_fault();
    } catch (const std::exception& e) {
      std::lock_guard lock(mutex);
      stopping = false; state.phase = "error"; state.error = e.what();
      cv.notify_all();
      throw;
    }
    std::lock_guard lock(mutex);
    stopping = false; state.phase = "stopped"; state.error.clear();
    cv.notify_all();
  }
  DeploymentStatus status() const {
    std::lock_guard lock(mutex);
    auto s = state;
    s.planning.record_stereo = s.planning.record_stereo || pipeline->task_recording.load();
    if (const auto io_error = record->error(); !io_error.empty()) s.error = io_error;
    s.planning_active = planning_busy;
    s.controller = controller->status();
    if (s.controller.feedback)
      for (int j = 0; j < 7; ++j) s.measured_joints[j] = s.controller.feedback->position[j];
    const auto task = executor->status();
    s.single_pick = single_pick.has_value();
    s.busy = stopping || preparing || planning_busy || request.has_value() || task.active || s.controller.pending || s.single_pick;
    if (task.active) {
      s.active = true;
      s.phase = task.phase;
    }
    if (!task.error.empty() && task.phase == "error") s.error = task.error;
    if (!s.busy && !s.automatic && !s.pending_plan && s.error.empty() &&
        (s.phase == "executing" || s.phase == "planning_home" || s.phase == "gripper_action"))
      s.phase = "observing";
    if (mode == ExecutionMode::Execute && s.phase == "stopped") {
      if (!task.error.empty() || !s.controller.error.empty()) {
        s.error = !task.error.empty() ? task.error : s.controller.error;
        s.phase = "hold_unconfirmed";
      } else if (s.controller.pending)
        s.phase = "stopping";
    }
    return s;
  }
  void execute(PlanToken token, bool auto_pick = false) {
    std::optional<Prepared> selected;
    int minimum_points;
    {
      std::lock_guard lock(mutex);
    if (!record->error().empty()) throw std::logic_error(record->error());
    if (mode != ExecutionMode::Execute)
      throw std::logic_error("Preview cannot execute robot commands");
    if (!prepared || prepared->token != token || prepared->epoch != epoch ||
        now_ns() - prepared->captured_ns > 30000000000ULL)
      throw std::invalid_argument("Stale prepared plan token");
    // Execute the collision-checked frozen-world plan. Live detection changes
    // do not veto admission; token/age and controller-reference checks still apply.
      if (preparing || planning_busy) throw std::logic_error("Another admission is active");
      selected = *prepared; minimum_points = state.planning.minimum_attachment_points;
      auto_pick = auto_pick || (single_pick && single_pick->token == token);
      if (single_pick && single_pick->token == token) single_pick_execute_requested = true;
      preparing = true;
    }
    const auto permitted = [this, expected = selected->epoch] { return epoch == expected && !quitting; };
    try {
      if (selected->pick) executor->start_pick(selected->object, std::move(selected->plan), auto_pick, minimum_points, permitted);
      else executor->start_move(std::move(selected->plan), permitted);
    } catch (...) {
      std::lock_guard lock(mutex); preparing = false; throw;
    }
    std::lock_guard lock(mutex); preparing = false;
    if (!permitted()) return;
    if (selected->pick) {
      active_pick_object = selected->object;
      skip_transfer_object = -1;
      if (single_pick && single_pick->token == token) single_pick_started = true;
    }
    prepared.reset(); state.pending_plan = 0; state.phase = "executing";
  }
  void publish() {
    const auto tool_pose = pipeline->feedback_available ? pipeline->observed_tool_pose : identity;
    auto view = pipeline->snapshot();
    std::lock_guard lock(mutex);
    state.frame = pipeline->frame;
    state.perception_calls = pipeline->perception_calls;
    state.mapping_calls = pipeline->mapping_calls;
    state.esdf_calls = pipeline->scene.esdf_calls();
    state.grasp_calls = pipeline->planner->grasp_calls.load();
    state.planning_calls = pipeline->planner->planning_calls.load();
    state.ik_calls = pipeline->planner->ik_calls.load();
    state.tool_pose = tool_pose;
    state.measured_joints = pipeline->measured;
    state.scene_generation = pipeline->scene.esdf_generation();
    state.occupied_voxels = pipeline->mapping.occupied_voxels;
    state.inference_ms = pipeline->observation.runtime_ms;
    state.mapping_ms = pipeline->mapping.total_ms;
    state.rgb_to_esdf_ms = pipeline->mapping.usb_read_to_planning_esdf_ms;
    state.camera_to_esdf_ms = pipeline->last_camera_to_esdf_ms;
    state.rgb_queue_age_ms = pipeline->last_queue_age_ms;
    state.rgb_to_inference_ms = pipeline->last_rgb_to_inference_ms;
    state.inference_to_mapping_ms = pipeline->mapping.inference_to_mapping_ms;
    state.mapping_to_esdf_ms = pipeline->mapping.mapping_to_planning_esdf_ms;
    state.esdf_ms = pipeline->mapping.esdf_ms;
    state.grasp_ms = pipeline->grasp_ms;
    state.planning_ms = pipeline->planning_ms;
    state.objects.clear();
    for (const auto& object : pipeline->objects.instances)
      state.objects.push_back({object.track_id, object.slot, object.class_id, object.bounds});
    published_tsdf = pipeline->scene.tsdf_generation();
    state.ready = true;
    if (view)
      latest = std::move(view);
    else
      ++state.dropped_views;
  }
  std::optional<ControllerFeedback> feedback() const { return controller->status().feedback; }
  void work(const TaskStatus& task, std::uint64_t token, ExecutionSpeeds current_speeds) {
    if (task.work == WorkKind::Attach) {
      auto result = pipeline->attach(feedback());
      if (epoch != token) return;
      bool retry = false;
      {
        std::lock_guard lock(mutex);
        state.attachment_points = result.gathered_point_count;
        state.attachment_source = result.evidence_source;
        if (single_pick) {
          retry = result.gathered_point_count < pipeline->planning.minimum_attachment_points;
        } else if (automatic) {
          if (result.gathered_point_count >= pipeline->planning.minimum_attachment_points)
            auto_loop.planning_succeeded();
          else
            retry = !auto_loop.planning_failed();
        }
      }
      executor->complete_attachment(task.token, result.gathered_point_count, retry);
    } else if (task.work == WorkKind::Detach) {
      if (pipeline->task_recording_enabled() && pipeline->record_stereo) pipeline->record_stereo("after_release");
      pipeline->scene.release_attachment();
      pipeline->fresh_map(feedback());
      if (epoch != token) return;
      executor->complete_detachment(task.token);
      std::lock_guard lock(mutex);
      state.attachment_points = 0; state.attachment_source.clear();
      if (single_pick) {
        if (task.drop_reached) {
          record->event({{"event", "single_pick_completed"}, {"token", single_pick->token},
                         {"object", single_pick->object}, {"outcome", "dropped"}, {"returning_home", true}});
          clear_single_pick();
          request = Request{Request::Home, -1, ++next_plan, token};
          state.error.clear(); state.phase = "planning_home";
        } else {
          // A failed grasp's recovery opening is not a completed drop. Keep the
          // original target and token, and build another plan from a fresh map.
          request = *single_pick;
          state.error.clear(); state.phase = "retrying_plan";
          record->event({{"event", "single_pick_retry"}, {"token", single_pick->token},
                         {"object", single_pick->object}, {"reason", "grasp unconfirmed"}});
        }
      }
      if (automatic) auto_loop.settle(pipeline->scene.tsdf_generation());
    } else if (task.work == WorkKind::TransferPlan || task.work == WorkKind::HomePlan) {
      Request request{task.work == WorkKind::TransferPlan ? Request::Pose : Request::Home};
      request.epoch = token; request.token = task.token; request.object = active_pick_object;
      request.pose = pipeline->drop_pose; request.flag = true;
      if (task.token != work_token || token != work_epoch) {
        work_token = task.token; work_epoch = token; work_attempts = 0; work_started_ns = now_ns();
      }
      ++work_attempts;
      submit_plan(request, current_speeds, task.work, task.token);
    }
  }

  void run() noexcept {
    pthread_setname_np(pthread_self(), "native-percept");
    try {
      if (bundle.gpu_owner_cpu >= 0) {
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(bundle.gpu_owner_cpu, &cpus);
        int error = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
        if (error) throw std::runtime_error(std::string("GPU owner affinity: ") + std::strerror(error));
      }
      if (bundle.gpu_owner_rt_priority) {
        sched_param parameters{};
        parameters.sched_priority = bundle.gpu_owner_rt_priority;
        int error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &parameters);
        if (error) throw std::runtime_error(std::string("GPU owner FIFO scheduling: ") + std::strerror(error));
      }
    } catch (const std::exception& error) {
      std::lock_guard lock(mutex);
      state.error = error.what();
      state.phase = "error";
      state.ready = false;
      fatal = true;
      return;
    }
    cudaSetDevice(0);
    while (!quitting) {
      std::uint64_t token;
      std::optional<Request> next;
      std::optional<ViewSettings> view_update;
      bool auto_mode;
      ExecutionSpeeds current_speeds;
      {
        std::lock_guard lock(mutex);
        token = epoch.load();
        view_update = view_request;
        view_request.reset();
        next = request;
        request.reset();
        if (next && next->epoch != token) next.reset();
        auto_mode = automatic;
        current_speeds = speeds;
        if (next) {
          preparing = true;
          static constexpr const char* phases[]{"preparing", "planning_home", "configuring_perception",
              "configuring_planning", "planning_home", "planning_pose", "previewing_pose", "gripper_action",
              "clearing_attachment", "saving_drop_pose", "recording_stereo", "clearing_plan"};
          state.phase = phases[next->kind];
        }
      }
      try {
        collect_grasp_preview();
        collect_plan();
        if (view_update) {
          pipeline->set_view(*view_update);
          std::lock_guard lock(mutex);
          state.view = *view_update;
          ++state.view_revision;
        }
        const auto task = executor->status();
        {
          std::lock_guard lock(mutex);
          if (single_pick && single_pick_started && (task.phase == "error" || task.phase == "aborted"))
            throw std::runtime_error(task.error.empty() ? "Single pick interrupted" : task.error);
        }
        if (task.work != WorkKind::None && !planning_busy) {
          work(task, token, current_speeds);
          publish();
        }
        else if (next && next->epoch == token && next->kind == Request::Configure) {
          pipeline->configure(next->regions, next->settings);
          {
            std::lock_guard lock(mutex);
            state.detection_regions = next->regions;
            state.perception = next->settings;
          }
          pipeline->fresh_map(feedback());
          publish();
          std::lock_guard lock(mutex);
          state.detection_regions = next->regions;
          if (epoch == token) state.phase = "observing";
          if (automatic) auto_loop.settle(pipeline->scene.tsdf_generation());
          preparing = false;
        } else if (next && next->epoch == token && next->kind >= Request::Planning && next->kind != Request::HomePreview && next->kind != Request::Pose && next->kind != Request::PosePreview) {
          if (next->kind == Request::Planning) pipeline->set_planning(next->planning);
          else if (next->kind == Request::Capture) {
            pipeline->fresh_map(feedback());
            pipeline->record_stereo("manual");
          } else if (next->kind == Request::DropPose) {
            const auto path = saved_drop_path(bundle);
            record->save_json(path, {{"version", 1}, {"frame", "robot_base"},
                {"tool_frame", "franka_gripper"}, {"robot_from_tool", next->pose}});
            pipeline->drop_pose = next->pose;
          } else if (next->kind == Request::Gripper || next->kind == Request::ClearAttachment) {
            std::lock_guard lock(mutex);
            if (epoch != token || quitting) throw std::runtime_error("Manual action cancelled");
            executor->manual_gripper(next->flag, current_speeds.arm, next->kind == Request::ClearAttachment);

          }
          if (next->kind == Request::Planning || next->kind == Request::ClearPlan) {
            pipeline->preview = {};
            pipeline->displayed_grasps = {};
            pipeline->displayed_scores = {};
            if (controller->status().payload_mass_kg == 0) pipeline->scene.release_attachment();
            if (pipeline->single)
              pipeline->single->set_tracker_config(pipeline->settings.tracker_memory, pipeline->settings.selected_tracker_memory,
                  pipeline->settings.tracker_center_distance, pipeline->settings.tracker_reacquire_distance, pipeline->settings.tracker_similarity, -1);
          }
          publish();
          std::lock_guard lock(mutex);
          state.planning = pipeline->planning;
          state.drop_pose = pipeline->drop_pose;
          if (epoch == token) state.phase = "observing";
          preparing = false;
        } else if (next && next->epoch == token) {
          submit_plan(*next, current_speeds);
          publish();
        } else {
          // Planning owns its fixed GPU snapshot; the live mapper keeps advancing.
          bool single_mode;
          { std::lock_guard lock(mutex); single_mode = single_pick.has_value(); }
          if (!pipeline->view_settings.run && !task.active && !auto_mode && !single_mode && !planning_busy) {
            if (view_update && !pipeline->views.empty()) publish();
          } else if (pipeline->observe(feedback(), false, true))
            publish();
          else {
            if (task.active || single_mode) executor->stop();
            std::lock_guard lock(mutex);
            ++state.rejected_frames;
            ++epoch;
            request.reset();
            state.ready = false;
            prepared.reset();
            state.pending_plan = 0;
            clear_single_pick();
            if (task.active || single_mode) {
              automatic = false;
              state.automatic = false;
              state.phase = "error";
              state.error = "Observation timestamps rejected during operation; hold requested";
            }
          }
          if (auto_mode && !task.active && !planning_busy) {
            std::lock_guard lock(mutex);
            if (automatic && state.ready && epoch == token && finish_auto_requested) {
              automatic = false; state.automatic = false;
              finish_auto_requested = false; auto_loop.stop();
              request = Request{Request::Home, -1, ++next_plan, token};
            } else if (automatic && state.ready && epoch == token) {
              std::vector<ObjectId> candidates;
              for (const auto& object : state.objects)
                if (object.class_id == 0 && object.id != skip_transfer_object) candidates.push_back(object.id);
              const int choice = auto_loop.next(pipeline->scene.tsdf_generation(),
                                                int(candidates.size()), now_ns() / 1.e9);
              if (choice >= 0)
                request = Request{Request::Pick, candidates[choice], ++next_plan, token};
              else if (auto_loop.take_empty_home()) {
                request = Request{Request::Home, -1, ++next_plan, token};
                state.phase = "planning_home";
                record->event({{"event", "auto_empty_home"}, {"epoch", token},
                               {"scene", pipeline->scene.tsdf_generation()}});
              } else if (candidates.empty())
                state.phase = "waiting_for_objects";
              if (!auto_loop.running()) {
                automatic = false;
                state.automatic = false;
                state.phase = "idle";
              }
            }
          }
        }
      } catch (const std::exception& e) {
        if (epoch == token && next && (next->kind == Request::Gripper || next->kind == Request::ClearAttachment)) {
          try { controller->stop(); } catch (...) {}
        }
        const auto task = executor->status();
        if (epoch == token && task.work != WorkKind::None) {
          try {
            executor->fail_work(task.token, e.what());
          } catch (...) {
          }
        } else if (epoch == token && task.active) {
          try {
            executor->stop();
          } catch (...) {
          }
        }
        std::lock_guard lock(mutex);
        preparing = false;
        if (epoch == token) {
          state.error = e.what();
          state.phase = "error";
          prepared.reset();
          state.pending_plan = 0;
          if (!next && task.work == WorkKind::None) fatal = true;
          if (automatic && next && next->kind == Request::Pick && !task.active) {
            if (auto_loop.planning_failed())
              request = Request{Request::Home, -1, ++next_plan, token};
            auto_loop.settle(pipeline->scene.tsdf_generation());
            state.error.clear();
            state.phase = "auto_retry";
          } else {
            automatic = false;
            state.automatic = false;
          }
          clear_single_pick();
        }
        if (fatal) {
          state.ready = false;
        }
      }
      {
        std::lock_guard lock(mutex);
        // Stop can invalidate a dequeued request before its branch runs, or
        // during snapshot capture. Neither path may strand the busy flag.
        // planning_busy still protects GPU inputs until a posted job retires.
        if (epoch != token) preparing = false;
      }
      try {
        record->append(status(), epoch.load(), executor->status(), pipeline->raw_stereo->recording());
      } catch (const std::exception& e) {
        ++epoch;
        try { executor->stop(); } catch (...) {}
        std::lock_guard lock(mutex);
        fatal = true; automatic = false; state.automatic = false;
        clear_single_pick();
        request.reset(); prepared.reset(); state.pending_plan = 0;
        state.ready = false; state.phase = "error";
        state.error = std::string("Run record failed: ") + e.what();
      }
      if (fatal) return;
      std::unique_lock lock(mutex);
      // Live capture already blocks for the next camera frame. An extra sleep
      // makes ready RGB wait in the queue; replay still yields between frames.
      const bool paused = !pipeline->view_settings.run && !executor->status().active && !automatic;
      cv.wait_for(lock, std::chrono::milliseconds(paused ? 16 : bundle.replay.empty() ? 0 : 5),
                  [&] { return quitting || request.has_value() || view_request.has_value(); });
    }
  }
  DeploymentBundle bundle;
  ExecutionMode mode;
  std::unique_ptr<RunRecord> record;
  std::unique_ptr<Pipeline> pipeline;
  std::unique_ptr<ControllerClient> controller;
  std::unique_ptr<TaskExecutor> executor;
  mutable std::mutex mutex;
  std::condition_variable cv;
  DeploymentStatus state;
  ExecutionSpeeds speeds;
  std::optional<Request> request;
  std::optional<ViewSettings> view_request;
  std::optional<Prepared> prepared;
  std::optional<Request> single_pick;
  bool single_pick_started{}, single_pick_execute_requested{};
  std::shared_ptr<Snapshot> latest;
  std::atomic<bool> quitting{false};
  std::atomic<std::uint64_t> epoch{1};
  std::uint64_t published_tsdf{};
  PlanToken next_plan{};
  bool preparing{}, automatic{}, fatal{}, stopping{};
  ObjectId active_pick_object{-1}, skip_transfer_object{-1};
  AutoPickLoop auto_loop;
  bool finish_auto_requested{false};
  std::uint64_t work_token{}, work_epoch{}, work_started_ns{};
  int work_attempts{};
  std::uint64_t retry_after_scene{};
  std::mutex planning_mutex;
  std::condition_variable planning_cv;
  std::optional<PlanningJob> planning_job;
  std::optional<PlanningResult> planning_result;
  Request grasp_display_request{Request::Pick}; // Perception-owner publication epoch.
  std::atomic<bool> planning_busy{false};
  std::thread planning_worker;
  std::thread worker;
  void queue_idle(Request next, bool hardware = false, bool settings = false) {
    require_idle(settings);
    require_observation();
    if (hardware && mode != ExecutionMode::Execute) throw std::logic_error("Preview cannot send robot commands");
    next.epoch = ++epoch;
    prepared.reset();
    state.pending_plan = 0;
    state.error.clear();
    request = next;
    cv.notify_all();
  }
};
Deployment::Deployment(const std::filesystem::path& path, ExecutionMode mode)
    : impl_(std::make_unique<Impl>(path, mode)) {}
Deployment::~Deployment() = default;
void Deployment::save_settings(const std::filesystem::path& path, const std::string& json) {
  impl_->record->save_json(path, nlohmann::json::parse(json));
}
void Deployment::set_speeds(ExecutionSpeeds speeds) {
  speeds.validate();
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle(true);
  impl_->speeds = speeds;
  impl_->state.speeds = speeds;
  impl_->state.phase = "observing";
  ++impl_->epoch;
  impl_->prepared.reset();
  impl_->state.pending_plan = 0;
}
void Deployment::set_perception(const std::vector<std::vector<float>>& regions,
                               const std::optional<PerceptionSettings>& settings) {
  if (settings) {
    for (float value : {settings->object_score, settings->robot_score, settings->object_mask, settings->robot_mask,
})
      if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("Detection and mask thresholds must be in [0, 1]");
    if (settings->robot_dilation < 0 || settings->robot_dilation > 16 ||
        !std::isfinite(settings->decay) || settings->decay <= 0 || settings->decay > 1 ||
        !std::isfinite(settings->minimum_weight) || settings->minimum_weight <= 0 || settings->minimum_weight > 5)
      throw std::invalid_argument("Invalid dilation or TSDF settings");
    if (settings->tracker_memory < 0 || settings->selected_tracker_memory < settings->tracker_memory ||
        settings->selected_tracker_memory > 1800 || !std::isfinite(settings->tracker_center_distance) ||
        !std::isfinite(settings->tracker_reacquire_distance) || settings->tracker_center_distance <= 0 ||
        settings->tracker_reacquire_distance < settings->tracker_center_distance ||
        !std::isfinite(settings->tracker_similarity) || settings->tracker_similarity < -1 || settings->tracker_similarity > 1)
      throw std::invalid_argument("Invalid tracking settings");
  }
  if (regions.size() != impl_->bundle.cameras.size())
    throw std::invalid_argument("Object regions required for every camera");
  for (const auto& row : regions) {
    if (row.size() < 7 || row.size() > 65 || row.size() % 2 != 1 || (row[0] != 0 && row[0] != 1))
      throw std::invalid_argument("Region requires boolean enable and 3..32 vertices");
    for (float value : row)
      if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("Region coordinates must be finite and normalized");
  }
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle(true);
  if (impl_->controller->status().payload_mass_kg > 0)
    throw std::logic_error("Release the held payload before changing perception");
  const auto token = ++impl_->epoch;
  impl_->prepared.reset();
  impl_->state.pending_plan = 0;
  impl_->state.ready = false;
  impl_->state.objects.clear();
  impl_->state.error.clear();
  impl_->request = Impl::Request{Impl::Request::Configure, -1, 0, token, regions,
                                 settings.value_or(impl_->state.perception)};
  impl_->cv.notify_all();
}
void Deployment::set_view(const ViewSettings& settings) {
  if (settings.mode < 0 || settings.mode > 5 || settings.probability_class < 0 ||
      settings.probability_class > 2 || settings.slice_axis < 0 || settings.slice_axis > 2 ||
      settings.slice_index < 0 || !std::isfinite(settings.slice_range) || settings.slice_range <= 0)
    throw std::invalid_argument("Invalid TSDF or ESDF view settings");
  std::lock_guard lock(impl_->mutex);
  if (impl_->quitting || impl_->fatal) throw std::logic_error("Deployment is unavailable");
  if (settings.slice_index >= impl_->state.esdf_shape[settings.slice_axis])
    throw std::invalid_argument("ESDF slice index exceeds the selected axis");
  impl_->view_request = settings;
  impl_->cv.notify_all();
}
void Deployment::set_planning(const PlanningSettings& settings) {
  if (settings.denoiser != 0 || settings.candidates < 1 || settings.candidates > 100 || settings.minimum_attachment_points < kMinimumGraspPoints ||
      settings.minimum_attachment_points > 200 || settings.minimum_points_in_volume < 0 ||
      settings.minimum_points_in_volume > 3500 || !std::isfinite(settings.grasp_score) ||
      settings.grasp_score < -1 || settings.grasp_score > 1 || !std::isfinite(settings.selection_radius) ||
      settings.selection_radius <= 0 || settings.selection_radius > .5F)
    throw std::invalid_argument("Invalid grasp or attachment settings");
  for (float value : {settings.approach_offset, settings.lift_offset})
    if (!std::isfinite(value) || value < -.30F || value > -.03F)
      throw std::invalid_argument("Approach and lift offsets must be in [-0.30, -0.03] m");
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::Planning};
  request.planning = settings;
  impl_->queue_idle(request, false, true);
}
void Deployment::clear_plan() {
  std::lock_guard lock(impl_->mutex);
  impl_->queue_idle(Impl::Request{Impl::Request::ClearPlan});
}
void Deployment::set_gripper(bool closed) {
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::Gripper};
  request.flag = closed;
  impl_->queue_idle(request, true);
}
void Deployment::clear_attachment() {
  std::lock_guard lock(impl_->mutex);
  impl_->queue_idle(Impl::Request{Impl::Request::ClearAttachment}, true);
}
void Deployment::set_drop_pose(const std::array<float, 16>& pose) {
  scene_native::validate_rigid_transform(pose, "drop pose");
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::DropPose};
  request.pose = pose;
  impl_->queue_idle(request);
}
void Deployment::capture_stereo() {
  std::lock_guard lock(impl_->mutex);
  impl_->queue_idle(Impl::Request{Impl::Request::Capture});
}
PlanToken Deployment::prepare_home() {
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::HomePreview};
  request.token = ++impl_->next_plan;
  impl_->queue_idle(request);
  return request.token;
}
PlanToken Deployment::prepare_pose(const std::array<float, 16>& pose, bool drop_goalset) {
  scene_native::validate_rigid_transform(pose, "target pose");
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::Pose};
  request.pose = pose;
  request.flag = drop_goalset;
  request.token = ++impl_->next_plan;
  impl_->queue_idle(request);
  return request.token;
}
PlanToken Deployment::prepare_pick(ObjectId object) {
  if (object < 0) throw std::invalid_argument("Invalid object ID");
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle();
  impl_->require_observation();
  impl_->prepared.reset();
  impl_->state.error.clear();
  auto token = ++impl_->next_plan;
  impl_->request = Impl::Request{Impl::Request::Pick, object, token, impl_->epoch};
  impl_->state.pending_plan = 0;
  impl_->cv.notify_all();
  return token;
}
PlanToken Deployment::preview_pose(const std::array<float, 16>& pose) {
  scene_native::validate_rigid_transform(pose, "IK preview pose");
  std::lock_guard lock(impl_->mutex);
  Impl::Request request{Impl::Request::PosePreview};
  request.pose = pose; request.token = ++impl_->next_plan;
  impl_->queue_idle(request);
  return request.token;
}
void Deployment::execute(PlanToken token) {
  try { impl_->execute(token); }
  catch (const std::logic_error& error) {
    if (!impl_->retry_execution(token, error.what())) throw;
  }
}
void Deployment::start_auto() {
  if (impl_->mode != ExecutionMode::Execute)
    throw std::logic_error("Preview cannot start automatic hardware operation");
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle();
  impl_->require_observation();
  impl_->automatic = true;
  impl_->finish_auto_requested = false;
  impl_->state.error.clear();
  impl_->state.automatic = true;
  impl_->state.phase = "observing";
  impl_->skip_transfer_object = -1;
  impl_->auto_loop.start(impl_->published_tsdf);
  impl_->prepared.reset();
  impl_->state.pending_plan = 0;
  impl_->cv.notify_all();
}
void Deployment::finish_auto() {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->automatic) throw std::logic_error("Auto is not running");
  impl_->finish_auto_requested = true;
}
PlanToken Deployment::prepare_random_pick() {
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle(); impl_->require_observation();
  Impl::Request request{Impl::Request::Pick};
  // Choose from the next completed planning observation. An empty region keeps
  // waiting; once sampled, every retry retains that object's tracked identity.
  request.object = -1;
  request.token = ++impl_->next_plan;
  impl_->queue_idle(request, true);
  impl_->single_pick = impl_->request;
  impl_->single_pick_started = false;
  impl_->single_pick_execute_requested = false;
  return request.token;
}
void Deployment::go_home() {
  std::lock_guard lock(impl_->mutex);
  impl_->require_idle();
  impl_->require_observation();
  impl_->state.error.clear();
  impl_->prepared.reset();
  impl_->request = Impl::Request{Impl::Request::Home, -1, ++impl_->next_plan, impl_->epoch};
  impl_->state.pending_plan = 0;
  impl_->cv.notify_all();
}
void Deployment::stop() { impl_->stop(); }
void Deployment::reset_fault() { impl_->reset_fault(); }
void Deployment::set_task_recording(bool enabled) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->quitting || impl_->fatal) throw std::logic_error("Deployment is unavailable");
  if (impl_->pipeline->task_recording.exchange(enabled) != enabled)
    impl_->record->event({{"event", "task_recording"}, {"enabled", enabled}});
}
void Deployment::set_raw_stereo_recording(bool enabled) {
  set_raw_stereo_recording(enabled, 10);
}
void Deployment::set_raw_stereo_recording(bool enabled, unsigned fps) {
  if (enabled && !impl_->bundle.replay.empty())
    throw std::logic_error("Full-resolution recording requires a live camera");
  impl_->pipeline->raw_stereo->enable(enabled, fps, impl_->bundle.fps);
}
std::optional<RawStereoFrame> Deployment::take_raw_stereo() {
  return impl_->pipeline->raw_stereo->take();
}
std::uint64_t Deployment::raw_stereo_dropped() const {
  return impl_->pipeline->raw_stereo->dropped();
}
std::string Deployment::raw_stereo_metadata() const {
  const auto& b = impl_->bundle;
  const auto& c = b.cameras.at(0);
  return nlohmann::json{{"bundle_identity", b.identity}, {"bundle", b.root.string()},
      {"camera_identity", c.identity}, {"device", c.device}, {"camera_fps", b.fps},
      {"stereo_size", {2560, 720}}, {"run_record", impl_->record->path.filename().string()},
      {"rectification", c.rectification.string()}, {"inference_intrinsics", c.intrinsics},
      {"baseline_m", c.baseline}, {"robot_from_camera", c.robot_from_camera},
      {"camera_settings", c.camera_settings}}.dump();
}
DeploymentStatus Deployment::status() const { return impl_->status(); }
FrameLease Deployment::acquire_view() const {
  std::lock_guard lock(impl_->mutex);
  FrameLease lease;
  if (impl_->latest) {
    lease.view_ = impl_->latest->view;
    lease.owner_ = impl_->latest;
  }
  return lease;
}
}  // namespace robot_deploy
