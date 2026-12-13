// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <robot_deploy/deployment.h>
#include <robot_deploy/task_executor.h>
#include <chrono>
#include <nlohmann/json.hpp>
#include <fstream>
#include <unistd.h>
#include "native_tensor.h"
#include "scene_types.h"
#include <iomanip>
#include <string_view>
#include <deque>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <thread>
#include <pthread.h>

namespace robot_deploy {
// Disk streams are touched only by native-io after construction.
class RunRecordWriter {
 public:
  RunRecordWriter(const std::filesystem::path& root, ExecutionMode mode) {
    std::filesystem::create_directories(root / "records");
    const auto timestamp = std::chrono::system_clock::now().time_since_epoch();
    path =
        root / "records" /
        (std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(timestamp).count()) +
         "-" + std::to_string(::getpid()) + ".jsonl");
    output.open(path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    latency_path = path;
    latency_path.replace_extension("latency.csv");
    latency_output.open(latency_path);
    latency_output.exceptions(std::ios::failbit | std::ios::badbit);
    latency_output << "frame,scene,camera,sequence,capture_ns,usb_rgb_ns,inference_done_ns,esdf_ready_ns,"
                      "queue_dropped,queue_age_ms,rgb_to_inference_ms,inference_gpu_ms,inference_to_mapping_ms,"
                      "mapping_to_esdf_ms,rgb_to_esdf_ms,camera_to_esdf_ms,mapping_gpu_ms,esdf_gpu_ms,soe,"
                      "mapping_input_pack_gpu_ms,tsdf_gpu_ms\n";
    latency_output << std::setprecision(9);
    std::ifstream manifest(root / "deployment.json");
    nlohmann::json assets;
    manifest >> assets;
    output << nlohmann::json{{"event", "start"},
                             {"manifest", assets},
                             {"mode", mode == ExecutionMode::Execute ? "execute" : "preview"},
                             {"commands_sent_at_start", false}}
                  .dump()
           << '\n';
    output.flush();
  }
  void latency(std::uint64_t frame, std::uint64_t scene, const native::CaptureResult& observation,
               const scene_native::MappingStats& mapping) {
    for (std::size_t camera = 0; camera < observation.capture_sequence.size(); ++camera) {
      const auto capture = observation.capture_timestamp_ns.at(camera);
      const auto ready = mapping.planning_esdf_ready_ns;
      const double camera_ms = capture && ready >= capture ? (ready - capture) / 1.e6 : -1.;
      latency_output << frame << ',' << scene << ',' << camera << ','
                     << observation.capture_sequence[camera] << ',' << capture << ','
                     << observation.usb_read_timestamp_ns << ','
                     << observation.inference_completed_timestamp_ns << ',' << ready << ','
                     << observation.usb_queue_dropped_total.at(camera) << ','
                     << observation.usb_queue_age_ms << ',' << observation.usb_read_to_inference_ms << ','
                     << observation.runtime_ms << ',' << mapping.inference_to_mapping_ms << ','
                     << mapping.mapping_to_planning_esdf_ms << ',' << mapping.usb_read_to_planning_esdf_ms << ','
                     << camera_ms << ',' << mapping.total_ms << ',' << mapping.esdf_ms << ','
                     << observation.capture_timestamp_source_soe << ',' << mapping.input_pack_ms << ','
                     << mapping.tsdf_ms << '\n';
    }
    // Buffered per-frame records; flush once a second outside the measured path.
    const auto now = std::chrono::steady_clock::now();
    if (now - last_latency_flush >= std::chrono::seconds(1)) {
      latency_output.flush();
      last_latency_flush = now;
    }
  }
  struct Array {
    std::string name, field, dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
    std::size_t camera{};
  };
  void stereo(const std::filesystem::path& target, const std::string& event,
              const std::vector<Array>& data, const nlohmann::json& metadata) {
    const auto staging = std::filesystem::path(target.string() + ".partial");
    std::filesystem::create_directory(staging);
    nlohmann::json arrays = nlohmann::json::array();
    for (const auto& tensor : data) {
        const std::map<std::string, std::string> dtypes{
            {"float16", "<f2"}, {"float32", "<f4"}, {"uint8", "|u1"},
            {"int32", "<i4"}, {"uint32", "<u4"}};
        const auto dtype = dtypes.at(tensor.dtype);
        std::string shape = "(";
        for (auto extent : tensor.shape) shape += std::to_string(extent) + ", ";
        shape += ")";
        std::string header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': " + shape + ", }";
        header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
        header += '\n';
        const unsigned char prefix[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
              static_cast<unsigned char>(header.size() & 255), static_cast<unsigned char>(header.size() >> 8)};
        std::ofstream file(staging / tensor.name, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char*>(prefix), sizeof(prefix));
        file.write(header.data(), header.size());
        file.write(reinterpret_cast<const char*>(tensor.bytes.data()), tensor.bytes.size());
        file.close();
        arrays.push_back({{"file", tensor.name}, {"camera", tensor.camera}, {"field", tensor.field},
                          {"shape", tensor.shape}, {"dtype", tensor.dtype}});
    }
    auto complete = metadata;
    complete["event"] = event;
    complete["arrays"] = arrays;
    std::ofstream complete_file(staging / "COMPLETE.json");
    complete_file.exceptions(std::ios::failbit | std::ios::badbit);
    complete_file << complete.dump(2) << '\n';
    complete_file.close();
    std::filesystem::rename(staging, target);
    output << nlohmann::json{{"event", "stereo_capture"}, {"trigger", event}, {"path", target.string()}}.dump() << '\n';
    output.flush();
  }
  void plan(const char* stage, std::uint64_t token, std::uint64_t epoch, ObjectId object,
            const RetimedPlan& plan, std::uint64_t monotonic_ns) {
    nlohmann::json phases = nlohmann::json::array();
    for (const auto& phase : plan.phases)
      phases.push_back({{"kind", int(phase.kind)},
                        {"spatial_controls", phase.spatial_controls},
                        {"timing_controls", phase.timing_controls},
                        {"duration", phase.duration},
                        {"speed", phase.execution_speed_scale},
                        {"payload_mass_kg", phase.payload_mass_kg}});
    output << nlohmann::json{{"event", "plan"},
                             {"stage", stage},
                             {"monotonic_ns", monotonic_ns},
                             {"token", token},
                             {"epoch", epoch},
                             {"object", object},
                             {"scene", plan.generation},
                             {"arm_speed", plan.speeds.arm},
                             {"insertion_multiplier", plan.speeds.grasp_insertion},
                             {"phases", phases}}
                  .dump()
           << '\n';
    output.flush();
  }
  void append(const DeploymentStatus& s, std::uint64_t epoch, const TaskStatus& task,
              std::chrono::steady_clock::time_point now, bool recording) {
    const std::string phase = task.active ? task.phase : s.phase;
    const auto error = task.phase == "error" ? task.error : s.error;
    const auto monotonic_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    const bool status_due = phase != last_phase || error != last_error ||
                            epoch != last_epoch || now - last >= std::chrono::seconds(1);
    const bool feedback_due = recording && s.controller.feedback &&
                              s.controller.feedback->sample_ns > last_feedback_sample;
    if (!status_due && !feedback_due) return;
    nlohmann::json feedback = nullptr;
    if (s.controller.feedback) {
      const auto& f = *s.controller.feedback;
      feedback = {{"sample_ns", f.sample_ns},
                  {"state", f.state},
                  {"fault", f.fault},
                  {"accepted", f.accepted},
                  {"applied", f.applied},
                  {"position", f.position},
                  {"command_position", f.command_position}};
    }
    if (feedback_due) {
      output << nlohmann::json{{"event", "controller_feedback"}, {"monotonic_ns", monotonic_ns},
                               {"frame", s.frame}, {"epoch", epoch}, {"phase", phase},
                               {"feedback", feedback}}.dump() << '\n';
      last_feedback_sample = s.controller.feedback->sample_ns;
    }
    if (!status_due) return;
    nlohmann::json objects = nlohmann::json::array();
    for (const auto& object : s.objects)
      if (object.class_id == 0) objects.push_back(object.id);
    output << nlohmann::json{{"event", "status"},
                             {"monotonic_ns", monotonic_ns},
                             {"epoch", epoch},
                             {"phase", phase},
                             {"single_pick", s.single_pick},
                             {"error", error},
                             {"frame", s.frame},
                             {"camera_fps", s.camera_fps},
                             {"latency_record", s.latency_record},
                             {"rgb_to_esdf_ms", s.rgb_to_esdf_ms},
                             {"camera_to_esdf_ms", s.camera_to_esdf_ms},
                             {"rgb_queue_age_ms", s.rgb_queue_age_ms},
                             {"rgb_to_inference_ms", s.rgb_to_inference_ms},
                             {"inference_to_mapping_ms", s.inference_to_mapping_ms},
                             {"mapping_to_esdf_ms", s.mapping_to_esdf_ms},
                             {"esdf_gpu_ms", s.esdf_ms},
                             {"scene", s.scene_generation},
                             {"depth_source", "nn"},
                             {"detection_regions", s.detection_regions},
                             {"perception", {{"object_score", s.perception.object_score},
                                             {"robot_score", s.perception.robot_score},
                                             {"object_mask", s.perception.object_mask},
                                             {"robot_mask", s.perception.robot_mask},
                                             {"robot_dilation", s.perception.robot_dilation},
                                             {"decay", s.perception.decay},
                                             {"minimum_weight", s.perception.minimum_weight},
                                             {"tracker_memory", s.perception.tracker_memory},
                                             {"selected_tracker_memory", s.perception.selected_tracker_memory},
                                             {"tracker_center_distance", s.perception.tracker_center_distance},
                                             {"tracker_reacquire_distance", s.perception.tracker_reacquire_distance},
                                             {"tracker_similarity", s.perception.tracker_similarity}}},
                             {"planning", {{"denoiser", s.planning.denoiser}, {"candidates", s.planning.candidates},
                                           {"minimum_attachment_points", s.planning.minimum_attachment_points},
                                           {"approach_offset", s.planning.approach_offset}, {"lift_offset", s.planning.lift_offset},
                                           {"grasp_score", s.planning.grasp_score}, {"selection_radius", s.planning.selection_radius},
                                           {"refine", s.planning.refine}, {"record_stereo", s.planning.record_stereo}}},
                             {"speeds", {s.speeds.arm, s.speeds.grasp_insertion}},
                             {"drop_robot_from_tool", s.drop_pose},
                             {"view", {{"mode", s.view.mode}, {"probability_class", s.view.probability_class},
                                       {"slice_axis", s.view.slice_axis}, {"slice_index", s.view.slice_index},
                                       {"slice_range", s.view.slice_range}, {"integrate", s.view.integrate}}},
                             {"retiming_enabled", s.retiming_enabled},
                             {"activity", {{"perception", s.perception_calls}, {"mapping", s.mapping_calls},
                                           {"esdf", s.esdf_calls}, {"grasp", s.grasp_calls},
                                           {"planning", s.planning_calls}, {"ik_preview", s.ik_calls}}},
                             {"pending_plan", s.pending_plan},
                             {"feedback", feedback},
                             {"controller",
                              {{"pending", s.controller.pending},
                               {"payload_mass_kg", s.controller.payload_mass_kg},
                               {"feedback_present", bool(s.controller.feedback)},
                               {"error", s.controller.error}}},
                             {"objects", objects},
                             {"attachment_points", s.attachment_points},
                             {"attachment_source", s.attachment_source},
                             {"rejected_frames", s.rejected_frames},
                             {"dropped_views", s.dropped_views},
                             {"timing_ms",
                              {s.inference_ms, s.mapping_ms, s.grasp_ms, s.planning_ms}}}
                  .dump()
           << '\n';
    output.flush();
    last_phase = phase;
    last_error = error;
    last_epoch = epoch;
    last = now;
  }
  void event(const nlohmann::json& value) {
    output << value.dump() << '\n';
    output.flush();
  }
  void finish() noexcept {
    try {
      output << "{\"event\":\"shutdown\"}\n";
      output.flush();
      latency_output.flush();
    } catch (...) {
    }
  }
  std::filesystem::path path;
  std::filesystem::path latency_path;

 private:
  std::ofstream output;
  std::ofstream latency_output;
  std::string last_phase, last_error;
  std::uint64_t last_epoch{}, last_feedback_sample{};
  std::uint64_t stereo_count{};
  std::chrono::steady_clock::time_point last{};
  std::chrono::steady_clock::time_point last_latency_flush{};
};
class RunRecord {
 public:
  RunRecord(const std::filesystem::path& root, ExecutionMode mode)
      : writer(root, mode), path(writer.path), latency_path(writer.latency_path),
        worker([this] { run(); }) {}
  ~RunRecord() { finish(); }
  std::string error() const { std::lock_guard lock(mutex); return failure; }
  void enqueue(std::function<void()> operation) {
    std::lock_guard lock(mutex);
    if (!failure.empty()) throw std::runtime_error(failure);
    if (closing) throw std::runtime_error("Run record closed");
    if (queue.size() >= 256) {
      failure = "Audit I/O queue full (256 records)";
      throw std::runtime_error(failure);
    }
    queue.push_back(std::move(operation)); cv.notify_one();
  }
  void latency(std::uint64_t frame, std::uint64_t scene, const native::CaptureResult& observation,
               const scene_native::MappingStats& mapping) {
    // CaptureResult descriptors contain borrowed pointers, but writer.latency
    // uses CPU timestamps only; strip buffers so no GPU ownership leaks to I/O.
    auto metadata = observation; metadata.buffers = {}; metadata.views.clear();
    enqueue([this, frame, scene, metadata = std::move(metadata), mapping] {
      writer.latency(frame, scene, metadata, mapping);
    });
  }
  void plan(const char* stage, std::uint64_t token, std::uint64_t epoch, ObjectId object,
            const RetimedPlan& plan) {
    const auto now = std::chrono::steady_clock::now();
    const auto monotonic_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    enqueue([this, stage = std::string(stage), token, epoch, object, plan, monotonic_ns] {
      writer.plan(stage.c_str(), token, epoch, object, plan, monotonic_ns);
    });
  }
  void append(const DeploymentStatus& status, std::uint64_t epoch, const TaskStatus& task, bool recording) {
    const auto now = std::chrono::steady_clock::now();
    enqueue([this, status, epoch, task, now, recording] { writer.append(status, epoch, task, now, recording); });
  }
  void event(nlohmann::json value) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    if (!value.contains("monotonic_ns"))
      value["monotonic_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    enqueue([this, value = std::move(value)] { writer.event(value); });
  }
  struct GraspDisplay {
    std::vector<std::array<float, 16>> poses;
    std::vector<float> confidence;
    std::vector<std::int32_t> source_indices;
    std::vector<std::uint8_t> valid;
  };
  void grasp_display(nlohmann::json event, GraspDisplay display) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    event["monotonic_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    enqueue([this, event = std::move(event), display = std::move(display)]() mutable {
      event["count"] = display.poses.size();
      event["pose_frame"] = "robot_base";
      event["pose_layout"] = "row_major_4x4";
      event["robot_from_grasp"] = display.poses;
      event["confidence"] = display.confidence;
      event["source_indices"] = display.source_indices;
      event["valid"] = display.valid;
      writer.event(event);
    });
  }
  void save_json(const std::filesystem::path& target, nlohmann::json content) {
    enqueue([target, content = std::move(content)] {
      const auto temporary = std::filesystem::path(target.string() + ".tmp");
      std::filesystem::create_directories(target.parent_path());
      std::ofstream file(temporary); file.exceptions(std::ios::failbit | std::ios::badbit);
      file << content.dump(2) << '\n'; file.close(); std::filesystem::rename(temporary, target);
    });
  }
  std::filesystem::path stereo(const char* event, const std::vector<native::TensorSet>& views,
                              const nlohmann::json& metadata, cudaStream_t stream,
                              scene_native::HostTensors debug = {}) {
    if (stereo_pending.fetch_add(1) >= 8) {
      --stereo_pending; throw std::runtime_error("Eight task captures are still draining");
    }
    auto reservation = std::shared_ptr<void>(this, [this](void*) { --stereo_pending; });
    std::vector<RunRecordWriter::Array> data;
    native::FailureCleanup finish_staging([&] { native::finish_stream(stream); });
    // Only explicit captures cross to CPU; ordinary image flow stays on GPU.
    for (std::size_t camera = 0; camera < views.size(); ++camera)
      for (const char* key : {"left_rgb_fp16_nchw", "right_rgb_fp16_nchw", "inference_robot_state", "depth_m",
                             "left_rgb", "robot_mask_fullres_probabilities", "robot_geometry_mask", "robot_scores",
                             "robot_link_positions", "robot_link_quaternions",
                             "object_mask_roi_probabilities", "object_mask_boxes_xyxy",
                             "object_scores", "object_track_ids", "object_valid_int32"}) {
        const auto found = views[camera].find(key);
        if (found == views[camera].end()) {
          if (std::string_view(key).starts_with("object_") ||
              std::string_view(key) == "robot_geometry_mask" || std::string_view(key) == "left_rgb") continue;
          throw std::runtime_error(std::string("Missing task capture tensor: ") + key);
        }
        const auto& tensor = found->second;
        RunRecordWriter::Array array;
        array.name = "camera" + std::to_string(camera) + "_" + key + ".npy";
        array.field = key; array.dtype = tensor.dtype; array.shape = tensor.shape;
        array.camera = camera; array.bytes.resize(tensor.bytes); data.push_back(std::move(array));
        auto& bytes = data.back().bytes;
        native::check_cuda(cudaMemcpyAsync(bytes.data(), tensor.pointer, bytes.size(),
            cudaMemcpyDeviceToHost, stream), "stage requested stereo capture");
      }
    native::check_cuda(cudaStreamSynchronize(stream), "finish requested stereo staging");
    for (auto& [name, tensor] : debug) {
      RunRecordWriter::Array array;
      array.name = "scene_" + name + ".npy";
      array.field = name; array.dtype = tensor.dtype; array.shape = std::move(tensor.shape);
      array.bytes = std::move(tensor.bytes); data.push_back(std::move(array));
    }
    const auto target = path.parent_path() / (path.stem().string() + "-stereo-" + std::to_string(++stereo_count));
    enqueue([this, target, event = std::string(event), data = std::move(data), metadata, reservation] {
      writer.stereo(target, event, data, metadata);
    });
    return target;
  }
  void finish() noexcept {
    { std::lock_guard lock(mutex); closing = true; }
    cv.notify_all();
    if (worker.joinable()) worker.join();
  }
 private:
  void run() noexcept {
    pthread_setname_np(pthread_self(), "native-io");
    while (true) {
      std::function<void()> operation;
      { std::unique_lock lock(mutex); cv.wait(lock, [&] { return closing || !queue.empty(); });
        if (queue.empty()) break;
        operation = std::move(queue.front()); queue.pop_front();
      }
      try { operation(); }
      catch (const std::exception& e) {
        std::lock_guard lock(mutex); failure = std::string("Run record failed: ") + e.what();
        queue.clear(); closing = true; break;
      }
    }
    writer.finish();
  }
  RunRecordWriter writer;
 public:
  const std::filesystem::path path, latency_path;
 private:
  mutable std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::function<void()>> queue;
  std::string failure;
  bool closing{false};
  std::uint64_t stereo_count{};
  std::atomic<int> stereo_pending{0};
  std::thread worker;
};
}  // namespace robot_deploy
