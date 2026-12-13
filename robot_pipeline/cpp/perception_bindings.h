// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "perception_core.h"
#include "binding_tensor.h"
namespace robot_deploy {
namespace py = pybind11;
using NativeDepthFilter = native::NativeDepthFilter;
constexpr int kModelWidth = native::kModelWidth, kModelHeight = native::kModelHeight;
inline py::dict calibration_dict(const CalibrationMaps& c) {
  py::dict d;
  d["fx"] = c.fx;
  d["fy"] = c.fy;
  d["cx"] = c.cx;
  d["cy"] = c.cy;
  d["baseline_m"] = c.baseline_m;
  return d;
}
class NativeRuntime : public native::NativeRuntime {
 public:
  using native::NativeRuntime::NativeRuntime;
  void open_camera(const std::string& device, const std::string& map, int fps) {
    native::NativeRuntime::open_camera(device, map, fps);
  }
  py::dict infer_rgb(py::array left, py::array right, py::object joints, py::object transform,
                     py::object intrinsics) {
    bindings::HostInput<std::uint8_t> l(left), r(right);
    bindings::HostInput<float> q(joints), t(transform), k(intrinsics);
    native::CaptureResult result;
    {
      py::gil_scoped_release release;
      result = native::NativeRuntime::infer_offline(l.view, r.view, q.view, t.view, k.view);
    }
    py::dict output;
    for (const char* key : {"depth_m", "object_boxes_xyxy", "object_scores", "object_valid_int32",
                            "object_class_ids", "robot_boxes_xyxy", "robot_scores",
                            "object_mask_roi_probabilities", "robot_mask_fullres_probabilities"})
      output[key] = bindings::download(result.buffers.outputs.at(key));
    const bool with_prior = !joints.is_none() && !transform.is_none();
    output["robot_sphere_mask_active"] = with_prior;
    output["robot_prior_mode"] = with_prior ? "with_prior" : "without_prior";
    output["robot_score_kind"] = with_prior ? "roi_validity" : "detection_confidence";
    output["runtime_ms"] = result.runtime_ms;
    return output;
  }
  py::dict infer_cuda(py::object joints, py::object transform, py::object intrinsics) {
    bindings::HostInput<float> q(joints), t(transform), k(intrinsics);
    native::CaptureResult result;
    {
      py::gil_scoped_release release;
      result = native::NativeRuntime::infer_cuda(q.view, t.view, k.view);
    }
    return bindings::capture(result);
  }
  py::dict capture(py::object joints, py::object transform, py::object intrinsics) {
    bindings::HostInput<float> q(joints), t(transform), k(intrinsics);
    native::CaptureResult result;
    {
      py::gil_scoped_release release;
      result = native::NativeRuntime::capture(q.view, t.view, k.view);
    }
    return bindings::capture(result);
  }
  py::dict calibration() const { return calibration_dict(native::NativeRuntime::calibration()); }
  py::dict cuda_buffers() const { return bindings::buffers(native::NativeRuntime::cuda_buffers()); }
  py::array robot_sphere_mask_fullres() const {
    return bindings::download(native::NativeRuntime::robot_sphere_mask_fullres());
  }
};
}  // namespace robot_deploy
