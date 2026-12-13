// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "native_tensor.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace robot_deploy::bindings {
namespace py = pybind11;
template <class T>
struct HostInput {
  py::array_t<T, py::array::c_style | py::array::forcecast> array;
  native::HostView<T> view;
  explicit HostInput(const py::object& value) {
    if (value.is_none()) return;
    auto a = decltype(array)::ensure(value);
    if (!a) throw std::invalid_argument("Input must be a contiguous numeric array");
    array = std::move(a);
    std::vector<std::int64_t> shape;
    for (int i = 0; i < array.ndim(); ++i) shape.push_back(array.shape(i));
    view = {array.data(), std::move(shape)};
  }
};
inline py::dict tensor(const native::DeviceTensor& t, py::object owner = py::none()) {
  py::dict d;
  d["ptr"] = reinterpret_cast<std::uintptr_t>(t.pointer);
  d["shape"] = py::tuple(py::cast(t.shape));
  d["dtype"] = t.dtype;
  d["nbytes"] = t.bytes;
  d["readonly"] = false;
  d["writable"] = false;
  if (!owner.is_none()) d["owner"] = owner;
  return d;
}
inline py::dict tensors(const native::TensorSet& ts) {
  py::dict out;
  for (const auto& [key, t] : ts) out[py::str(key)] = tensor(t);
  return out;
}
inline native::TensorSet tensor_inputs(const py::dict& values) {
  native::TensorSet ts;
  for (auto item : values) {
    const auto key = py::cast<std::string>(item.first);
    auto d = py::cast<py::dict>(item.second);
    ts[key] = {reinterpret_cast<const void*>(py::cast<std::uintptr_t>(d["ptr"])),
               py::cast<std::vector<std::int64_t>>(d["shape"]), py::cast<std::string>(d["dtype"]),
               py::cast<std::size_t>(d["nbytes"])};
  }
  return ts;
}
inline py::dict buffers(const native::BufferSet& b) {
  py::dict out;
  out["inputs"] = tensors(b.inputs);
  out["outputs"] = tensors(b.outputs);
  out["stream"] = b.stream;
  out["lifetime"] = "borrowed until next inference";
  return out;
}
inline py::dict capture(const native::CaptureResult& r) {
  py::dict d;
  d["runtime_ms"] = r.runtime_ms;
  d["inference_completed_timestamp_ns"] = r.inference_completed_timestamp_ns;
  if (r.views.empty())
    d["buffers"] = buffers(r.buffers);
  else {
    py::list views;
    for (const auto& v : r.views) views.append(tensors(v));
    d["views"] = views;
  }
  auto counters = [&](const char* key, const auto& values) {
    if (values.size() == 1)
      d[key] = values[0];
    else
      d[key] = py::tuple(py::cast(values));
  };
  counters("capture_timestamp_ns", r.capture_timestamp_ns);
  counters("capture_sequence", r.capture_sequence);
  counters("usb_queue_dropped_total", r.usb_queue_dropped_total);
  d["capture_timestamp_monotonic"] = r.capture_timestamp_monotonic;
  d["capture_timestamp_source_soe"] = r.capture_timestamp_source_soe;
  d["usb_read_timestamp_ns"] = r.usb_read_timestamp_ns;
  d["usb_frame_wait_ms"] = r.usb_frame_wait_ms;
  d["usb_queue_age_ms"] = r.usb_queue_age_ms;
  d["usb_read_to_inference_ms"] = r.usb_read_to_inference_ms;
  return d;
}
inline py::array download(const native::DeviceTensor& t) {
  py::array result(py::dtype(t.dtype), t.shape);
  if (result.nbytes() != std::int64_t(t.bytes))
    throw std::invalid_argument("Native tensor byte extent mismatch");
  if (t.bytes &&
      cudaMemcpy(result.mutable_data(), t.pointer, t.bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("CUDA tensor download failed");
  return result;
}
}  // namespace robot_deploy::bindings
