// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "attachment_geometry_bindings.h"
#include <robot_deploy/attachment_geometry.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
namespace py = pybind11;
namespace robot_deploy {
namespace {
AttachmentGeometryInput input(const py::dict& outputs, std::uintptr_t stream) {
  AttachmentGeometryInput result;
  auto read = [&](const char* name, const char* type, std::size_t& bytes) {
    const auto d = py::cast<py::dict>(outputs[name]);
    if (py::cast<std::string>(d["dtype"]) != type)
      throw std::invalid_argument(std::string("Invalid FK input dtype: ") + name);
    bytes = py::cast<std::size_t>(d["nbytes"]);
    return py::cast<std::uintptr_t>(d["ptr"]);
  };
  result.link_positions = reinterpret_cast<const float*>(read("robot_link_positions", "float32", result.position_bytes));
  result.link_quaternions = reinterpret_cast<const float*>(read("robot_link_quaternions", "float32", result.quaternion_bytes));
  result.producer_stream = reinterpret_cast<cudaStream_t>(stream);
  return result;
}
py::dict output(const AttachmentGeometryView& v, const py::capsule& lease) {
  py::dict result;
  auto put = [&](const char* name, const void* pointer, std::vector<std::int64_t> shape,
                 const char* dtype = "float32") {
    std::size_t elements = 1;
    for (auto size : shape) elements *= size;
    py::dict d;
    d["ptr"] = reinterpret_cast<std::uintptr_t>(pointer);
    d["shape"] = std::move(shape); d["dtype"] = dtype;
    // PyTorch's CUDA array importer rejects the readonly flag. These leased
    // buffers are never modified by the producer; retain the legacy descriptor.
    d["nbytes"] = elements * sizeof(float); d["readonly"] = false;
    // Each descriptor retains the slot even if a caller keeps just one buffer.
    d["owner"] = lease;
    result[name] = std::move(d);
  };
  put("fingertip_points", v.fingertip_points, {2,3}); put("fingertip_links", v.fingertip_links, {2}, "int32");
  put("link_positions", v.link_positions, {v.link_count,3}); put("link_quaternions", v.link_quaternions, {v.link_count,4});
  put("tool_position", v.tool_position, {3});
  put("tool_quaternion", v.tool_quaternion, {4});
  return result;
}
class AttachmentGeometryBinding {
 public:
  AttachmentGeometryBinding(const std::string& geometry, int cameras) : runtime_(geometry, cameras) {}
  std::vector<py::dict> capture(const std::vector<py::dict>& views, const std::vector<std::uintptr_t>& streams) {
    if (views.size() != streams.size()) throw std::invalid_argument("Geometry producer stream count mismatch");
    std::vector<AttachmentGeometryInput> inputs;
    for (std::size_t i=0; i<views.size(); ++i) inputs.push_back(input(views[i], streams[i]));
    AttachmentGeometrySnapshot prediction;
    { py::gil_scoped_release release; prediction = runtime_.capture(inputs); }
    auto holder = std::make_unique<std::shared_ptr<const void>>(prediction.owner);
    py::capsule lease(holder.get(), [](void* p) { delete static_cast<std::shared_ptr<const void>*>(p); });
    holder.release();
    std::vector<py::dict> result;
    for (const auto& view : prediction.views) result.push_back(output(view, lease));
    return result;
  }
 private:
  AttachmentGeometryRuntime runtime_;
};
} // namespace
void bind_attachment_geometry(py::module_& module) {
  py::class_<AttachmentGeometryBinding>(module, "NativeAttachmentGeometryRuntime")
      .def(py::init<const std::string&,int>())
      .def("capture", &AttachmentGeometryBinding::capture);
}
} // namespace robot_deploy
