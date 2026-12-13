// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exercise production metadata/lifetime helpers without a GPU or GL context.
#include "cuda_array.hpp"
#include "cuda_owners.hpp"
#include "robot_asset.hpp"

#include <pybind11/stl.h>

namespace {
bool fail_create = false, fail_record = false, ready = false;
int synchronizations = 0, destroyed = 0;
}

extern "C" {
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
  if (fail_create) return cudaErrorMemoryAllocation;
  *event = reinterpret_cast<cudaEvent_t>(new int(0));
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t, cudaStream_t) {
  return fail_record ? cudaErrorInvalidResourceHandle : cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t) {
  return ready ? cudaSuccess : cudaErrorNotReady;
}
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t) {
  ++synchronizations;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  delete reinterpret_cast<int*>(event);
  ++destroyed;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
  ++synchronizations;
  return cudaSuccess;
}
const char* CUDARTAPI cudaGetErrorString(cudaError_t) { return "injected CUDA error"; }
}

PYBIND11_MODULE(_viz_contract_test, module) {
  namespace py = pybind11;
  using namespace viz::detail;
  module.def("asset", [](const std::string& filename) {
    const auto asset = read_robot_asset(filename);
    return py::make_tuple(asset.runtime_directory, asset.link_names,
                          asset.vertices.size() / 3, asset.triangles.size() / 3);
  });
  module.def("arrays", [](py::object first, py::object second, py::object stream) {
    CudaArray a(first), b(second);
    for (const auto* array : {&a, &b}) {
      array->require_type('f', 4, "points");
      array->require_shape({-1, 3}, "points");
      array->require_c_contiguous(4, "points");
    }
    merge_producer_stream(a, b, stream);
    return reinterpret_cast<std::uintptr_t>(select_stream(a, stream));
  }, py::arg("first"), py::arg("second"), py::arg("stream") = py::none());
  module.def("image_pitch", [](py::object object) {
    CudaArray array(object);
    array.require_type('u', 1, "image");
    array.require_shape({-1, -1, 4}, "image");
    return array.row_pitch(1, static_cast<std::size_t>(array.shape[1]) * 4);
  });
  py::class_<CudaOwners>(module, "Owners")
      .def(py::init<>())
      .def("retain", [](CudaOwners& owners, py::object object) {
        owners.retain(nullptr, {object});
      })
      .def("release_completed", &CudaOwners::release_completed);
  module.def("configure", [](bool create_error, bool record_error, bool complete) {
    fail_create = create_error;
    fail_record = record_error;
    ready = complete;
    synchronizations = destroyed = 0;
  });
  module.def("counts", [] { return py::make_tuple(synchronizations, destroyed); });
}
