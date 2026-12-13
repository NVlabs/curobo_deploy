// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pybind11/pybind11.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace viz::detail {
namespace py = pybind11;

struct CudaArray {
  py::object owner;
  std::uintptr_t pointer = 0;
  std::vector<py::ssize_t> shape;
  std::vector<py::ssize_t> strides;
  std::string typestr;
  std::optional<std::uintptr_t> producer_stream;
  std::size_t element_count = 1;

  explicit CudaArray(py::object object) : owner(std::move(object)) {
    if (!py::hasattr(owner, "__cuda_array_interface__")) {
      throw py::type_error("expected an object with __cuda_array_interface__");
    }
    const py::dict interface =
        py::cast<py::dict>(owner.attr("__cuda_array_interface__"));
    if (!interface.contains("shape") || !interface.contains("typestr") ||
        !interface.contains("data")) {
      throw py::value_error("incomplete __cuda_array_interface__ dictionary");
    }

    for (const py::handle value : py::cast<py::tuple>(interface["shape"])) {
      const auto dimension = py::cast<py::ssize_t>(value);
      if (dimension < 0) throw py::value_error("CUDA array has a negative dimension");
      if (dimension != 0 && element_count >
          static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()) / dimension)
        throw py::value_error("CUDA array shape is too large");
      element_count *= static_cast<std::size_t>(dimension);
      shape.push_back(dimension);
    }
    typestr = py::cast<std::string>(interface["typestr"]);
    const py::tuple data = py::cast<py::tuple>(interface["data"]);
    if (data.size() < 1) {
      throw py::value_error("__cuda_array_interface__ data must contain a pointer");
    }
    pointer = py::cast<std::uintptr_t>(data[0]);
    if (element_count != 0 && pointer == 0)
      throw py::value_error("Nonempty CUDA array has a null pointer");

    const py::object strides_object = interface.contains("strides")
                                          ? py::reinterpret_borrow<py::object>(interface["strides"])
                                          : py::none();
    if (!strides_object.is_none()) {
      for (const py::handle value : py::cast<py::tuple>(strides_object)) {
        strides.push_back(py::cast<py::ssize_t>(value));
      }
      if (strides.size() != shape.size()) {
        throw py::value_error("CUDA array strides and shape ranks differ");
      }
    }

    if (interface.contains("stream")) {
      const py::object stream = py::reinterpret_borrow<py::object>(interface["stream"]);
      if (!stream.is_none()) producer_stream = py::cast<std::uintptr_t>(stream);
    }
  }

  void require_type(const char code, int bytes, const char* name) const {
    const std::string suffix = std::string(1, code) + std::to_string(bytes);
    if (typestr.size() != suffix.size() + 1 || typestr.substr(1) != suffix) {
      throw py::type_error(std::string(name) + " must have dtype " + suffix +
                           "; received " + typestr);
    }
    if (typestr.front() != '<' && typestr.front() != '=' && typestr.front() != '|') {
      throw py::type_error(std::string(name) + " must use native/little-endian data");
    }
    if (element_count > static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()) / bytes)
      throw py::value_error(std::string(name) + " byte size is too large");
  }

  void require_shape(std::initializer_list<py::ssize_t> trailing,
                     const char* name) const {
    if (shape.size() != trailing.size()) {
      throw py::value_error(std::string(name) + " has the wrong rank");
    }
    std::size_t index = 0;
    for (const py::ssize_t expected : trailing) {
      if (expected >= 0 && shape[index] != expected) {
        throw py::value_error(std::string(name) + " has an unexpected shape");
      }
      ++index;
    }
  }

  void require_c_contiguous(std::size_t item_size, const char* name) const {
    if (strides.empty()) return;
    py::ssize_t expected = static_cast<py::ssize_t>(item_size);
    for (std::size_t reverse = shape.size(); reverse > 0; --reverse) {
      const std::size_t dimension = reverse - 1;
      if (shape[dimension] > 1 && strides[dimension] != expected) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
      }
      const auto size = std::max<py::ssize_t>(shape[dimension], 1);
      if (expected > std::numeric_limits<py::ssize_t>::max() / size)
        throw py::value_error(std::string(name) + " strides are too large");
      expected *= size;
    }
  }

  std::size_t row_pitch(std::size_t item_size, std::size_t packed_row) const {
    if (strides.empty()) return packed_row;
    if (shape.size() < 2) {
      throw py::value_error("CUDA image must have at least two dimensions");
    }
    py::ssize_t expected = static_cast<py::ssize_t>(item_size);
    for (std::size_t reverse = shape.size(); reverse > 1; --reverse) {
      const std::size_t dimension = reverse - 1;
      if (shape[dimension] > 1 && strides[dimension] != expected) {
        throw py::value_error("CUDA image rows must be contiguous");
      }
      const auto size = std::max<py::ssize_t>(shape[dimension], 1);
      if (expected > std::numeric_limits<py::ssize_t>::max() / size)
        throw py::value_error("CUDA image strides are too large");
      expected *= size;
    }
    if (strides.front() < static_cast<py::ssize_t>(packed_row)) {
      throw py::value_error("CUDA image row stride is smaller than a packed row");
    }
    return static_cast<std::size_t>(strides.front());
  }
};

inline cudaStream_t select_stream(const CudaArray& array, const py::object& explicit_stream) {
  std::uintptr_t value = 0;
  if (!explicit_stream.is_none()) {
    value = py::cast<std::uintptr_t>(explicit_stream);
  } else if (array.producer_stream.has_value()) {
    value = *array.producer_stream;
  }
  return reinterpret_cast<cudaStream_t>(value);
}

inline void merge_producer_stream(CudaArray& first, const CudaArray& second,
                                  const py::object& explicit_stream) {
  if (!explicit_stream.is_none()) return;
  if (!first.producer_stream.has_value()) {
    first.producer_stream = second.producer_stream;
    return;
  }
  if (second.producer_stream.has_value() &&
      first.producer_stream != second.producer_stream) {
    throw py::value_error(
        "CUDA inputs advertise different producer streams; pass stream explicitly");
  }
}

}  // namespace viz::detail
