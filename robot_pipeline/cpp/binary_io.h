// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace robot_deploy {
template <typename T>
T read_scalar(std::ifstream& stream, const char* label) {
  T value{};
  stream.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!stream) {
    throw std::runtime_error(std::string("Truncated binary field: ") + label);
  }
  return value;
}


template <typename T>
std::vector<T> read_vector(
    std::ifstream& stream, std::size_t elements, const char* label) {
  const auto current = stream.tellg();
  if (current < 0) throw std::runtime_error("Invalid binary stream position");
  stream.seekg(0, std::ios::end);
  const auto end = stream.tellg();
  stream.seekg(current);
  if (end < current || elements > static_cast<std::size_t>(end - current) / sizeof(T))
    throw std::runtime_error(std::string("Truncated binary array: ") + label);
  std::vector<T> output(elements);
  stream.read(
      reinterpret_cast<char*>(output.data()),
      static_cast<std::streamsize>(elements * sizeof(T)));
  if (!stream) {
    throw std::runtime_error(std::string("Truncated robot-model field: ") + label);
  }
  return output;
}

}  // namespace robot_deploy
