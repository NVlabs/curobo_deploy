// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace viz::detail {

template <typename T>
T read_scalar(std::ifstream& stream, const char* label) {
  T value{};
  stream.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!stream) {
    throw std::runtime_error(std::string("Truncated robot visual asset: ") + label);
  }
  return value;
}

inline std::string read_string(std::ifstream& stream, const char* label) {
  const auto length = read_scalar<std::uint32_t>(stream, label);
  if (length == 0 || length > 4096) {
    throw std::runtime_error(std::string("Invalid robot asset string: ") + label);
  }
  std::string value(length, '\0');
  stream.read(value.data(), static_cast<std::streamsize>(length));
  if (!stream) {
    throw std::runtime_error(std::string("Truncated robot visual asset: ") + label);
  }
  if (value.find('\0') != std::string::npos)
    throw std::runtime_error("Invalid embedded null in robot asset string");
  return value;
}

template <typename T>
std::vector<T> read_vector(std::ifstream& stream, std::size_t count,
                           const char* label) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::runtime_error(std::string("Oversized robot asset field: ") + label);
  }
  const auto position = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto remaining = stream.tellg() - position;
  stream.seekg(position);
  if (!stream || remaining < 0 || count > static_cast<std::size_t>(remaining) / sizeof(T))
    throw std::runtime_error(std::string("Truncated robot visual asset: ") + label);
  std::vector<T> result(count);
  stream.read(reinterpret_cast<char*>(result.data()),
              static_cast<std::streamsize>(count * sizeof(T)));
  if (!stream) {
    throw std::runtime_error(std::string("Truncated robot visual asset: ") + label);
  }
  return result;
}

struct RobotAsset {
  std::string runtime_directory;
  std::vector<std::string> link_names;
  std::vector<float> vertices;
  std::vector<std::uint32_t> triangles, vertex_links;
  std::vector<std::uint8_t> colors;
};

inline RobotAsset read_robot_asset(const std::string& filename) {
  std::ifstream stream(filename, std::ios::binary);
  if (!stream) throw std::runtime_error("Could not open robot visual asset: " + filename);
  const auto magic = read_vector<char>(stream, 8, "magic");
  if (std::string(magic.begin(), magic.end()) != std::string("VIZROB2\0", 8) ||
      read_scalar<std::uint32_t>(stream, "version") != 2)
    throw std::runtime_error("Unsupported robot visual asset; export VIZROB2 with cuRobo");
  const auto vertices = read_scalar<std::uint32_t>(stream, "vertex count");
  const auto triangles = read_scalar<std::uint32_t>(stream, "triangle count");
  const auto links = read_scalar<std::uint32_t>(stream, "link count");
  if (!vertices || !triangles || !links ||
      links > std::filesystem::file_size(filename) / sizeof(std::uint32_t))
    throw std::runtime_error("Invalid robot visual asset dimensions");
  RobotAsset asset;
  asset.runtime_directory = read_string(stream, "runtime directory");
  const std::filesystem::path sibling(asset.runtime_directory);
  if (sibling.filename().string() != asset.runtime_directory ||
      asset.runtime_directory == "." || asset.runtime_directory == "..")
    throw std::runtime_error("Invalid robot runtime sibling directory");
  for (std::uint32_t i = 0; i < links; ++i)
    asset.link_names.push_back(read_string(stream, "link name"));
  asset.vertices = read_vector<float>(stream, std::size_t{vertices} * 3, "vertices");
  asset.triangles = read_vector<std::uint32_t>(stream, std::size_t{triangles} * 3, "triangles");
  asset.vertex_links = read_vector<std::uint32_t>(stream, vertices, "vertex link indices");
  asset.colors = read_vector<std::uint8_t>(stream, std::size_t{vertices} * 4, "vertex colors");
  for (float value : asset.vertices)
    if (!std::isfinite(value)) throw std::runtime_error("Nonfinite robot vertex");
  for (auto index : asset.triangles)
    if (index >= vertices) throw std::runtime_error("Invalid robot triangle index");
  for (auto index : asset.vertex_links)
    if (index >= links) throw std::runtime_error("Invalid robot vertex link index");
  if (stream.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("Unexpected trailing robot visual data");
  return asset;
}

}  // namespace viz::detail
