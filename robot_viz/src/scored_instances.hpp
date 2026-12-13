// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "viz/viewer.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace viz {

struct PreparedScoredInstances {
  const float* transforms = nullptr;
  const std::uint8_t* colors = nullptr;
  std::vector<std::int32_t> source_indices;
};

class CudaScoredInstances {
 public:
  explicit CudaScoredInstances(std::size_t capacity);
  ~CudaScoredInstances();

  CudaScoredInstances(const CudaScoredInstances&) = delete;
  CudaScoredInstances& operator=(const CudaScoredInstances&) = delete;

  bool can_hold(std::size_t count) const noexcept;
  PreparedScoredInstances prepare(ScoredMeshInstanceView view,
                                  std::size_t maximum_instances,
                                  float minimum_score,
                                  cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace viz
