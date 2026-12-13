// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pybind11/pybind11.h>
#include <cuda_runtime_api.h>

#include <deque>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace viz::detail {

// Keep Python producers alive until their asynchronous CUDA reads finish.
class CudaOwners {
 public:
  ~CudaOwners() {
    for (auto& batch : pending_) {
      cudaEventSynchronize(batch.event);
      cudaEventDestroy(batch.event);
    }
  }

  CudaOwners() = default;
  CudaOwners(const CudaOwners&) = delete;
  CudaOwners& operator=(const CudaOwners&) = delete;

  void retain(cudaStream_t stream, std::vector<pybind11::object> owners) {
    if (owners.empty()) return;
    Batch batch;
    try {
      release_completed();
      check(cudaEventCreateWithFlags(&batch.event, cudaEventDisableTiming));
      check(cudaEventRecord(batch.event, stream));
      batch.owners = std::move(owners);
      pending_.push_back(std::move(batch));
    } catch (...) {
      // Setters may already have enqueued reads. Retain the producers through
      // stream completion even when event creation/recording or queuing fails.
      cudaStreamSynchronize(stream);
      if (batch.event != nullptr) cudaEventDestroy(batch.event);
      throw;
    }
  }

  void release_completed() {
    auto current = pending_.begin();
    while (current != pending_.end()) {
      const auto status = cudaEventQuery(current->event);
      if (status == cudaErrorNotReady) {
        ++current;
        continue;
      }
      check(status);
      check(cudaEventDestroy(current->event));
      current = pending_.erase(current);
    }
  }

 private:
  static void check(cudaError_t status) {
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("CUDA owner event: ") + cudaGetErrorString(status));
  }

  struct Batch {
    cudaEvent_t event = nullptr;
    std::vector<pybind11::object> owners;
  };
  std::deque<Batch> pending_;
};

}  // namespace viz::detail
