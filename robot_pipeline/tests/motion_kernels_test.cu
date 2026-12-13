// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "motion_kernels.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Buffer {
  float* data = nullptr;
  int size;
  explicit Buffer(int count) : size(count) { check(cudaMalloc(&data, size * sizeof(float))); }
  ~Buffer() { cudaFree(data); }
  void set(const std::vector<float>& values) {
    check(cudaMemcpy(data, values.data(), size * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> values(size);
    check(cudaMemcpy(values.data(), data, size * sizeof(float), cudaMemcpyDeviceToHost));
    return values;
  }
};

void test_configuration_hold() {
  constexpr int rows = 243, knot_count = 32;
  Buffer start(7), goal(7), knots(knot_count * 6), q(rows * 6),
      qd(rows * 6), qdd(rows * 6), qddd(rows * 6);
  const std::vector<float> held{0, 0, .2F, 0, 0, 0, -.035F};
  start.set(held);
  for (int test = 0; test < 6; ++test) {
    auto target = held;
    target[6] = -.045499F;  // Gripper is not an optimized arm coordinate.
    if (test == 1) target[0] += 1.e-7F;  // Even a tiny requested move is preserved.
    goal.set(target);
    std::vector<float> positions(rows * 6), velocity(rows * 6, 0),
        acceleration(rows * 6, 0), jerk(rows * 6, 0);
    for (int i = 0; i < rows * 6; ++i) positions[i] = held[i % 6];
    const int index = 137 * 6 + 2;
    positions[index] += 1.e-7F;
    velocity[index] = 3.e-6F;
    acceleration[index] = 5.e-4F;
    if (test == 2) positions[index] += .01F;  // Real out-and-back motion.
    if (test == 3) velocity[index] = .02F;
    if (test == 4) acceleration[index] = .1F;
    if (test == 5) positions[index] = std::numeric_limits<float>::quiet_NaN();
    knots.set(std::vector<float>(knot_count * 6, 1.F));
    q.set(positions); qd.set(velocity); qdd.set(acceleration); qddd.set(jerk);
    robot_deploy::launch_preserve_configuration_hold(
        start.data, goal.data, knots.data, knot_count, q.data, qd.data,
        qdd.data, qddd.data, rows, nullptr);
    auto result = q.get();
    if (test == 0) {
      for (int i = 0; i < rows * 6; ++i) {
        if (result[i] != held[i % 6]) throw std::runtime_error("hold position changed");
      }
      for (const auto& derivative : {qd.get(), qdd.get(), qddd.get()}) {
        for (float value : derivative) {
          if (value != 0) throw std::runtime_error("hold derivative is not zero");
        }
      }
      auto k = knots.get();
      for (int i = 0; i < knot_count * 6; ++i) {
        if (k[i] != held[i % 6]) throw std::runtime_error("hold seed is inconsistent");
      }
    } else {
      for (int i = 0; i < rows * 6; ++i) {
        if (result[i] != positions[i] && !(std::isnan(result[i]) && std::isnan(positions[i])))
          throw std::runtime_error("non-hold trajectory modified");
      }
      if (qd.get() != velocity || qdd.get() != acceleration ||
          knots.get() != std::vector<float>(knot_count * 6, 1.F))
        throw std::runtime_error("non-hold derivatives or seed modified");
    }
  }
  std::cout << "PASS GPU exact hold; real motion and invalid output preserved\n";
}

int main() {
  try {
    test_configuration_hold();
    constexpr int capacity = 100;
    Buffer robot(16), positions(capacity * 3), quaternions(capacity * 4);
    robot.set({0,-1,0,.2F, 1,0,0,-.3F, 0,0,1,.4F, 0,0,0,1});
    for (int count : {1, 17, 99, 100}) {
      Buffer goals(count * 16);
      std::vector<float> values(count * 16, 0.0F);
      for (int i = 0; i < count; ++i) {
        for (int j = 0; j < 4; ++j) values[i * 16 + j * 5] = 1.0F;
        values[i * 16 + 3] = i * .01F;
      }
      goals.set(values);
      robot_deploy::launch_pack_pose_goals(goals.data, robot.data, count, capacity,
                                           positions.data, quaternions.data, nullptr);
      const auto p = positions.get(), q = quaternions.get();
      for (int i = 0; i < capacity; ++i) {
        if (std::abs(p[3*i] - .2F) > 1e-6F ||
            std::abs(p[3*i+1] - ((i % count) * .01F - .3F)) > 1e-6F ||
            std::abs(p[3*i+2] - .4F) > 1e-6F) {
          throw std::runtime_error("padded grasp did not map back to original goal index");
        }
        if (std::abs(q[4*i] - std::sqrt(.5F)) > 1e-6F ||
            std::abs(q[4*i+1]) > 1e-6F || std::abs(q[4*i+2]) > 1e-6F ||
            std::abs(q[4*i+3] - std::sqrt(.5F)) > 1e-6F) {
          throw std::runtime_error("padded grasp quaternion is not normalized robot-frame wxyz");
        }
      }
    }
    std::cout << "PASS GPU grasp goal padding and frame transform\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
