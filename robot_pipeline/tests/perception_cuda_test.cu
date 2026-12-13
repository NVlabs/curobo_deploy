// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <neural_perception/postprocess.h>
#include "attachment_kernels.h"
#include <cuda_fp16.h>
#include <neural_perception/runtime.h>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace rd = robot_deploy;
namespace np = neural_perception::runtime;
void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void expect(bool value, const char* label) {
  if (!value) throw std::runtime_error(label);
}
template <typename T> struct Buffer {
  T* p;
  int n;
  explicit Buffer(int count, T value = T{}) : n(count) {
    check(cudaMalloc(&p, n * sizeof(T)));
    std::vector<T> host(n, value);
    check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Buffer() { cudaFree(p); }
  std::vector<T> get() {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
  void set(const std::vector<T>& host) {
    expect(host.size() == n, "test input shape");
    check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
};

void test_pack(int batch) {
  constexpr int k = np::kDetectionCapacity, objects = np::kObjectCapacity;
  constexpr int r = np::kMaskRoiSize, source = np::kObjectMaskRoiSize;
  Buffer<float> boxes(batch*objects*4), crops(batch*objects*4);
  Buffer<float> raw(batch*objects*source*source, 2.0F);
  std::vector<float> geometry(batch*objects*4);
  for (int i=0; i<batch*objects; ++i) {
    geometry[i*4]=-0.1F; geometry[i*4+1]=.2F;
    geometry[i*4+2]=.8F; geometry[i*4+3]=1.2F;
  }
  boxes.set(geometry); crops.set(geometry);
  Buffer<float> out_box(batch*k*4), out_crop(batch*k*4), scores(batch*k, .6F);
  Buffer<int> valid(batch*k, 1), classes(batch*k);
  Buffer<float> logits(batch*k*r*r), probabilities(batch*k*r*r);
  Buffer<float> regions(batch * rd::kRegionRowSize);
  // The full adapter must be CUDA-graph safe.
  cudaStream_t stream; check(cudaStreamCreate(&stream));
  cudaGraph_t graph; cudaGraphExec_t executable;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  rd::launch_pack_object_detections(boxes.p, crops.p, raw.p, out_box.p, out_crop.p, scores.p,
      valid.p, classes.p, logits.p, probabilities.p, batch, stream, regions.p);
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  check(cudaGraphLaunch(executable, stream)); check(cudaStreamSynchronize(stream));
  auto output=logits.get(), output_crops=out_crop.get();
  auto class_ids=classes.get();
  for (int b=0;b<batch;++b) {
    for(int i=0;i<objects*r*r;++i)
      expect(std::abs(output[b*k*r*r+i]-2.0F)<1e-5F, "object upsample");
    expect(output_crops[b*k*4]==-.1F, "unclipped crop");
  }
  std::vector<float> region_rows(batch * rd::kRegionRowSize, 0);
  // A valid box may have an expanded segmentation crop outside its polygon.
  // Updating region storage must also clip the captured graph's mask output.
  const float object_region[] = {1, 4, 0,0, 1,0, 1,1, 0,1};
  std::copy(std::begin(object_region), std::end(object_region), region_rows.begin());
  regions.set(region_rows);
  check(cudaGraphLaunch(executable, stream)); check(cudaStreamSynchronize(stream));
  auto probability = probabilities.get();
  expect(probability[0] == 0.F, "expanded crop left edge outside object polygon is zero");
  expect(probability[(r-1)*r+r/2] == 0.F, "expanded crop bottom outside object polygon is zero");
  expect(probability[(r/2)*r+r/2] > .8F, "mask sampling inside object polygon preserved");
  expect(out_crop.get()[0] == -.1F, "region clipping does not shift crop geometry");
  if (batch == 2) expect(probability[k*r*r] > .8F, "each camera uses its own object polygon");
  check(cudaGraphExecDestroy(executable)); check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
}

void test_center_selection() {
  constexpr int h=480,w=848;
  const int n=rd::detection_candidate_count(h,w), scratch=rd::detection_selection_scratch_count(h,w);
  Buffer<float> quality(n, -100.F), boxes(n*4);
  std::vector<float> q(n,-100.F), b(n*4,0.F);
  // An odd-numbered anchor and the final P4 center catch old two-class indexing.
  q[301]=5; q[n-1]=4;
  b[301*4]=.1F; b[301*4+1]=.1F; b[301*4+2]=.3F; b[301*4+3]=.3F;
  b[(n-1)*4]=.7F; b[(n-1)*4+1]=.7F; b[(n-1)*4+2]=.9F; b[(n-1)*4+3]=.9F;
  quality.set(q); boxes.set(b);
  Buffer<float> candidate(n), top(scratch), selected(24*4), scores(24);
  Buffer<int> indices(scratch), valid(24), classes(24);
  rd::launch_select_object_detections(quality.p, boxes.p, candidate.p, top.p,
      indices.p, selected.p, scores.p, valid.p, classes.p, h,w,24,.05F,nullptr,nullptr);
  check(cudaDeviceSynchronize());
  auto v=valid.get(), c=classes.get(); auto out=selected.get();
  int count=0; for (int i=0;i<24;++i) { count+=v[i]; expect(c[i]==0,"one-class labels"); }
  expect(count==2 && out[0]==.1F && out[4]==.7F,"one-class anchor indexing");
}

void test_object_regions() {
  constexpr int h=480,w=848;
  const int n=rd::detection_candidate_count(h,w), scratch=rd::detection_selection_scratch_count(h,w);
  Buffer<float> quality(n, -100.0F), boxes(n*4), region(rd::kRegionRowSize);
  auto set_region = [&](float enabled, float lo, float hi) {
    std::vector<float> row(rd::kRegionRowSize, 0);
    const float rectangle[] = {enabled, 4, lo,lo, hi,lo, hi,hi, lo,hi};
    std::copy(std::begin(rectangle), std::end(rectangle), row.begin());
    region.set(row);
  };
  std::vector<float> q(n,-100.0F), b(n*4,0);
  // Neighbor with higher quality crosses the region; must not suppress the
  // valid candidate whose four corners lie exactly on the allowed boundary.
  q[0]=3; q[1]=5;
  b[0]=.2; b[1]=.2; b[2]=.8; b[3]=.8;
  b[4]=.1; b[5]=.1; b[6]=.9; b[7]=.9;
  quality.set(q); boxes.set(b); set_region(1,.2F,.8F);
  Buffer<float> candidate(n), top(scratch), selected(24*4), scores(24);
  Buffer<int> indices(scratch), valid(24), classes(24);
  cudaStream_t stream; check(cudaStreamCreate(&stream));
  cudaGraph_t graph; cudaGraphExec_t executable;
  check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  rd::launch_select_object_detections(quality.p, boxes.p, candidate.p, top.p,
      indices.p, selected.p, scores.p, valid.p, classes.p, h,w,24,.05F,stream,region.p);
  check(cudaStreamEndCapture(stream,&graph));
  check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
  auto run = [&] { check(cudaGraphLaunch(executable,stream)); check(cudaStreamSynchronize(stream)); };
  run();
  expect(valid.get()[0]==1 && selected.get()[0]==.2F,"boundary inclusive; rejected neighbor cannot suppress");
  set_region(1,.3F,.7F); run();
  for (int active:valid.get()) expect(active==0,"center inside but corners outside must reject");
  set_region(0,0,1); run();
  expect(valid.get()[0]==1 && selected.get()[0]==.1F,"disabled object region restores selection");
  check(cudaGraphExecDestroy(executable)); check(cudaGraphDestroy(graph)); check(cudaStreamDestroy(stream));
}

void test_overlapping_centers_keep_exact_top24() {
  constexpr int h = 64, w = 192;
  const int n = rd::detection_candidate_count(h, w);
  const int scratch = rd::detection_selection_scratch_count(h, w);
  Buffer<float> quality(n, -100.F), boxes(n * 4);
  std::vector<float> q(n, -100.F), b(n * 4, 0.F);
  // All winners are in one 256-element block and all boxes overlap. Keeping
  // only eight per block, or applying box suppression, would lose detections.
  for (int i = 0; i < 24; ++i) {
    const int index = i * 3;
    q[index] = 5.F;
    b[index * 4] = .1F + i * .001F;
    b[index * 4 + 1] = .1F;
    b[index * 4 + 2] = .9F;
    b[index * 4 + 3] = .9F;
  }
  quality.set(q); boxes.set(b);
  Buffer<float> candidate(n), top(scratch), selected(24 * 4), scores(24);
  Buffer<int> indices(scratch), valid(24), classes(24);
  rd::launch_select_object_detections(quality.p, boxes.p, candidate.p, top.p,
      indices.p, selected.p, scores.p, valid.p, classes.p, h, w, 24, .05F, nullptr, nullptr);
  check(cudaDeviceSynchronize());
  const auto active = valid.get(); const auto output = selected.get();
  for (int i = 0; i < 24; ++i) {
    expect(active[i] == 1, "all overlapping center detections retained");
    expect(output[i * 4] == b[i * 3 * 4], "equal scores use increasing center index");
  }
}

void test_rectification_validity() {
  Buffer<float> disparity(3, 5.F), left(6), right(6);
  left.set({1,1, -1,1, 1,1}); right.set({1,1, 1,1, 4,1});
  rd::launch_mask_invalid_rectification(disparity.p, left.p, right.p, 3, 4, 3, nullptr);
  auto values = disparity.get();
  expect(values[0] == 5.F && std::isnan(values[1]) && std::isnan(values[2]),
         "out-of-eye map pixels cannot produce depth");
  Buffer<std::uint8_t> raw(4*2*3*2, 128), rgb(3*3);
  Buffer<const std::uint8_t*> pointer(1); pointer.set({raw.p});
  Buffer<__half> l(9), r(9);
  rd::launch_rectify_yuyv_stereo(pointer.p, 4, 3, left.p, right.p, rgb.p, l.p, r.p, 1, 3, nullptr);
  auto a = l.get(), b = r.get();
  expect(__half2float(a[0]) > 0 && __half2float(a[1]) == 0,
         "left invalid coordinates render black");
  expect(__half2float(b[0]) > 0 && __half2float(b[2]) == 0,
         "right coordinates cannot sample another eye");
}

int main() {
  try {
    test_rectification_validity(); test_pack(1); test_pack(2); test_center_selection(); test_object_regions();
    test_overlapping_centers_keep_exact_top24();
    {
      Buffer<float> depth(512,1), intrinsics(18), positions(6), quaternions(8), bounds(256*8);
      intrinsics.set({10,0,8, 0,10,8, 0,0,1, 10,0,8, 0,10,8, 0,0,1});
      quaternions.set({1,0,0,0,1,0,0,0});
      Buffer<unsigned char> instances(512);
      std::vector<unsigned char> slots(512,1); for(int i=256;i<512;++i) slots[i]=2;
      instances.set(slots);
      Buffer<__half> semantics(512*4);
      std::vector<__half> probabilities(512*4,__float2half(0));
      for(int i=0;i<512;++i) probabilities[i*4+2]=__float2half(1);
      semantics.set(probabilities);
      rd::launch_task_bounds(depth.p,semantics.p,instances.p,intrinsics.p,positions.p,quaternions.p,2,16,16,bounds.p,nullptr);
      auto b=bounds.get();
      expect(b[8+6]==256 && b[16+6]==256,"object world bounds per camera");
      expect(std::abs(b[8]+.8F)<1e-5 && std::abs(b[11]-.7F)<1e-5,"backprojection bounds");
    }
    std::cout << "SceneFields perception CUDA adapter: PASS\n";
    return 0;
  } catch(const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
