// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Hardware-independent synthetic CUDA checks; no cameras or robot connection.
#include <neural_perception/postprocess.h>
#include "mapping_kernels.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool ok) { if (!ok) throw std::runtime_error("mask postprocess assertion failed"); }
template<class T> T* alloc(int n) { T* p; check(cudaMallocManaged(&p,n*sizeof(T))); std::fill(p,p+n,T{}); return p; }

int main() {
  constexpr int h=7,w=9,n=h*w;
  auto p=alloc<float>(n), logits=alloc<float>(n), scratch=alloc<float>(n);
  auto radius=alloc<int>(1);
  cudaStream_t stream; check(cudaStreamCreate(&stream));
  cudaGraph_t graph; cudaGraphExec_t exec;
  check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
  robot_deploy::launch_dilate_robot_mask(p,logits,scratch,radius,h,w,stream);
  check(cudaStreamEndCapture(stream,&graph));
  check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  for (int r: {0,1,2,16,0}) {
    std::fill(p,p+n,0.0F); std::fill(logits,logits+n,-20.0F); p[0]=.8F; *radius=r;
    check(cudaGraphLaunch(exec,stream)); check(cudaStreamSynchronize(stream));
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
      const float expected=(x<=r && y<=r) ? .8F : 0.0F;
      require(std::abs(p[y*w+x]-expected)<1e-6F);
      if(r && expected) require(std::abs(1/(1+std::exp(-logits[y*w+x]))-expected)<1e-6F);
    }
  }
  check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
  auto rgb=alloc<std::uint8_t>(n*3), rgb_out=alloc<std::uint8_t>(n*3);
  auto depth=alloc<float>(n), depth_out=alloc<float>(n), boxes=alloc<float>(4);
  auto score=alloc<float>(1), mask=alloc<float>(1), robot_score=alloc<float>(1), robot_prob=alloc<float>(n);
  auto valid=alloc<std::int32_t>(1), cls=alloc<std::int32_t>(1);
  auto slots=alloc<std::uint8_t>(1), instances=alloc<std::uint8_t>(n);
  auto semantic=alloc<__half>(n*4);
  boxes[2]=boxes[3]=1; *valid=1; *slots=1; *mask=.8F; *score=.3F;
  robot_deploy::MappingSegmentationInput in{};
  in.boxes_xyxy=boxes; in.scores=score; in.valid=valid; in.class_ids=cls;
  in.roi_probabilities=mask; in.robot_score=robot_score; in.robot_probability=robot_prob;
  in.detection_capacity=1; in.roi_size=1; in.object_score_threshold=.3F; in.robot_score_threshold=.2F;
  for(int variant=0;variant<3;++variant) {
    *score=variant==1 ? .29F : .3F; *robot_score=variant==2 ? .9F : 0;
    std::fill(robot_prob,robot_prob+n,variant==2 ? .99F : 0);
    robot_deploy::launch_pack_mapping_frame(rgb,depth,in,1,h,w,rgb_out,depth_out,semantic,instances,slots,stream);
    check(cudaStreamSynchronize(stream));
    require(instances[0]==(variant==0 ? 1 : 0));
    if(variant==0) require(std::abs(__half2float(semantic[2])-.8F)<.001F);
  }
  // The query is a fixed world point, never an index into a previous frame.
  auto voxels=alloc<float>(12);
  auto candidate=alloc<std::uint64_t>(1);
  const float3 hit=make_float3(.2F,-.4F,.1F);
  for(int order=0;order<2;++order) {
    std::fill(instances,instances+3,0);
    std::fill(semantic,semantic+12,__float2half(0));
    for(int i=0;i<3;++i) { voxels[4*i]=2; voxels[4*i+1]=2; voxels[4*i+2]=2; }
    const int object=order==0 ? 0 : 2;
    instances[object]=7; semantic[4*object+2]=__float2half(.9F);
    voxels[4*object]=.22F; voxels[4*object+1]=-.4F; voxels[4*object+2]=.1F;
    for(float radius_m: {.1F,.01F}) {
      *candidate=~std::uint64_t{0};
      robot_deploy::launch_find_nearest_object_voxel(voxels,instances,semantic,hit,3,radius_m,candidate,stream);
      check(cudaStreamSynchronize(stream));
      if(radius_m==.1F) require(static_cast<std::uint32_t>(*candidate)==object);
      else require(*candidate==~std::uint64_t{0});
    }
  }
  constexpr int steps=4;
  auto plan=alloc<float>(3*steps*7), preview=alloc<float>(4*steps*7);
  for(int i=0;i<3*steps*7;++i) plan[i]=i*.01F;
  robot_deploy::launch_grasp_preview(plan,preview,steps,-.035F,0.F,stream);
  check(cudaStreamSynchronize(stream));
  for(int row=0;row<4*steps;++row) {
    const int phase=row/steps, local=row%steps;
    const int source=phase<2 ? row : (phase==2 ? 2*steps-1 : 2*steps+local);
    for(int j=0;j<6;++j) require(preview[row*7+j]==plan[source*7+j]);
    const float expected=phase<2 ? -.035F : (phase==2 ? -.035F+.035F*local/(steps-1) : 0.F);
    require(std::abs(preview[row*7+6]-expected)<1e-7F);
  }
  for(int i=0;i<3*steps*7;++i) require(plan[i]==i*.01F); // never alter execution plan
  // Planning now samples TSDF zero crossings through the SceneFields mapper
  // API. The removed display-voxel packing path is no longer exercised here.
  for(void* ptr: std::initializer_list<void*>{plan,preview,voxels,candidate,p,logits,scratch,radius,rgb,rgb_out,depth,depth_out,boxes,score,mask,robot_score,robot_prob,valid,cls,slots,instances,semantic})
    check(cudaFree(ptr));
  check(cudaStreamDestroy(stream));
  std::cout<<"PASS: dilation; semantics; world-space selection; open/insert/close/retract preview and execution immutability\n";
}
