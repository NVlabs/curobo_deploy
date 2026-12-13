// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "attachment_kernels.h"

#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace robot_deploy {
namespace {

constexpr int kThreads = 256;

__device__ float atomic_min_float(float* address, float value) {
  auto* integer = reinterpret_cast<int*>(address);
  int old = *integer;
  while (value < __int_as_float(old)) {
    const int assumed = old;
    old = atomicCAS(integer, assumed, __float_as_int(value));
    if (old == assumed) break;
  }
  return __int_as_float(old);
}

__device__ float atomic_max_float(float* address, float value) {
  auto* integer = reinterpret_cast<int*>(address);
  int old = *integer;
  while (value > __int_as_float(old)) {
    const int assumed = old;
    old = atomicCAS(integer, assumed, __float_as_int(value));
    if (old == assumed) break;
  }
  return __int_as_float(old);
}

__device__ void rotate_wxyz(const float* quaternion, const float* point,
                            float* output) {
  const float w = quaternion[0];
  const float x = quaternion[1];
  const float y = quaternion[2];
  const float z = quaternion[3];
  const float tx = 2.0F * (y * point[2] - z * point[1]);
  const float ty = 2.0F * (z * point[0] - x * point[2]);
  const float tz = 2.0F * (x * point[1] - y * point[0]);
  output[0] = point[0] + w * tx + (y * tz - z * ty);
  output[1] = point[1] + w * ty + (z * tx - x * tz);
  output[2] = point[2] + w * tz + (x * ty - y * tx);
}

__device__ void transform_point(const float* transform, const float* point,
                                float* output) {
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    output[row] = transform[row * 4 + 3];
#pragma unroll
    for (int inner = 0; inner < 3; ++inner) {
      output[row] = fmaf(transform[row * 4 + inner], point[inner], output[row]);
    }
  }
}

__global__ void compose_transform_kernel(const float* left,
                                         const float* right, float* output) {
  const int index = threadIdx.x;
  if (index >= 16) return;
  const int row = index / 4;
  const int column = index % 4;
  float value = 0.0F;
#pragma unroll
  for (int inner = 0; inner < 4; ++inner) {
    value = fmaf(left[row * 4 + inner], right[inner * 4 + column], value);
  }
  output[index] = value;
}

__global__ void task_bounds_init(float* bounds) {
  const int slot = threadIdx.x;
  for (int i=0;i<6;++i) bounds[slot*8+i] = i<3 ? FLT_MAX : -FLT_MAX;
  bounds[slot*8+6] = bounds[slot*8+7] = 0;
}

__global__ void task_bounds_kernel(const float* depth, const __half* semantics,
    const std::uint8_t* instances, const float* intrinsics, const float* positions,
    const float* quaternions, int cameras, int height, int width, float* bounds) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cameras*height*width || instances[index]==0) return;
  const int camera=index/(height*width), local=index%(height*width);
  const float z=depth[index];
  if (!isfinite(z) || z<=0) return;
  const float* k=intrinsics+camera*9;
  float point[3]{(local%width-k[2])*z/k[0], (local/width-k[5])*z/k[4], z}, world[3];
  rotate_wxyz(quaternions+camera*4,point,world);
  float* box=bounds+instances[index]*8;
  for(int a=0;a<3;++a) {
    world[a]+=positions[camera*3+a];
    atomic_min_float(box+a,world[a]); atomic_max_float(box+3+a,world[a]);
  }
  const int cls = 6;
  atomicAdd(box+cls,1.0F);
}



__global__ void initialize_aabb_kernel(float* aabb) {
  if (threadIdx.x != 0) return;
  aabb[0] = FLT_MAX;
  aabb[1] = FLT_MAX;
  aabb[2] = FLT_MAX;
  aabb[3] = -FLT_MAX;
  aabb[4] = -FLT_MAX;
  aabb[5] = -FLT_MAX;
}

__global__ void world_to_tool_points_kernel(
    const float* world_points, int point_count, const float* world_from_tool,
    float* tool_points, float* aabb) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= point_count) return;
  const float* world = world_points + index * 3;
  const float delta[3]{world[0] - world_from_tool[3],
                       world[1] - world_from_tool[7],
                       world[2] - world_from_tool[11]};
  float* local = tool_points + index * 3;
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    local[axis] = world_from_tool[axis] * delta[0] +
                  world_from_tool[4 + axis] * delta[1] +
                  world_from_tool[8 + axis] * delta[2];
    atomic_min_float(aabb + axis, local[axis]);
    atomic_max_float(aabb + 3 + axis, local[axis]);
  }
}

__global__ void attachment_voxel_rotation_kernel(const float* transform,
    const float* quaternion, float* rotation) {
  const int index = threadIdx.x;
  if (index >= 9) return;
  const int row = index / 3, column = index % 3;
  if (!quaternion) {
    rotation[index] = transform[column * 4 + row];
    return;
  }
  float basis[3]{0, 0, 0}, rotated[3];
  basis[row] = 1.F;
  rotate_wxyz(quaternion, basis, rotated);
  rotation[index] = transform[column * 4] * rotated[0] +
      transform[column * 4 + 1] * rotated[1] + transform[column * 4 + 2] * rotated[2];
}


__global__ void flag_attached_detections_kernel(
    MappingSegmentationInput segmentation, const std::uint8_t* payload_mask,
    int camera_count, int height, int width, std::uint8_t* flags,
    std::int32_t* attached_count) {
  const int detection = blockIdx.x;
  if (detection >= segmentation.detection_capacity) return;
  if (segmentation.valid[detection] == 0 ||
      segmentation.class_ids[detection] != 0 ||
      segmentation.scores[detection] < segmentation.object_score_threshold) {
    return;
  }
  const int detections_per_camera =
      segmentation.detection_capacity / camera_count;
  const int camera = detection / detections_per_camera;
  const int composite_width = camera_count * width;
  const float* box = segmentation.boxes_xyxy + detection * 4;
  const int x_begin = max(0, min(width, static_cast<int>(floorf(
      box[0] * composite_width - camera * width))));
  const int x_end = max(0, min(width, static_cast<int>(ceilf(
      box[2] * composite_width - camera * width))));
  const int y_begin = max(0, min(height,
      static_cast<int>(floorf(box[1] * height))));
  const int y_end = max(0, min(height,
      static_cast<int>(ceilf(box[3] * height))));
  if (x_begin >= x_end || y_begin >= y_end) return;
  int local_overlap = 0;
  int local_payload = 0;
  const int box_width = max(x_end - x_begin, 1);
  const int box_height = max(y_end - y_begin, 1);
  const int pixels = box_width * box_height;
  for (int index = threadIdx.x; index < pixels; index += blockDim.x) {
    const int x = x_begin + index % box_width;
    const int y = y_begin + index / box_width;
    const int mask_index = (camera * height + y) * width + x;
    if (payload_mask[mask_index] == 0) continue;
    ++local_payload;
    const float u = static_cast<float>(x - x_begin) / box_width;
    const float v = static_cast<float>(y - y_begin) / box_height;
    const int roi_x = min(segmentation.roi_size - 1,
                          static_cast<int>(u * segmentation.roi_size));
    const int roi_y = min(segmentation.roi_size - 1,
                          static_cast<int>(v * segmentation.roi_size));
    const float probability = segmentation.roi_probabilities[
        (detection * segmentation.roi_size + roi_y) * segmentation.roi_size +
        roi_x];
    if (probability >= 0.5F) ++local_overlap;
  }
  __shared__ int overlap[kThreads];
  __shared__ int payload[kThreads];
  overlap[threadIdx.x] = local_overlap;
  payload[threadIdx.x] = local_payload;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      overlap[threadIdx.x] += overlap[threadIdx.x + stride];
      payload[threadIdx.x] += payload[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && overlap[0] >= 8 &&
      overlap[0] * 4 >= max(payload[0], 1)) {
    flags[detection] = 1;
    atomicAdd(attached_count, 1);
  }
}

__global__ void pack_attachment_voxels_kernel(
    const float* tool_points, int point_count,
    const float* robot_from_tool_position,
    const float* robot_from_tool_quaternion, const float* world_from_robot,
    float voxel_size, int output_offset, float* voxels, std::uint8_t* rgba,
    __half* semantics, std::uint8_t* instances) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= point_count) return;
  float robot_point[3];
  rotate_wxyz(robot_from_tool_quaternion, tool_points + index * 3, robot_point);
#pragma unroll
  for (int axis = 0; axis < 3; ++axis) {
    robot_point[axis] += robot_from_tool_position[axis];
  }
  float world_point[3];
  transform_point(world_from_robot, robot_point, world_point);
  const int output = output_offset + index;
  voxels[output * 4 + 0] = world_point[0];
  voxels[output * 4 + 1] = world_point[1];
  voxels[output * 4 + 2] = world_point[2];
  voxels[output * 4 + 3] = voxel_size;
  rgba[output * 4 + 0] = 239;
  rgba[output * 4 + 1] = 68;
  rgba[output * 4 + 2] = 68;
  rgba[output * 4 + 3] = 255;
  semantics[output * 4 + 0] = __float2half(0.0F);
  semantics[output * 4 + 1] = __float2half(1.0F);
  semantics[output * 4 + 2] = __float2half(0.0F);
  semantics[output * 4 + 3] = __float2half(0.0F);
  instances[output] = 0;
}

__global__ void robot_base_cuboid_mask_kernel(const float* t, const float* k,
    const float* enabled, int height, int width, float* probability,
    float* logits, std::uint8_t* geometry_mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= height*width || *enabled < .5F) return;
  const float ray[3]{(i%width-k[2])/k[0], (i/width-k[3])/k[1], 1.F};
  const float minimum[3]{-.10F, -.15F, 0.F};
  const float maximum[3]{ .10F,  .15F, .18F};
  float near = 0.F, far = 1.e30F;
  for (int axis=0; axis<3; ++axis) {
    // Invert rigid camera_from_robot: origin=-R^T t, direction=R^T ray.
    const float origin = -(t[axis]*t[3]+t[4+axis]*t[7]+t[8+axis]*t[11]);
    const float direction = t[axis]*ray[0]+t[4+axis]*ray[1]+t[8+axis]*ray[2];
    if (fabsf(direction) < 1.e-8F) {
      if (origin < minimum[axis] || origin > maximum[axis]) return;
    } else {
      const float a=(minimum[axis]-origin)/direction;
      const float b=(maximum[axis]-origin)/direction;
      near=fmaxf(near,fminf(a,b)); far=fminf(far,fmaxf(a,b));
      if (far < near) return;
    }
  }
  if (far <= 0.F) return;
  probability[i]=1.F;
  logits[i]=20.F;
  geometry_mask[i]=1;
}

__global__ void depth_sphere_mask_kernel(const float* spheres, int sphere_count,
    const float* camera_from_frame, const float* intrinsics, int stride,
    const float* depth, int cameras, int height, int width, float padding,
    const float* enabled, std::uint8_t* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cameras * height * width) return;
  mask[i] = 0;
  if (enabled && *enabled < .5F) return;
  const int camera = i / (height * width);
  const int y = (i / width) % height, x = i % width;
  const float z = depth[y * cameras * width + camera * width + x];
  if (!(z > 0.F) || !isfinite(z)) return;
  const float* k = intrinsics + camera * stride;
  const float fx = k[0], fy = k[stride == 9 ? 4 : 1];
  const float cx = k[2], cy = k[stride == 9 ? 5 : 3];
  const float* t = camera_from_frame + camera * 16;
  const float delta[3]{(x-cx)*z/fx-t[3], (y-cy)*z/fy-t[7], z-t[11]};
  float p[3];
  for (int a=0; a<3; ++a)
    p[a] = t[a]*delta[0] + t[4+a]*delta[1] + t[8+a]*delta[2];
  for (int s=0; s<sphere_count; ++s) {
    const float* sphere = spheres+s*4;
    if (!(sphere[3]>0.F)) continue;
    const float dx=p[0]-sphere[0], dy=p[1]-sphere[1], dz=p[2]-sphere[2];
    const float radius=sphere[3]+padding;
    if (dx*dx+dy*dy+dz*dz <= radius*radius) { mask[i]=1; return; }
  }
}

__global__ void attachment_camera_transforms_kernel(const float* camera_from_world,
    const float* world_from_robot, const float* position, const float* quaternion,
    int cameras, float* output) {
  const int camera = threadIdx.x;
  if (camera >= cameras) return;
  float origin_world[3], origin_camera[3];
  transform_point(world_from_robot, position, origin_world);
  transform_point(camera_from_world+camera*16, origin_world, origin_camera);
  float* t = output+camera*16;
  for (int axis=0; axis<3; ++axis) {
    float basis[3]{0,0,0}, robot[3], world[3]; basis[axis]=1;
    rotate_wxyz(quaternion, basis, robot);
    for (int r=0;r<3;++r)
      world[r]=world_from_robot[r*4]*robot[0]+world_from_robot[r*4+1]*robot[1]+world_from_robot[r*4+2]*robot[2];
    const float* c=camera_from_world+camera*16;
    for (int r=0;r<3;++r)
      t[r*4+axis]=c[r*4]*world[0]+c[r*4+1]*world[1]+c[r*4+2]*world[2];
  }
  for (int r=0;r<3;++r) { t[r*4+3]=origin_camera[r]; t[12+r]=0; }
  t[15]=1;
}

__global__ void attachment_tip_seeds(const float* tips, const int* links,
    const float* positions, const float* rotations, const float* tool_position,
    const float* tool_quaternion, float* points, float* seed_bounds, int* count) {
  const float inverse[4]{tool_quaternion[0], -tool_quaternion[1],
                         -tool_quaternion[2], -tool_quaternion[3]};
  for (int i = 0; i < 2; ++i) {
    float robot[3];
    rotate_wxyz(rotations + links[i]*4, tips + i*3, robot);
    for (int a = 0; a < 3; ++a) robot[a] += positions[links[i]*3+a] - tool_position[a];
    rotate_wxyz(inverse, robot, points + i*3);
  }
  for (int a = 0; a < 3; ++a) {
    seed_bounds[a] = fminf(points[a], points[3+a]);
    seed_bounds[3+a] = fmaxf(points[a], points[3+a]);
  }
  *count = 2;  // Seeds only; excluded from accepted counts and fitted bounds.
}

__global__ void gather_attachment_neighbors(const float* voxels,
    const __half* semantics, int voxel_count, const float* tool_position,
    const float* tool_quaternion, const float* world_from_robot,
    const float* seed_bounds, int seed_count, float radius, int capacity,
    float* points, float* bounds, int* count, std::uint8_t* selected,
    float maximum_expansion) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= voxel_count || selected[i]) return;
  int label = 0;
  for (int c = 1; c < 4; ++c)
    if (__half2float(semantics[i * 4 + c]) >
        __half2float(semantics[i * 4 + label])) label = c;
  if (label != 0 && label != 2) return;  // Environment or object; never robot or reserved semantics.
  const float delta[3]{voxels[i*4]-world_from_robot[3],
                      voxels[i*4+1]-world_from_robot[7],
                      voxels[i*4+2]-world_from_robot[11]};
  float robot[3];
  for (int axis=0; axis<3; ++axis)
    robot[axis] = world_from_robot[axis]*delta[0] +
                  world_from_robot[4+axis]*delta[1] +
                  world_from_robot[8+axis]*delta[2] - tool_position[axis];
  const float inverse[4]{tool_quaternion[0], -tool_quaternion[1],
                         -tool_quaternion[2], -tool_quaternion[3]};
  float local[3]; rotate_wxyz(inverse, robot, local);
  for (int axis=0; axis<3; ++axis)
    if (!isfinite(local[axis]) || local[axis] < seed_bounds[axis]-maximum_expansion ||
        local[axis] > seed_bounds[axis+3]+maximum_expansion) return;
  bool near = false;
  for (int j=0; j<seed_count; ++j) {
    const float x=local[0]-points[j*3], y=local[1]-points[j*3+1],
                z=local[2]-points[j*3+2];
    if (x*x+y*y+z*z <= radius*radius) { near=true; break; }
  }
  if (!near) return;
  selected[i] = 1;
  const int slot=atomicAdd(count,1);
  for (int axis=0; axis<3; ++axis) {
    if (slot<capacity) points[slot*3+axis]=local[axis];
    // Preserve complete diagnostic bounds; Cluster rejects a point-capacity overflow.
    atomic_min_float(bounds+axis, local[axis]);
    atomic_max_float(bounds+3+axis, local[axis]);
  }
}

}  // namespace

void launch_robot_base_cuboid_mask(const float* transform, const float* intrinsics,
    const float* enabled, int height, int width, float* probability, float* logits,
    std::uint8_t* geometry_mask, cudaStream_t stream) {
  robot_base_cuboid_mask_kernel<<<(height*width+255)/256,256,0,stream>>>(
      transform,intrinsics,enabled,height,width,probability,logits,geometry_mask);
}

void launch_depth_sphere_mask(const float* spheres, int sphere_count,
    const float* camera_from_frame, const float* intrinsics, int stride,
    const float* depth, int cameras, int height, int width, float padding,
    const float* enabled, std::uint8_t* mask, cudaStream_t stream) {
  depth_sphere_mask_kernel<<<(cameras*height*width+255)/256,256,0,stream>>>(
      spheres,sphere_count,camera_from_frame,intrinsics,stride,depth,cameras,
      height,width,padding,enabled,mask);
}

void launch_attachment_camera_transforms(const float* camera_from_world,
    const float* world_from_robot, const float* position, const float* quaternion,
    int cameras, float* output, cudaStream_t stream) {
  attachment_camera_transforms_kernel<<<1,32,0,stream>>>(camera_from_world,
      world_from_robot,position,quaternion,cameras,output);
}

void launch_gather_attachment_neighbors(const float* voxels, const void* semantics,
    int voxel_count, const float* tool_position, const float* tool_quaternion,
    const float* world_from_robot, const float* seed_bounds, int seed_count,
    float radius, int capacity, float* points, float* bounds, int* count,
    std::uint8_t* selected, float maximum_expansion,
    cudaStream_t stream) {
  if (voxel_count <= 0) return;
  gather_attachment_neighbors<<<(voxel_count+255)/256,256,0,stream>>>(voxels,
      static_cast<const __half*>(semantics), voxel_count, tool_position,
      tool_quaternion, world_from_robot, seed_bounds, seed_count, radius,
      capacity, points, bounds, count, selected, maximum_expansion);
}

void launch_attachment_tip_seeds(const float* tips, const int* tip_links,
    const float* positions, const float* rotations, const float* tool_position,
    const float* tool_quaternion, float* points, float* seed_bounds, float* bounds,
    int* count, cudaStream_t stream) {
  initialize_aabb_kernel<<<1,1,0,stream>>>(bounds);
  attachment_tip_seeds<<<1,1,0,stream>>>(tips, tip_links, positions, rotations,
      tool_position, tool_quaternion, points, seed_bounds, count);
}

void launch_task_bounds(const float* depth, const void* semantics,
    const std::uint8_t* instances, const float* intrinsics, const float* positions,
    const float* quaternions, int cameras, int height, int width, float* bounds, cudaStream_t stream) {
  task_bounds_init<<<1,256,0,stream>>>(bounds);
  task_bounds_kernel<<<(cameras*height*width+255)/256,256,0,stream>>>(depth,
      static_cast<const __half*>(semantics),instances,intrinsics,positions,quaternions,
      cameras,height,width,bounds);
}



void launch_compose_attachment_transform(
    const float* world_from_source, const float* source_from_tool,
    float* world_from_tool, cudaStream_t stream) {
  compose_transform_kernel<<<1, 16, 0, stream>>>(
      world_from_source, source_from_tool, world_from_tool);
}

void launch_prepare_attachment_points(
    const float* world_points, int point_count, const float* world_from_tool,
    float* tool_points, float* tool_aabb, cudaStream_t stream) {
  initialize_aabb_kernel<<<1, 1, 0, stream>>>(tool_aabb);
  world_to_tool_points_kernel<<<(point_count + kThreads - 1) / kThreads,
                                kThreads, 0, stream>>>(
      world_points, point_count, world_from_tool, tool_points, tool_aabb);
}

void launch_attachment_voxel_rotation(const float* transform, const float* quaternion,
    float* rotation, cudaStream_t stream) {
  attachment_voxel_rotation_kernel<<<1, 32, 0, stream>>>(transform, quaternion, rotation);
}


void launch_flag_attached_detections(
    MappingSegmentationInput segmentation, const std::uint8_t* held_payload_mask,
    int camera_count, int height, int width, std::uint8_t* detection_flags,
    std::int32_t* attached_detection_count, cudaStream_t stream) {
  flag_attached_detections_kernel<<<segmentation.detection_capacity, kThreads,
                                    0, stream>>>(
      segmentation, held_payload_mask, camera_count, height, width,
      detection_flags, attached_detection_count);
}

void launch_pack_attachment_voxels(
    const float* tool_points, int point_count,
    const float* robot_from_tool_position,
    const float* robot_from_tool_quaternion,
    const float* world_from_robot, float voxel_size, int output_offset,
    float* voxels, std::uint8_t* rgba, void* semantic_probabilities_fp16,
    std::uint8_t* instance_slots, cudaStream_t stream) {
  pack_attachment_voxels_kernel<<<(point_count + kThreads - 1) / kThreads,
                                   kThreads, 0, stream>>>(
      tool_points, point_count, robot_from_tool_position,
      robot_from_tool_quaternion, world_from_robot, voxel_size, output_offset,
      voxels, rgba, static_cast<__half*>(semantic_probabilities_fp16),
      instance_slots);
}

}  // namespace robot_deploy
