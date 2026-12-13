// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "mapping_kernels.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace robot_deploy {
namespace {

constexpr int kThreads = 256;
constexpr int kInstanceSlotCount = 256;
constexpr int kSemanticClasses = 4;

__device__ float clamp_probability(float value) {
  return fminf(1.0F, fmaxf(0.0F, value));
}

__device__ std::uint8_t to_u8(float value) {
  return static_cast<std::uint8_t>(
      fminf(255.0F, fmaxf(0.0F, nearbyintf(value))));
}

__global__ void pack_mapping_frame_kernel(
    const std::uint8_t* composite_rgb, const float* composite_depth,
    MappingSegmentationInput segmentation, int camera_count, int height,
    int width, std::uint8_t* rgb_batch, float* depth_batch,
    __half* semantic_probabilities, std::uint8_t* instance_slots,
    const std::uint8_t* detection_slots) {
  const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pixels_per_camera = height * width;
  const int total = camera_count * pixels_per_camera;
  if (output_index >= total) return;

  const int camera = output_index / pixels_per_camera;
  const int local = output_index - camera * pixels_per_camera;
  const int y = local / width;
  const int x = local - y * width;
  const int composite_width = camera_count * width;
  const int composite_index = y * composite_width + camera * width + x;
  depth_batch[output_index] = composite_depth[composite_index];
  rgb_batch[output_index * 3 + 0] = composite_rgb[composite_index * 3 + 0];
  rgb_batch[output_index * 3 + 1] = composite_rgb[composite_index * 3 + 1];
  rgb_batch[output_index * 3 + 2] = composite_rgb[composite_index * 3 + 2];

  const float px = (static_cast<float>(camera * width + x) + 0.5F) /
                   static_cast<float>(composite_width);
  const float py = (static_cast<float>(y) + 0.5F) /
                   static_cast<float>(height);
  float object_probability = 0.0F;
  constexpr float reserved_probability = 0.0F;
  float best_instance_probability = 0.0F;
  std::uint8_t best_instance_slot = 0;
  const int detections_per_camera =
      segmentation.detection_capacity / camera_count;
  const int detection_begin = camera * detections_per_camera;
  const int detection_end = detection_begin + detections_per_camera;
  for (int slot = detection_begin; slot < detection_end; ++slot) {
    if (segmentation.valid[slot] == 0) continue;
    if (segmentation.attached_detection_flags != nullptr &&
        segmentation.attached_detection_flags[slot] != 0) {
      continue;
    }
    const int class_id = segmentation.class_ids[slot];
    if (class_id != 0) continue;
    const float score = segmentation.scores[slot];
    const float threshold = segmentation.object_score_threshold;
    if (score < threshold) continue;
    const float* box = segmentation.boxes_xyxy + slot * 4;
    if (px < box[0] || px > box[2] || py < box[1] || py > box[3]) continue;
    const float box_width = fmaxf(box[2] - box[0], 1.0e-6F);
    const float box_height = fmaxf(box[3] - box[1], 1.0e-6F);
    const float u = clamp_probability((px - box[0]) / box_width);
    const float v = clamp_probability((py - box[1]) / box_height);
    const int roi_x = min(segmentation.roi_size - 1,
                          static_cast<int>(u * segmentation.roi_size));
    const int roi_y = min(segmentation.roi_size - 1,
                          static_cast<int>(v * segmentation.roi_size));
    const float mask = segmentation.roi_probabilities[
        (slot * segmentation.roi_size + roi_y) * segmentation.roi_size + roi_x];
    // Score gates the detection above; mask probability supplies pixel evidence.
    const float probability = clamp_probability(mask);
    object_probability = fmaxf(object_probability, probability);
    if (mask >= 0.5F && probability > best_instance_probability && detection_slots[slot] != 0) {
      best_instance_probability = probability;
      best_instance_slot = detection_slots[slot];
    }


  }

  float robot_probability =
      segmentation.robot_score[0] >= segmentation.robot_score_threshold
          ? clamp_probability(segmentation.robot_probability[composite_index])
          : 0.0F;

  const bool attached = segmentation.held_payload_mask != nullptr &&
      segmentation.held_payload_mask[output_index] != 0;
  const bool robot_geometry = segmentation.robot_geometry_mask != nullptr &&
      segmentation.robot_geometry_mask[composite_index] != 0;
  if (attached || robot_geometry) {
    // Keep ordinary robot depth labeled robot; attached surfaces move with FK.
    if (attached) depth_batch[output_index] = 0.0F;
    __half* output = semantic_probabilities + output_index * 4;
    output[0] = __float2half(0.0F);
    output[1] = __float2half(1.0F);
    output[2] = __float2half(0.0F);
    output[3] = __float2half(0.0F);
    instance_slots[output_index] = 0;
    return;
  }
  float environment_probability =
      fmaxf(0.0F, 1.0F - fmaxf(robot_probability,
                               fmaxf(object_probability, reserved_probability)));
  float sum = environment_probability + robot_probability +
              object_probability + reserved_probability;
  if (sum < 1.0e-6F) {
    environment_probability = 1.0F;
    sum = 1.0F;
  }
  const float inverse_sum = 1.0F / sum;
  __half* output = semantic_probabilities + output_index * 4;
  output[0] = __float2half(environment_probability * inverse_sum);
  output[1] = __float2half(robot_probability * inverse_sum);
  output[2] = __float2half(object_probability * inverse_sum);
  output[3] = __float2half(reserved_probability * inverse_sum);
  const bool selected_semantic_wins = best_instance_slot != 0 &&
      object_probability > environment_probability && object_probability > robot_probability;
  instance_slots[output_index] =
      selected_semantic_wins ? best_instance_slot : 0;
}

__global__ void update_instance_registry_kernel(
    MappingSegmentationInput segmentation, int frame_index,
    std::int32_t* slot_track_ids, std::int32_t* slot_last_seen,
    std::uint8_t* detection_slots, std::uint8_t* recycled_slots, int protected_slot) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int detection = 0; detection < segmentation.detection_capacity;
       ++detection) {
    detection_slots[detection] = 0;
    if (segmentation.valid[detection] == 0) continue;
    if (segmentation.attached_detection_flags != nullptr &&
        segmentation.attached_detection_flags[detection] != 0) {
      continue;
    }
    const int track_id = segmentation.track_ids[detection];
    if (track_id < 0) continue;
    int assigned_slot = 0;
    for (int slot = 1; slot < kInstanceSlotCount; ++slot) {
      if (slot_track_ids[slot] == track_id) {
        assigned_slot = slot;
        break;
      }
    }
    if (assigned_slot == 0) {
      for (int slot = 1; slot < kInstanceSlotCount; ++slot) {
        if (slot_track_ids[slot] < 0) {
          assigned_slot = slot;
          break;
        }
      }
    }
    if (assigned_slot == 0) {
      int oldest_frame = frame_index;
      for (int slot = 1; slot < kInstanceSlotCount; ++slot) {
        if (slot == protected_slot) continue;
        bool visible_this_frame = false;
        for (int candidate = 0;
             candidate < segmentation.detection_capacity; ++candidate) {
          if (segmentation.valid[candidate] != 0 &&
              segmentation.track_ids[candidate] == slot_track_ids[slot]) {
            visible_this_frame = true;
            break;
          }
        }
        if (!visible_this_frame && slot_last_seen[slot] < oldest_frame) {
          oldest_frame = slot_last_seen[slot];
          assigned_slot = slot;
        }
      }
      if (assigned_slot == 0) continue;
      recycled_slots[assigned_slot] = 1;
    }
    slot_track_ids[assigned_slot] = track_id;
    slot_last_seen[assigned_slot] = frame_index;
    detection_slots[detection] = static_cast<std::uint8_t>(assigned_slot);
  }
}

__global__ void clear_recycled_instance_cells_kernel(
    SceneFieldsMapperDeviceView mapper, const std::uint8_t* recycled_slots) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int num_allocated =
      *reinterpret_cast<const std::int32_t*>(mapper.num_allocated);
  const int count = num_allocated * mapper.instance_grid_voxels;
  if (index >= count) return;
  auto* state = reinterpret_cast<std::uint16_t*>(mapper.block_instance_state);
  const std::uint8_t slot = static_cast<std::uint8_t>(state[index] & 0xffU);
  if (slot != 0 && recycled_slots[slot] != 0) state[index] = 0;
}

__device__ int local_voxel_index(const float* center, int block_index,
                                 SceneFieldsMapperDeviceView mapper) {
  const auto* block_coords =
      reinterpret_cast<const std::int32_t*>(mapper.block_coords);
  const int blocks_x = (mapper.grid_shape[2] + mapper.block_size - 1) /
                       mapper.block_size;
  const int blocks_y = (mapper.grid_shape[1] + mapper.block_size - 1) /
                       mapper.block_size;
  const int blocks_z = (mapper.grid_shape[0] + mapper.block_size - 1) /
                       mapper.block_size;
  const int bx = block_coords[block_index * 3 + 0] + blocks_x / 2;
  const int by = block_coords[block_index * 3 + 1] + blocks_y / 2;
  const int bz = block_coords[block_index * 3 + 2] + blocks_z / 2;
  const int gx = static_cast<int>(floorf(
      (center[0] - mapper.origin[0]) / mapper.voxel_size +
      0.5F * mapper.grid_shape[2]));
  const int gy = static_cast<int>(floorf(
      (center[1] - mapper.origin[1]) / mapper.voxel_size +
      0.5F * mapper.grid_shape[1]));
  const int gz = static_cast<int>(floorf(
      (center[2] - mapper.origin[2]) / mapper.voxel_size +
      0.5F * mapper.grid_shape[0]));
  const int lx = max(0, min(mapper.block_size - 1, gx - bx * mapper.block_size));
  const int ly = max(0, min(mapper.block_size - 1, gy - by * mapper.block_size));
  const int lz = max(0, min(mapper.block_size - 1, gz - bz * mapper.block_size));
  return lz * mapper.block_size * mapper.block_size + ly * mapper.block_size + lx;
}

__device__ void heat_color(float probability, std::uint8_t* color) {
  const float p = clamp_probability(probability);
  color[0] = to_u8(255.0F * p);
  color[1] = to_u8(255.0F * (1.0F - fabsf(2.0F * p - 1.0F)));
  color[2] = to_u8(255.0F * (1.0F - p));
  color[3] = 255;
}

__device__ void instance_color(std::int32_t track_id,
                               std::uint8_t* color) {
  // Match the RGB masks, detection boxes, and point-cloud instance colors.
  const std::uint32_t hash = std::uint32_t(track_id) * 1664525U + 1013904223U;
  for (int channel = 0; channel < 3; ++channel)
    color[channel] = std::uint8_t(63.75F + .75F * float((hash >> (8 * channel)) & 255U));
  color[3] = 255;
}

__global__ void pack_mapping_voxels_kernel(
    const float* centers, const std::int32_t* pool_indices, int count,
    SceneFieldsMapperDeviceView mapper, const std::int32_t* instance_track_ids,
    int display_mode, int probability_class,
    float* voxels, std::uint8_t* rgba, __half* semantic_output,
    std::uint8_t* instance_output) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float* center = centers + index * 3;
  voxels[index * 4 + 0] = center[0];
  voxels[index * 4 + 1] = center[1];
  voxels[index * 4 + 2] = center[2];
  voxels[index * 4 + 3] = mapper.voxel_size;

  const int block_index = pool_indices[index];
  const int local = local_voxel_index(center, block_index, mapper);
  const int local_x = local % mapper.block_size;
  const int local_y = (local / mapper.block_size) % mapper.block_size;
  const int local_z = local / (mapper.block_size * mapper.block_size);
  const int instance_x =
      min(mapper.instance_grid_size - 1,
          local_x * mapper.instance_grid_size / mapper.block_size);
  const int instance_y =
      min(mapper.instance_grid_size - 1,
          local_y * mapper.instance_grid_size / mapper.block_size);
  const int instance_z =
      min(mapper.instance_grid_size - 1,
          local_z * mapper.instance_grid_size / mapper.block_size);
  const int instance_node =
      instance_z * mapper.instance_grid_size * mapper.instance_grid_size +
      instance_y * mapper.instance_grid_size + instance_x;
  const auto* instance_state =
      reinterpret_cast<const std::uint16_t*>(mapper.block_instance_state);
  const std::uint8_t instance_slot = static_cast<std::uint8_t>(
      instance_state[block_index * mapper.instance_grid_voxels + instance_node] &
      0xffU);
  instance_output[index] = instance_slot;
  const auto* feature = reinterpret_cast<const __half*>(mapper.block_features);
  const auto* weight =
      reinterpret_cast<const __half*>(mapper.block_feature_weight);
  float probabilities[4]{1.0F, 0.0F, 0.0F, 0.0F};
  if (mapper.feature_dim >= 4 &&
      mapper.feature_block_grid_size == mapper.block_size) {
    const int node = block_index * mapper.feature_grid_voxels + local;
    const float w = __half2float(weight[node]);
    if (w > 1.0e-5F) {
      float sum = 0.0F;
      for (int channel = 0; channel < 4; ++channel) {
        probabilities[channel] = fmaxf(
            0.0F, __half2float(feature[node * mapper.feature_dim + channel]) / w);
        sum += probabilities[channel];
      }
      if (sum > 1.0e-5F) {
        for (float& probability : probabilities) probability /= sum;
      }
    }
  }
  for (int channel = 0; channel < 4; ++channel) {
    semantic_output[index * 4 + channel] =
        __float2half(probabilities[channel]);
  }

  std::uint8_t* color = rgba + index * 4;
  int label = 0;
  for (int channel = 1; channel < 4; ++channel)
    if (probabilities[channel] > probabilities[label]) label = channel;
  if (label == 1) {
    // Hide robot cells in the display only. Degenerate cubes cannot occlude
    // the URDF or the picking buffer; mapping semantics and ownership stay intact.
    voxels[index * 4 + 3] = 0.0F;
    color[0] = color[1] = color[2] = color[3] = 0;
    return;
  }
  if (display_mode == 5) {
    if (label == 2 && instance_slot != 0) {
      instance_color(instance_track_ids[instance_slot], color);
      return;
    }
  }
  if (display_mode == 0 || display_mode == 5) {
    const auto* rgb = reinterpret_cast<const __half*>(mapper.block_grid_rgb);
    const int node = block_index * mapper.color_grid_voxels + local;
    const float w = __half2float(rgb[node * 4 + 3]);
    if (w > 1.0e-5F) {
      color[0] = to_u8(255.0F * __half2float(rgb[node * 4 + 0]) / w);
      color[1] = to_u8(255.0F * __half2float(rgb[node * 4 + 1]) / w);
      color[2] = to_u8(255.0F * __half2float(rgb[node * 4 + 2]) / w);
    } else {
      color[0] = color[1] = color[2] = 128;
    }
    color[3] = 255;
    return;
  }
  if (display_mode == 2) {
    heat_color(probabilities[max(0, min(3, probability_class))], color);
    return;
  }
  if (display_mode == 3) {
    float entropy = 0.0F;
    for (float probability : probabilities) {
      if (probability > 1.0e-6F) entropy -= probability * logf(probability);
    }
    heat_color(entropy / logf(4.0F), color);
    return;
  }
  if (display_mode == 4) {
    if (instance_slot == 0) {
      color[0] = 96;
      color[1] = 100;
      color[2] = 108;
      color[3] = 255;
      return;
    }
    instance_color(instance_track_ids[instance_slot], color);
    return;
  }
  constexpr std::uint8_t palette[4][3] = {
      {145, 150, 158}, {239, 68, 68}, {168, 85, 247}, {118, 185, 0}};
  const float confidence = probabilities[label];
  for (int channel = 0; channel < 3; ++channel) {
    color[channel] = to_u8(128.0F * (1.0F - confidence) +
                           palette[label][channel] * confidence);
  }
  color[3] = 255;
}

__device__ bool instance_foreground_semantic(const __half* probabilities) {
  const float background = fmaxf(
      __half2float(probabilities[0]), __half2float(probabilities[1]));
  const float instance = fmaxf(
      __half2float(probabilities[2]), __half2float(probabilities[3]));
  return instance > background;
}

__device__ bool object_dominant_semantic(const __half* probabilities) {
  const float object = __half2float(probabilities[2]);
  return object > __half2float(probabilities[0]) &&
         object > __half2float(probabilities[1]) &&
         object > __half2float(probabilities[3]);
}

__global__ void find_nearest_object_voxel_kernel(
    const float* voxels, const std::uint8_t* instance_slots,
    const __half* semantic_probabilities, float3 world_position, int count,
    float maximum_distance_squared, std::uint64_t* nearest_candidate) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count || instance_slots[index] == 0 ||
      !object_dominant_semantic(
          semantic_probabilities + index * kSemanticClasses)) {
    return;
  }
  const float dx = voxels[index * 4 + 0] - world_position.x;
  const float dy = voxels[index * 4 + 1] - world_position.y;
  const float dz = voxels[index * 4 + 2] - world_position.z;
  const float distance_squared = dx * dx + dy * dy + dz * dz;
  if (!isfinite(distance_squared) || distance_squared > maximum_distance_squared) {
    return;
  }
  const std::uint64_t candidate =
      (static_cast<std::uint64_t>(__float_as_uint(distance_squared)) << 32U) |
      static_cast<std::uint32_t>(index);
  atomicMin(reinterpret_cast<unsigned long long*>(nearest_candidate),
            static_cast<unsigned long long>(candidate));
}

__global__ void count_selected_instance_voxels_kernel(
    const std::uint8_t* instance_slots,
    const __half* semantic_probabilities,
    const std::int32_t* slot_track_ids,
    const std::uint64_t* nearest_candidate, int count,
    std::int32_t* total_count, std::int32_t* foreground_count,
    float* semantic_sums,
    std::uint8_t* selected_slot, std::int32_t* selected_track_id) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const std::uint32_t selected_index =
      static_cast<std::uint32_t>(*nearest_candidate);
  const std::uint8_t slot =
      selected_index < static_cast<std::uint32_t>(count)
          ? instance_slots[selected_index]
          : 0;
  if (index == 0) {
    *selected_slot = slot;
    *selected_track_id = slot == 0 ? -1 : slot_track_ids[slot];
  }
  if (slot != 0 && instance_slots[index] == slot) {
    atomicAdd(total_count, 1);
    const __half* probabilities =
        semantic_probabilities + index * kSemanticClasses;
    if (!instance_foreground_semantic(probabilities)) return;
    atomicAdd(foreground_count, 1);
#pragma unroll
    for (int semantic_class = 0; semantic_class < kSemanticClasses;
         ++semantic_class) {
      atomicAdd(
          semantic_sums + semantic_class,
          __half2float(probabilities[semantic_class]));
    }
  }
}

__global__ void pack_esdf_slice_kernel(
    SceneFieldsMapperDeviceView mapper, int axis, int slice_index,
    float distance_range, float* voxels, std::uint8_t* rgba, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  int coordinate[3]{};
  if (axis == 0) {
    coordinate[0] = slice_index;
    coordinate[1] = index / mapper.esdf_shape[2];
    coordinate[2] = index % mapper.esdf_shape[2];
  } else if (axis == 1) {
    coordinate[0] = index / mapper.esdf_shape[2];
    coordinate[1] = slice_index;
    coordinate[2] = index % mapper.esdf_shape[2];
  } else {
    coordinate[0] = index / mapper.esdf_shape[1];
    coordinate[1] = index % mapper.esdf_shape[1];
    coordinate[2] = slice_index;
  }
  const int flat = (coordinate[0] * mapper.esdf_shape[1] + coordinate[1]) *
                   mapper.esdf_shape[2] + coordinate[2];
  const auto* esdf = reinterpret_cast<const __half*>(mapper.esdf_dist_field);
  const float distance = __half2float(esdf[flat]);
  for (int dimension = 0; dimension < 3; ++dimension) {
    voxels[index * 4 + dimension] =
        mapper.origin[dimension] +
        (static_cast<float>(coordinate[dimension]) + 0.5F -
         0.5F * mapper.esdf_shape[dimension]) * mapper.esdf_voxel_size;
  }
  const bool visible = isfinite(distance) && fabsf(distance) <= distance_range;
  // Clip the saturated far field instead of drawing it as an opaque plane.
  // The remaining band makes the signed-distance gradient around geometry
  // visible and preserves the full unclipped grid for planning.
  voxels[index * 4 + 3] = visible ? mapper.esdf_voxel_size * 0.94F : 0.0F;
  std::uint8_t* color = rgba + index * 4;
  if (!visible) {
    color[0] = color[1] = color[2] = color[3] = 0;
    return;
  }
  const float normalized = fminf(1.0F, fabsf(distance) /
                                       fmaxf(distance_range, 1.0e-4F));
  if (distance < 0.0F) {
    color[0] = 239;
    color[1] = to_u8(204.0F * (1.0F - normalized) + 68.0F * normalized);
    color[2] = to_u8(21.0F * (1.0F - normalized) + 68.0F * normalized);
  } else {
    color[0] = to_u8(250.0F * (1.0F - normalized) + 59.0F * normalized);
    color[1] = to_u8(204.0F * (1.0F - normalized) + 130.0F * normalized);
    color[2] = to_u8(21.0F * (1.0F - normalized) + 246.0F * normalized);
  }
  color[3] = 255;
}

}  // namespace

void launch_update_instance_registry(
    MappingSegmentationInput segmentation, int frame_index,
    std::int32_t* slot_track_ids, std::int32_t* slot_last_seen,
    std::uint8_t* detection_slots, std::uint8_t* recycled_slots,
    SceneFieldsMapperDeviceView mapper, cudaStream_t stream, int protected_slot) {
  cudaMemsetAsync(recycled_slots, 0, kInstanceSlotCount, stream);
  update_instance_registry_kernel<<<1, 1, 0, stream>>>(
      segmentation, frame_index, slot_track_ids, slot_last_seen,
      detection_slots, recycled_slots, protected_slot);
  const int maximum_cells = mapper.max_blocks * mapper.instance_grid_voxels;
  clear_recycled_instance_cells_kernel<<<
      (maximum_cells + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      mapper, recycled_slots);
}

void launch_pack_mapping_frame(
    const std::uint8_t* composite_rgb, const float* composite_depth,
    MappingSegmentationInput segmentation, int camera_count, int height,
    int width, std::uint8_t* rgb_batch, float* depth_batch,
    void* semantic_probabilities_fp16, std::uint8_t* instance_slots,
    const std::uint8_t* detection_slots, cudaStream_t stream) {
  const int count = camera_count * height * width;
  pack_mapping_frame_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                               stream>>>(
      composite_rgb, composite_depth, segmentation, camera_count, height, width,
      rgb_batch, depth_batch, static_cast<__half*>(semantic_probabilities_fp16),
      instance_slots, detection_slots);
}

void launch_pack_mapping_voxels(
    const float* centers, const std::int32_t* pool_indices, int count,
    SceneFieldsMapperDeviceView mapper, const std::int32_t* instance_track_ids,
    int display_mode, int probability_class,
    float* voxels, std::uint8_t* rgba, void* semantic_probabilities_fp16,
    std::uint8_t* instance_slots, cudaStream_t stream) {
  pack_mapping_voxels_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                                stream>>>(
      centers, pool_indices, count, mapper, instance_track_ids, display_mode, probability_class,
      voxels, rgba, static_cast<__half*>(semantic_probabilities_fp16),
      instance_slots);
}

void launch_find_nearest_object_voxel(
    const float* voxels, const std::uint8_t* instance_slots,
    const void* semantic_probabilities_fp16, float3 world_position, int count,
    float maximum_distance, std::uint64_t* nearest_candidate,
    cudaStream_t stream) {
  if (count <= 0) return;
  find_nearest_object_voxel_kernel<<<
      (count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      voxels, instance_slots,
      static_cast<const __half*>(semantic_probabilities_fp16), world_position,
      count, maximum_distance * maximum_distance, nearest_candidate);
}

void launch_count_selected_instance_voxels(
    const std::uint8_t* instance_slots,
    const void* semantic_probabilities_fp16,
    const std::int32_t* slot_track_ids,
    const std::uint64_t* nearest_candidate, int count,
    std::int32_t* total_count, std::int32_t* foreground_count,
    float* semantic_sums,
    std::uint8_t* selected_slot, std::int32_t* selected_track_id,
    cudaStream_t stream) {
  count_selected_instance_voxels_kernel<<<
      (count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      instance_slots,
      static_cast<const __half*>(semantic_probabilities_fp16), slot_track_ids,
      nearest_candidate, count, total_count, foreground_count, semantic_sums,
      selected_slot, selected_track_id);
}

__global__ void grasp_preview_kernel(const float* plan, float* preview, int steps,
                                     float open_position, float closed_position) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 4 * steps * 7) return;
  const int joint = i % 7, row = i / 7, phase = row / steps;
  const int local = row % steps;
  // Hold the insertion endpoint throughout closing; only the finger joint moves.
  const int source = phase < 2 ? row : (phase == 2 ? 2 * steps - 1 : 2 * steps + local);
  if (joint != 6) preview[i] = plan[source * 7 + joint];
  else if (phase < 2) preview[i] = open_position;
  else if (phase == 2) preview[i] = open_position +
      (closed_position - open_position) * static_cast<float>(local) / (steps - 1);
  else preview[i] = closed_position;
}

__global__ void task_preview_kernel(const float* plan, const float* current, float* preview, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * 7) preview[i] = i % 7 == 6 ? current[6] : plan[i];
}

void launch_task_preview(const float* plan, const float* current, float* preview, int rows, cudaStream_t stream) {
  task_preview_kernel<<<(rows * 7 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(plan, current, preview, rows);
}

void launch_grasp_preview(const float* plan, float* preview, int steps,
                          float open_position, float closed_position,
                          cudaStream_t stream) {
  grasp_preview_kernel<<<(4 * steps * 7 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      plan, preview, steps, open_position, closed_position);
}

int esdf_slice_voxel_count(const SceneFieldsMapperDeviceView& mapper, int axis) {
  if (axis == 0) return mapper.esdf_shape[1] * mapper.esdf_shape[2];
  if (axis == 1) return mapper.esdf_shape[0] * mapper.esdf_shape[2];
  return mapper.esdf_shape[0] * mapper.esdf_shape[1];
}

void launch_pack_esdf_slice(SceneFieldsMapperDeviceView mapper, int axis,
                            int slice_index, float distance_range,
                            float* voxels, std::uint8_t* rgba,
                            cudaStream_t stream) {
  const int count = esdf_slice_voxel_count(mapper, axis);
  pack_esdf_slice_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                           stream>>>(mapper, axis, slice_index, distance_range,
                                    voxels, rgba, count);
}

}  // namespace robot_deploy
