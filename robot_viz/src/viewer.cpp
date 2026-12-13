// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "robot_render.hpp"
#include "viz/viewer.hpp"

#include "box_fitter.hpp"
#include "detection_scene.hpp"
#include "scored_instances.hpp"
#include "unproject.hpp"

#include <GL/glew.h>
#include <GL/freeglut.h>
#if defined(__linux__)
#include <GL/glx.h>
#undef None  // Xlib's macro conflicts with SelectionType::None.
#endif
#include <cuda_gl_interop.h>
#include <imgui.h>
#include <imgui_impl_glut.h>
#include <imgui_impl_opengl3.h>
#include <nvEncodeAPI.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace viz {

using detail::RobotGeometryView;
using detail::RobotStateView;
using detail::RobotTrajectoryView;
namespace {

constexpr std::uint32_t kKindShift = 28U;
constexpr std::uint32_t kIndexMask = (1U << kKindShift) - 1U;
constexpr std::size_t kMaxSelectableCount = kIndexMask - 1U;
constexpr std::uint32_t kAxisMarkerToken = 0xf0000001U;
constexpr std::uint32_t kPoseMarkerTokenBase = 0xf0000010U;
constexpr int kPoseMarkerHandleCount = 6;
constexpr float kPi = 3.14159265358979323846F;
constexpr float kUiScale = 1.25F;
constexpr float kSceneFontSize = 13.0F * kUiScale;
constexpr float kUiFontSize = kSceneFontSize * 1.20F;
constexpr float kUiSliderMinimumWidth = 110.0F;
constexpr float kUiSliderMaximumWidth = 220.0F;
constexpr std::array<float, 3> kDetectionBoxColor{0.72F, 0.28F, 1.00F};
constexpr const char* kUiFontPath =
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
constexpr const char* kUiHeadingFontPath =
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf";

void disable_display_vsync() {
#if defined(__linux__)
  Display* display = glXGetCurrentDisplay();
  const GLXDrawable drawable = glXGetCurrentDrawable();
  if (display == nullptr || drawable == 0) return;
  const char* extensions = glXQueryExtensionsString(display, DefaultScreen(display));
  const std::string supported = std::string(" ") + (extensions ? extensions : "") + " ";
  // Capture cadence belongs to the application, independently of the local
  // monitor's refresh/DPMS state. A powered-off monitor can swap at only 1 Hz.
  if (supported.find(" GLX_EXT_swap_control ") != std::string::npos) {
    using SwapInterval = void (*)(Display*, GLXDrawable, int);
    const auto set = reinterpret_cast<SwapInterval>(glutGetProcAddress("glXSwapIntervalEXT"));
    if (set != nullptr) { set(display, drawable, 0); return; }
  }
  if (supported.find(" GLX_MESA_swap_control ") != std::string::npos) {
    using SwapInterval = int (*)(unsigned int);
    const auto set = reinterpret_cast<SwapInterval>(glutGetProcAddress("glXSwapIntervalMESA"));
    if (set != nullptr) set(0);
  }
#endif
}

ImGuiKey imgui_key_for_ascii(std::uint8_t key) {
  if (key >= '0' && key <= '9') {
    return static_cast<ImGuiKey>(static_cast<int>(ImGuiKey_0) + key - '0');
  }
  const std::uint8_t lower =
      key >= 'A' && key <= 'Z' ? static_cast<std::uint8_t>(key - 'A' + 'a') : key;
  if (lower >= 'a' && lower <= 'z') {
    return static_cast<ImGuiKey>(static_cast<int>(ImGuiKey_A) + lower - 'a');
  }
  switch (key) {
    case 8: return ImGuiKey_Backspace;
    case 9: return ImGuiKey_Tab;
    case 13: return ImGuiKey_Enter;
    case 27: return ImGuiKey_Escape;
    case ' ': return ImGuiKey_Space;
    default: return ImGuiKey_None;
  }
}

static_assert(sizeof(SparseVoxel) == 4U * sizeof(float));
static_assert(sizeof(Box2D) == 4U * sizeof(float));
static_assert(sizeof(Box3D) == 10U * sizeof(float));

void cuda_check(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) {
    return;
  }
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(result);
  throw std::runtime_error(message.str());
}

void validate_count(std::size_t count, const char* name) {
  if (count > kMaxSelectableCount) {
    std::ostringstream message;
    message << name << " count " << count << " exceeds the 28-bit picking limit";
    throw std::invalid_argument(message.str());
  }
}

GLuint compile_shader(GLenum type, const char* source, const char* name) {
  const GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint ok = GL_FALSE;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (ok == GL_TRUE) {
    return shader;
  }

  GLint length = 0;
  glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
  std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
  glGetShaderInfoLog(shader, length, nullptr, log.data());
  glDeleteShader(shader);
  throw std::runtime_error(std::string("failed to compile ") + name + ": " + log);
}

GLuint make_program(const char* vertex_source, const char* fragment_source,
                    const char* name) {
  const GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source, name);
  const GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, fragment_source, name);
  const GLuint program = glCreateProgram();
  glAttachShader(program, vertex);
  glAttachShader(program, fragment);
  glLinkProgram(program);
  glDeleteShader(vertex);
  glDeleteShader(fragment);

  GLint ok = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &ok);
  if (ok == GL_TRUE) {
    return program;
  }

  GLint length = 0;
  glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
  std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
  glGetProgramInfoLog(program, length, nullptr, log.data());
  glDeleteProgram(program);
  throw std::runtime_error(std::string("failed to link ") + name + ": " + log);
}

struct Vec3 {
  float x;
  float y;
  float z;
};

Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator*(Vec3 value, float scale) {
  return {value.x * scale, value.y * scale, value.z * scale};
}
Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 normalize(Vec3 value) {
  const float length = std::sqrt(std::max(dot(value, value), 1.0e-20F));
  return {value.x / length, value.y / length, value.z / length};
}

struct Mat4 {
  std::array<float, 16> m{};
};

Mat4 multiply(const Mat4& a, const Mat4& b) {
  Mat4 result;
  for (int column = 0; column < 4; ++column) {
    for (int row = 0; row < 4; ++row) {
      float sum = 0.0F;
      for (int k = 0; k < 4; ++k) {
        sum += a.m[k * 4 + row] * b.m[column * 4 + k];
      }
      result.m[column * 4 + row] = sum;
    }
  }
  return result;
}

Mat4 perspective(float vertical_fov, float aspect, float near_plane, float far_plane) {
  Mat4 result;
  const float scale = 1.0F / std::tan(vertical_fov * 0.5F);
  result.m[0] = scale / aspect;
  result.m[5] = scale;
  result.m[10] = (far_plane + near_plane) / (near_plane - far_plane);
  result.m[11] = -1.0F;
  result.m[14] = (2.0F * far_plane * near_plane) / (near_plane - far_plane);
  return result;
}

Mat4 look_at(Vec3 eye, Vec3 center, Vec3 up) {
  const Vec3 forward = normalize(center - eye);
  const Vec3 side = normalize(cross(forward, up));
  const Vec3 camera_up = cross(side, forward);

  Mat4 result;
  result.m[0] = side.x;
  result.m[1] = camera_up.x;
  result.m[2] = -forward.x;
  result.m[4] = side.y;
  result.m[5] = camera_up.y;
  result.m[6] = -forward.y;
  result.m[8] = side.z;
  result.m[9] = camera_up.z;
  result.m[10] = -forward.z;
  result.m[12] = -dot(side, eye);
  result.m[13] = -dot(camera_up, eye);
  result.m[14] = dot(forward, eye);
  result.m[15] = 1.0F;
  return result;
}

// Retiring one GL resource must not synchronize unrelated planner streams:
// cudaDeviceSynchronize invalidates concurrent CUDA graph capture.
struct UploadCompletion {
  cudaEvent_t event = nullptr;

  void record(cudaStream_t stream) {
    if (event == nullptr) {
      cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                 "create interop upload event");
    }
    cuda_check(cudaEventRecord(event, stream), "record interop upload completion");
  }
  void wait() const {
    if (event != nullptr)
      cuda_check(cudaEventSynchronize(event), "wait for interop upload completion");
  }
  void destroy() noexcept {
    if (event != nullptr) {
      cudaEventSynchronize(event);
      cudaEventDestroy(event);
      event = nullptr;
    }
  }
};

struct InteropBuffer {
  GLuint gl = 0;
  cudaGraphicsResource_t cuda = nullptr;
  std::size_t capacity = 0;
  UploadCompletion upload_completion;

  void destroy() noexcept {
    upload_completion.destroy();
    if (cuda != nullptr) {
      cudaGraphicsUnregisterResource(cuda);
      cuda = nullptr;
    }
    if (gl != 0) {
      glDeleteBuffers(1, &gl);
      gl = 0;
    }
    capacity = 0;
  }

  void ensure(std::size_t required_bytes) {
    if (required_bytes <= capacity && gl != 0) {
      return;
    }
    if (cuda != nullptr) {
      upload_completion.wait();
    }
    destroy();

    capacity = std::max<std::size_t>(required_bytes, 256U);
    glGenBuffers(1, &gl);
    glBindBuffer(GL_ARRAY_BUFFER, gl);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(capacity), nullptr,
                 GL_STREAM_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    cuda_check(cudaGraphicsGLRegisterBuffer(
                   &cuda, gl, cudaGraphicsRegisterFlagsWriteDiscard),
               "cudaGraphicsGLRegisterBuffer");
  }

  void upload(const void* source, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) {
      return;
    }
    if (source == nullptr) {
      throw std::invalid_argument("non-empty CUDA buffer has a null pointer");
    }
    ensure(bytes);
    cuda_check(cudaGraphicsMapResources(1, &cuda, stream),
               "cudaGraphicsMapResources");
    void* destination = nullptr;
    std::size_t mapped_bytes = 0;
    try {
      cuda_check(cudaGraphicsResourceGetMappedPointer(
                     &destination, &mapped_bytes, cuda),
                 "cudaGraphicsResourceGetMappedPointer");
      if (mapped_bytes < bytes) {
        throw std::runtime_error("mapped OpenGL buffer is smaller than requested copy");
      }
      cuda_check(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice,
                                 stream),
                 "cudaMemcpyAsync device-to-device");
    } catch (...) {
      cudaGraphicsUnmapResources(1, &cuda, stream);
      throw;
    }
    cuda_check(cudaGraphicsUnmapResources(1, &cuda, stream),
               "cudaGraphicsUnmapResources");
    upload_completion.record(stream);
  }
};

struct InteropTexture {
  GLuint gl = 0;
  cudaGraphicsResource_t cuda = nullptr;
  int width = 0;
  int height = 0;
  GLenum internal_format = 0;
  GLenum upload_format = 0;
  GLenum upload_type = 0;
  std::size_t bytes_per_pixel = 0;
  UploadCompletion upload_completion;

  void destroy() noexcept {
    upload_completion.destroy();
    if (cuda != nullptr) {
      cudaGraphicsUnregisterResource(cuda);
      cuda = nullptr;
    }
    if (gl != 0) {
      glDeleteTextures(1, &gl);
      gl = 0;
    }
    width = 0;
    height = 0;
  }

  void ensure(int new_width, int new_height, GLenum new_internal_format,
              GLenum new_upload_format, GLenum new_upload_type,
              std::size_t new_bytes_per_pixel, bool linear_filter) {
    if (gl != 0 && width == new_width && height == new_height &&
        internal_format == new_internal_format) {
      return;
    }
    if (cuda != nullptr) {
      upload_completion.wait();
    }
    destroy();

    width = new_width;
    height = new_height;
    internal_format = new_internal_format;
    upload_format = new_upload_format;
    upload_type = new_upload_type;
    bytes_per_pixel = new_bytes_per_pixel;

    glGenTextures(1, &gl);
    glBindTexture(GL_TEXTURE_2D, gl);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    linear_filter ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                    linear_filter ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(internal_format), width,
                 height, 0, upload_format, upload_type, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    cuda_check(cudaGraphicsGLRegisterImage(
                   &cuda, gl, GL_TEXTURE_2D,
                   cudaGraphicsRegisterFlagsWriteDiscard),
               "cudaGraphicsGLRegisterImage");
  }

  void upload(const void* source, std::size_t pitch_bytes, cudaStream_t stream) {
    if (source == nullptr) {
      throw std::invalid_argument("CUDA image has a null pointer");
    }
    const std::size_t row_bytes = static_cast<std::size_t>(width) * bytes_per_pixel;
    if (pitch_bytes == 0) {
      pitch_bytes = row_bytes;
    }
    if (pitch_bytes < row_bytes) {
      throw std::invalid_argument("CUDA image pitch is smaller than a packed row");
    }

    cuda_check(cudaGraphicsMapResources(1, &cuda, stream),
               "cudaGraphicsMapResources(texture)");
    cudaArray_t destination = nullptr;
    try {
      cuda_check(cudaGraphicsSubResourceGetMappedArray(&destination, cuda, 0, 0),
                 "cudaGraphicsSubResourceGetMappedArray");
      cuda_check(cudaMemcpy2DToArrayAsync(
                     destination, 0, 0, source, pitch_bytes, row_bytes,
                     static_cast<std::size_t>(height), cudaMemcpyDeviceToDevice,
                     stream),
                 "cudaMemcpy2DToArrayAsync device-to-device");
    } catch (...) {
      cudaGraphicsUnmapResources(1, &cuda, stream);
      throw;
    }
    cuda_check(cudaGraphicsUnmapResources(1, &cuda, stream),
               "cudaGraphicsUnmapResources(texture)");
    upload_completion.record(stream);
  }
};

struct ImageRect {
  int x = 0;
  int y = 0;  // OpenGL bottom-origin coordinates
  int width = 0;
  int height = 0;
};

constexpr const char* kPointVertex = R"glsl(
#version 450 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec4 in_color;
uniform mat4 u_mvp;
uniform float u_point_size;
out vec4 vertex_color;
flat out uint vertex_id;
void main() {
  gl_Position = u_mvp * vec4(in_position, 1.0);
  gl_PointSize = u_point_size;
  vertex_color = in_color;
  vertex_id = (1u << 28u) | (uint(gl_VertexID) + 1u);
}
)glsl";

constexpr const char* kPointFragment = R"glsl(
#version 450 core
in vec4 vertex_color;
flat in uint vertex_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_selected;
uniform bool u_semantic_view;
vec3 semantic_color(uint key) {
  const vec3 object_colors[7] = vec3[7](
    vec3(0.549, 0.318, 0.949), vec3(0.659, 0.380, 1.000),
    vec3(0.722, 0.278, 1.000), vec3(0.820, 0.400, 0.961),
    vec3(0.639, 0.478, 0.922), vec3(0.522, 0.451, 0.980),
    vec3(0.749, 0.502, 0.922));
  if (key == 1u) return vec3(1.000, 0.275, 0.275);
  if (key >= 2u && key < 9u) return object_colors[key - 2u];
  return vec3(0.620, 0.635, 0.651);
}
void main() {
  vec2 d = gl_PointCoord - vec2(0.5);
  if (dot(d, d) > 0.25) discard;
  vec3 color = u_semantic_view
      ? semantic_color(uint(round(vertex_color.a * 255.0)))
      : vertex_color.rgb;
  if (vertex_id == u_selected) color = vec3(0.05, 0.85, 1.0);
  out_color = vec4(color, 1.0);
  out_id = vertex_id;
}
)glsl";

constexpr const char* kVoxelVertex = R"glsl(
#version 450 core
layout(location = 0) in vec4 in_center_size;
layout(location = 1) in vec4 in_color;
uniform mat4 u_mvp;
uniform uint u_selection_type;
flat out vec4 vertex_color;
flat out uint vertex_id;
const vec3 corners[8] = vec3[8](
  vec3(-1,-1,-1), vec3( 1,-1,-1), vec3( 1, 1,-1), vec3(-1, 1,-1),
  vec3(-1,-1, 1), vec3( 1,-1, 1), vec3( 1, 1, 1), vec3(-1, 1, 1));
const int indices[36] = int[36](
  0,2,1, 0,3,2, 4,5,6, 4,6,7,
  0,1,5, 0,5,4, 3,7,6, 3,6,2,
  0,4,7, 0,7,3, 1,2,6, 1,6,5);
void main() {
  vec3 p = in_center_size.xyz + corners[indices[gl_VertexID]] * in_center_size.w * 0.5;
  gl_Position = u_mvp * vec4(p, 1.0);
  vertex_color = in_color;
  vertex_id = u_selection_type != 0u
      ? ((u_selection_type << 28u) | (uint(gl_InstanceID) + 1u))
      : 0u;
}
)glsl";

constexpr const char* kBoxVertex = R"glsl(
#version 450 core
layout(location = 0) in vec3 in_center;
layout(location = 1) in vec3 in_half_extent;
layout(location = 2) in vec4 in_quaternion;
layout(location = 3) in vec4 in_color;
uniform mat4 u_mvp;
uniform bool u_wire;
flat out vec4 vertex_color;
flat out uint vertex_id;
const vec3 corners[8] = vec3[8](
  vec3(-1,-1,-1), vec3( 1,-1,-1), vec3( 1, 1,-1), vec3(-1, 1,-1),
  vec3(-1,-1, 1), vec3( 1,-1, 1), vec3( 1, 1, 1), vec3(-1, 1, 1));
const int triangles[36] = int[36](
  0,2,1, 0,3,2, 4,5,6, 4,6,7,
  0,1,5, 0,5,4, 3,7,6, 3,6,2,
  0,4,7, 0,7,3, 1,2,6, 1,6,5);
const int edges[24] = int[24](
  0,1, 1,2, 2,3, 3,0, 4,5, 5,6, 6,7, 7,4, 0,4, 1,5, 2,6, 3,7);
vec3 rotate_by_quaternion(vec4 q, vec3 v) {
  q = normalize(q);
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
void main() {
  int corner_index = u_wire ? edges[gl_VertexID] : triangles[gl_VertexID];
  vec3 local = corners[corner_index] * in_half_extent;
  vec3 p = in_center + rotate_by_quaternion(in_quaternion, local);
  gl_Position = u_mvp * vec4(p, 1.0);
  vertex_color = in_color;
  vertex_id = (3u << 28u) | (uint(gl_InstanceID) + 1u);
}
)glsl";

constexpr const char* kBoxFragment = R"glsl(
#version 450 core
flat in vec4 vertex_color;
flat in uint vertex_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_selected;
uniform float u_alpha;
uniform bool u_semantic_view;
vec3 semantic_color(uint key, vec3 fallback) {
  const vec3 object_colors[7] = vec3[7](
    vec3(0.549, 0.318, 0.949), vec3(0.659, 0.380, 1.000),
    vec3(0.722, 0.278, 1.000), vec3(0.820, 0.400, 0.961),
    vec3(0.639, 0.478, 0.922), vec3(0.522, 0.451, 0.980),
    vec3(0.749, 0.502, 0.922));
  if (key == 1u) return vec3(1.000, 0.275, 0.275);
  if (key >= 2u && key < 9u) return object_colors[key - 2u];
  return fallback;
}
void main() {
  vec3 color = u_semantic_view
      ? semantic_color(uint(round(vertex_color.a * 255.0)), vertex_color.rgb)
      : vertex_color.rgb;
  if (vertex_id == u_selected) color = vec3(0.05, 0.85, 1.0);
  out_color = vec4(color, u_alpha);
  out_id = vertex_id;
}
)glsl";

constexpr const char* kSolidFragment = R"glsl(
#version 450 core
flat in vec4 vertex_color;
flat in uint vertex_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform vec4 u_color;
uniform uint u_selected;
void main() {
  vec4 color = vertex_color.a >= 0.0 ? vertex_color : u_color;
  out_color = vertex_id == u_selected ? vec4(0.05, 0.85, 1.0, color.a) : color;
  out_id = vertex_id;
}
)glsl";

constexpr const char* kImageVertex = R"glsl(
#version 450 core
out vec2 uv;
const vec2 positions[4] = vec2[4](
  vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
const vec2 texcoords[4] = vec2[4](
  vec2(0,1), vec2(1,1), vec2(0,0), vec2(1,0));
void main() {
  gl_Position = vec4(positions[gl_VertexID], 0.0, 1.0);
  uv = texcoords[gl_VertexID];
}
)glsl";

constexpr const char* kImageFragment = R"glsl(
#version 450 core
in vec2 uv;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform sampler2D u_image;
uniform usampler2D u_mask;
uniform bool u_has_mask;
uniform uint u_selected;
uniform float u_mask_alpha;
uniform uint u_robot_mask_label;
uniform uint u_label_offset;
vec3 label_color(uint value) {
  uint h = value * 1664525u + 1013904223u;
  vec3 c = vec3(float(h & 255u), float((h >> 8u) & 255u),
                float((h >> 16u) & 255u)) / 255.0;
  return vec3(0.25) + 0.75 * c;
}
void main() {
  vec4 color = texture(u_image, uv);
  uint label = u_has_mask ? texture(u_mask, uv).r : 0u;
  uint token = label == 0u ? 0u : ((5u << 28u) | (label & 0x0fffffffu));
  if (label != 0u) {
    vec3 overlay = label == u_robot_mask_label ? vec3(255.0, 70.0, 70.0) / 255.0
        : (token == u_selected ? vec3(0.05, 0.85, 1.0)
                               : label_color(label - u_label_offset));
    color.rgb = mix(color.rgb, overlay, u_mask_alpha);
  }
  out_color = color;
  out_id = token;
}
)glsl";

constexpr const char* kBox2DVertex = R"glsl(
#version 450 core
layout(location = 0) in vec4 in_box;
layout(location = 1) in vec4 in_color;
uniform vec2 u_image_size;
flat out vec4 vertex_color;
flat out uint vertex_id;
const int edge_corners[8] = int[8](0,1, 1,2, 2,3, 3,0);
void main() {
  vec2 corners[4] = vec2[4](
    in_box.xy, vec2(in_box.z, in_box.y), in_box.zw, vec2(in_box.x, in_box.w));
  vec2 p = corners[edge_corners[gl_VertexID]];
  vec2 ndc = vec2(2.0 * p.x / u_image_size.x - 1.0,
                  1.0 - 2.0 * p.y / u_image_size.y);
  gl_Position = vec4(ndc, 0.0, 1.0);
  vertex_color = in_color;
  vertex_id = (4u << 28u) | (uint(gl_InstanceID) + 1u);
}
)glsl";

constexpr const char* kBox2DFragment = R"glsl(
#version 450 core
flat in vec4 vertex_color;
flat in uint vertex_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_selected;
uniform bool u_semantic_view;
uniform float u_line_alpha;
vec3 semantic_color(uint key, vec3 fallback) {
  const vec3 object_colors[7] = vec3[7](
    vec3(0.549, 0.318, 0.949), vec3(0.659, 0.380, 1.000),
    vec3(0.722, 0.278, 1.000), vec3(0.820, 0.400, 0.961),
    vec3(0.639, 0.478, 0.922), vec3(0.522, 0.451, 0.980),
    vec3(0.749, 0.502, 0.922));
  if (key >= 2u && key < 9u) return object_colors[key - 2u];
  return fallback;
}
void main() {
  if (vertex_color.a == 0.0) discard;
  vec3 color = u_semantic_view
      ? semantic_color(uint(round(vertex_color.a * 255.0)), vertex_color.rgb)
      : vertex_color.rgb;
  if (vertex_id == u_selected) color = vec3(0.05, 0.85, 1.0);
  out_color = vec4(color, u_line_alpha);
  out_id = vertex_id;
}
)glsl";

constexpr const char* kMeshVertex = R"glsl(
#version 450 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec4 in_transform_row_0;
layout(location = 2) in vec4 in_transform_row_1;
layout(location = 3) in vec4 in_transform_row_2;
layout(location = 4) in vec4 in_color;
uniform mat4 u_mvp;
out vec3 world_position;
out vec4 vertex_color;
flat out uint vertex_id;
void main() {
  vec4 local = vec4(in_position, 1.0);
  world_position = vec3(dot(in_transform_row_0, local),
                        dot(in_transform_row_1, local),
                        dot(in_transform_row_2, local));
  gl_Position = u_mvp * vec4(world_position, 1.0);
  vertex_color = in_color;
  vertex_id = (6u << 28u) | (uint(gl_InstanceID) + 1u);
}
)glsl";

constexpr const char* kMeshFragment = R"glsl(
#version 450 core
in vec3 world_position;
in vec4 vertex_color;
flat in uint vertex_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_selected;
void main() {
  vec3 normal = normalize(cross(dFdx(world_position), dFdy(world_position)));
  if (!gl_FrontFacing) normal = -normal;
  float key = max(dot(normal, normalize(vec3(0.45, -0.55, 1.0))), 0.0);
  float fill = max(dot(normal, normalize(vec3(-0.65, 0.25, 0.45))), 0.0);
  float sky = 0.5 + 0.5 * normal.z;
  float lighting = clamp(0.28 + 0.52 * key + 0.16 * fill + 0.12 * sky,
                         0.32, 1.08);
  vec4 base = vertex_id == u_selected ? vec4(0.05, 0.85, 1.0, 1.0) : vertex_color;
  out_color = vec4(base.rgb * lighting, base.a);
  out_id = vertex_id;
}
)glsl";

constexpr const char* kSphereVertex = R"glsl(
#version 430 core
layout(std430, binding=0) readonly buffer Spheres { vec4 spheres[]; };
uniform mat4 u_mvp;
uniform mat4 u_world;
out vec3 world_normal;
void main() {
  vec4 s = spheres[gl_InstanceID];
  // A closed 16-by-32 latitude/longitude mesh, six vertices per cell.
  const ivec2 corners[6] = ivec2[6](
      ivec2(0,0), ivec2(0,1), ivec2(1,1),
      ivec2(0,0), ivec2(1,1), ivec2(1,0));
  int cell = gl_VertexID / 6;
  ivec2 corner = corners[gl_VertexID % 6];
  float longitude = float(cell % 32 + corner.x) * 6.28318530718 / 32.0;
  float latitude = float(cell / 32 + corner.y) * 3.14159265359 / 16.0;
  vec3 n = vec3(sin(latitude) * cos(longitude),
                sin(latitude) * sin(longitude), cos(latitude));
  world_normal = mat3(u_world) * n;
  gl_Position = s.w > 0.0 ? u_mvp * u_world * vec4(s.xyz + s.w*n, 1) :
                            vec4(2, 2, 2, 1);
}
)glsl";
constexpr const char* kSphereFragment = R"glsl(
#version 430 core
in vec3 world_normal;
layout(location=0) out vec4 color;
void main() {
  vec3 normal = normalize(world_normal);
  float key = max(dot(normal, normalize(vec3(0.4, -0.6, 0.7))), 0.0);
  float fill = max(dot(normal, normalize(vec3(-0.5, 0.4, 0.3))), 0.0);
  float lighting = clamp(0.28 + 0.60 * key + 0.20 * fill, 0.28, 1.0);
  color = vec4(vec3(1.0, 0.42, 0.05) * lighting, 1.0);
}
)glsl";

constexpr const char* kRobotVertex = R"glsl(
#version 450 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in uint in_link_index;
layout(location = 2) in vec4 in_color;
layout(std430, binding = 0) readonly buffer LinkTransforms {
  float transform_data[];
};
uniform mat4 u_mvp;
uniform uint u_link_count;
uniform uint u_step_offset;
uniform bool u_pick_links;
out vec3 world_position;
out vec4 vertex_color;
flat out uint vertex_id;
flat out uint robot_link_index;
void main() {
  uint offset = ((uint(gl_InstanceID) + u_step_offset) * u_link_count + in_link_index) * 16u;
  vec4 local = vec4(in_position, 1.0);
  world_position = vec3(
      dot(vec4(transform_data[offset + 0u], transform_data[offset + 1u],
               transform_data[offset + 2u], transform_data[offset + 3u]), local),
      dot(vec4(transform_data[offset + 4u], transform_data[offset + 5u],
               transform_data[offset + 6u], transform_data[offset + 7u]), local),
      dot(vec4(transform_data[offset + 8u], transform_data[offset + 9u],
               transform_data[offset + 10u], transform_data[offset + 11u]), local));
  gl_Position = u_mvp * vec4(world_position, 1.0);
  vertex_color = in_color;
  vertex_id = u_pick_links ? ((7u << 28u) | (in_link_index + 1u)) : 0u;
  robot_link_index = in_link_index;
}
)glsl";

constexpr const char* kRobotFragment = R"glsl(
#version 450 core
in vec3 world_position;
in vec4 vertex_color;
flat in uint vertex_id;
flat in uint robot_link_index;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_selected;
uniform float u_alpha;
uniform bool u_preview;
uniform bool u_target;
uniform bool u_semantic_view;
uniform bool u_joint_focus;
uniform vec3 u_focus_center;
uniform float u_focus_radius;
uniform uvec2 u_focus_links;
void main() {
  if (u_joint_focus && (distance(world_position, u_focus_center) > u_focus_radius ||
      (robot_link_index != u_focus_links.x && robot_link_index != u_focus_links.y))) discard;
  vec3 normal = normalize(cross(dFdx(world_position), dFdy(world_position)));
  if (!gl_FrontFacing) normal = -normal;
  float key = max(dot(normal, normalize(vec3(0.45, -0.55, 1.0))), 0.0);
  float fill = max(dot(normal, normalize(vec3(-0.65, 0.25, 0.45))), 0.0);
  float sky = 0.5 + 0.5 * normal.z;
  float lighting = clamp(0.28 + 0.52 * key + 0.16 * fill + 0.12 * sky,
                         0.32, 1.08);
  vec4 base = u_semantic_view ? vec4(1.0, 0.275, 0.275, vertex_color.a)
                             : vertex_color;
  if (u_preview) base = vec4(0.12, 0.85, 0.22, 1.0);
  if (u_target) base = vec4(0.05, 0.55, 1.0, 1.0);
  if (vertex_id != 0u && vertex_id == u_selected) {
    base = vec4(0.05, 0.85, 1.0, 1.0);
  }
  out_color = vec4(base.rgb * lighting, base.a * u_alpha);
  out_id = vertex_id;
}
)glsl";

constexpr const char* kGridVertex = R"glsl(
#version 450 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;
uniform mat4 u_mvp;
out vec3 vertex_color;
void main() {
  gl_Position = u_mvp * vec4(in_position, 1.0);
  vertex_color = in_color;
}
)glsl";

constexpr const char* kGridFragment = R"glsl(
#version 450 core
in vec3 vertex_color;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
void main() {
  out_color = vec4(vertex_color, 1.0);
  out_id = 0u;
}
)glsl";

constexpr const char* kAxisMarkerVertex = R"glsl(
#version 450 core
uniform mat4 u_mvp;
uniform vec3 u_position;
uniform vec4 u_color;
uniform int u_axis;
uniform int u_part;
uniform float u_size;
out vec4 vertex_color;
const vec2 plane_triangles[6] = vec2[6](
  vec2(-1,-1), vec2(1,-1), vec2(1,1),
  vec2(-1,-1), vec2(1,1), vec2(-1,1));
const vec2 plane_outline[4] = vec2[4](
  vec2(-1,-1), vec2(1,-1), vec2(1,1), vec2(-1,1));
void main() {
  vec3 axis = u_axis == 0 ? vec3(1,0,0)
            : u_axis == 1 ? vec3(0,1,0) : vec3(0,0,1);
  vec3 first = u_axis == 0 ? vec3(0,1,0) : vec3(1,0,0);
  vec3 second = u_axis == 2 ? vec3(0,1,0) : vec3(0,0,1);
  vec3 world = u_position;
  if (u_part == 0) {
    vec2 corner = plane_triangles[gl_VertexID];
    world += u_size * (corner.x * first + corner.y * second);
  } else if (u_part == 1) {
    vec2 corner = plane_outline[gl_VertexID];
    world += u_size * (corner.x * first + corner.y * second);
  } else if (u_part == 2) {
    world += axis * u_size * (gl_VertexID == 0 ? -1.8 : 1.8);
  } else if (u_part == 4) {
    world += axis * u_size * (gl_VertexID == 0 ? -1.8 : 1.8);
    gl_PointSize = 9.0;
  } else {
    gl_PointSize = 17.0;
  }
  gl_Position = u_mvp * vec4(world, 1.0);
  vertex_color = u_color;
}
)glsl";

constexpr const char* kAxisMarkerFragment = R"glsl(
#version 450 core
in vec4 vertex_color;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_token;
uniform bool u_round_point;
void main() {
  if (u_round_point) {
    vec2 delta = gl_PointCoord - vec2(0.5);
    if (dot(delta, delta) > 0.25) discard;
  }
  out_color = vertex_color;
  out_id = u_token;
}
)glsl";

constexpr const char* kPoseMarkerVertex = R"glsl(
#version 450 core
uniform mat4 u_mvp;
uniform mat4 u_world_from_marker;
uniform bool u_world_axes;
uniform vec4 u_color;
uniform int u_axis;
uniform int u_part;
uniform float u_size;
out vec4 vertex_color;
const float pi = 3.14159265358979323846;
void main() {
  vec3 axis = u_axis == 0 ? vec3(1,0,0)
            : u_axis == 1 ? vec3(0,1,0) : vec3(0,0,1);
  vec3 local = vec3(0);
  if (u_part == 0) {
    float angle = 2.0 * pi * float(gl_VertexID) / 64.0;
    vec3 first = u_axis == 0 ? vec3(0,1,0)
               : u_axis == 1 ? vec3(0,0,1) : vec3(1,0,0);
    vec3 second = u_axis == 0 ? vec3(0,0,1)
                : u_axis == 1 ? vec3(1,0,0) : vec3(0,1,0);
    local = u_size * 0.72 * (cos(angle) * first + sin(angle) * second);
  } else if (u_part == 1) {
    local = axis * u_size * (gl_VertexID == 0 ? 0.18 : 1.35);
  } else if (u_part == 2) {
    local = axis * u_size * 1.35;
    gl_PointSize = 13.0;
  } else if (u_part == 4) {
    // Two intersecting arrowhead triangles stay readable from oblique views.
    vec3 side = (gl_VertexID < 3) ? (u_axis == 0 ? vec3(0,1,0) : vec3(1,0,0))
                                 : (u_axis == 2 ? vec3(0,1,0) : vec3(0,0,1));
    int corner = gl_VertexID % 3;
    local = axis * u_size * (corner == 0 ? 1.5 : 1.12);
    if (corner != 0) local += side * u_size * (corner == 1 ? .10 : -.10);
  } else {
    gl_PointSize = 10.0;
  }
  vec4 world = u_world_from_marker * vec4(local, 1.0);
  if (u_world_axes && u_part != 0) world = vec4(u_world_from_marker[3].xyz + local, 1.0);
  gl_Position = u_mvp * world;
  vertex_color = u_color;
}
)glsl";

constexpr const char* kPoseMarkerFragment = R"glsl(
#version 450 core
in vec4 vertex_color;
layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_id;
uniform uint u_token;
uniform bool u_round_point;
void main() {
  if (u_round_point) {
    vec2 delta = gl_PointCoord - vec2(0.5);
    if (dot(delta, delta) > 0.25) discard;
  }
  out_color = vertex_color;
  out_id = u_token;
}
)glsl";

enum class UiKind { Checkbox, SliderFloat, SliderInt, Combo, Button, Text };

struct UiControl {
  UiKind kind = UiKind::Text;
  std::string key;
  std::string label;
  std::string section;
  bool bool_value = false;
  float float_value = 0.0F;
  float float_minimum = 0.0F;
  float float_maximum = 1.0F;
  float float_step = 0.01F;
  int int_value = 0;
  int int_minimum = 0;
  int int_maximum = 1;
  int int_step = 1;
  std::vector<std::string> items;
  bool button_pending = false;
  bool enabled = true;
  bool visible = true;
  std::string text_value;
};

struct UiSection {
  std::string name;
  std::string tab = "Controls";
  int order = 0;
  bool initially_open = true;
  std::size_t insertion_order = 0;
};

class NvencH264Encoder {
 public:
  NvencH264Encoder(GLuint texture, int width, int height, int fps,
                   int bitrate_bps)
      : texture_(texture), width_(width), height_(height), fps_(fps),
        bitrate_bps_(bitrate_bps) {
    if (texture == 0 || width <= 0 || height <= 0 || fps <= 0 ||
        bitrate_bps <= 0) {
      throw std::invalid_argument("invalid NVENC stream configuration");
    }
    try {
      initialize();
    } catch (...) {
      destroy();
      throw;
    }
  }

  ~NvencH264Encoder() { destroy(); }

  NvencH264Encoder(const NvencH264Encoder&) = delete;
  NvencH264Encoder& operator=(const NvencH264Encoder&) = delete;

  bool matches(GLuint texture, int width, int height, int fps,
               int bitrate_bps) const noexcept {
    return texture_ == texture && width_ == width && height_ == height &&
           fps_ == fps && bitrate_bps_ == bitrate_bps;
  }

  H264Frame encode(bool force_idr) {
    // GL row zero is the bottom; encoded video row zero must be the top.
    // Keep the correction on GPU and shared by MP4 and browser consumers.
    GLint previous_read = 0, previous_draw = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous_read);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous_draw);
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, source_framebuffer_);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, encode_framebuffer_);
    glBlitFramebuffer(0, 0, width_, height_, 0, height_, width_, 0,
                      GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, previous_read);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, previous_draw);
    if (scissor) glEnable(GL_SCISSOR_TEST);
    // The texture was rendered on this GL context. Finish makes the producer
    // boundary explicit before NVENC maps the same storage.
    glFinish();

    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = registered_resource_;
    check(functions_.nvEncMapInputResource(encoder_, &map),
          "nvEncMapInputResource");
    mapped_resource_ = map.mappedResource;

    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.inputBuffer = mapped_resource_;
    picture.bufferFmt = map.mappedBufferFmt;
    picture.inputWidth = static_cast<std::uint32_t>(width_);
    picture.inputHeight = static_cast<std::uint32_t>(height_);
    picture.inputPitch = static_cast<std::uint32_t>(width_ * 4);
    picture.outputBitstream = bitstream_;
    picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    picture.inputTimeStamp = timestamp_us();
    picture.inputDuration = 1;
    if (first_frame_ || force_idr) {
      picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR |
                               NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    }

    const NVENCSTATUS encode_status =
        functions_.nvEncEncodePicture(encoder_, &picture);
    if (encode_status != NV_ENC_SUCCESS) {
      unmap_noexcept();
      check(encode_status, "nvEncEncodePicture");
    }

    NV_ENC_LOCK_BITSTREAM lock{};
    lock.version = NV_ENC_LOCK_BITSTREAM_VER;
    lock.outputBitstream = bitstream_;
    lock.doNotWait = 0;
    const NVENCSTATUS lock_status =
        functions_.nvEncLockBitstream(encoder_, &lock);
    if (lock_status != NV_ENC_SUCCESS) {
      unmap_noexcept();
      check(lock_status, "nvEncLockBitstream");
    }

    H264Frame result;
    const auto* begin = static_cast<const std::uint8_t*>(lock.bitstreamBufferPtr);
    result.data.assign(begin, begin + lock.bitstreamSizeInBytes);
    result.timestamp_us = picture.inputTimeStamp;
    result.keyframe = lock.pictureType == NV_ENC_PIC_TYPE_IDR ||
                      lock.pictureType == NV_ENC_PIC_TYPE_I;
    const NVENCSTATUS unlock_status =
        functions_.nvEncUnlockBitstream(encoder_, bitstream_);
    unmap_noexcept();
    check(unlock_status, "nvEncUnlockBitstream");
    first_frame_ = false;
    return result;
  }

 private:
  using CreateApiFn = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);

  GLuint texture_ = 0;
  GLuint encode_texture_ = 0;
  GLuint source_framebuffer_ = 0;
  GLuint encode_framebuffer_ = 0;
  int width_ = 0;
  int height_ = 0;
  int fps_ = 0;
  int bitrate_bps_ = 0;
  void* library_ = nullptr;
  void* encoder_ = nullptr;
  NV_ENCODE_API_FUNCTION_LIST functions_{};
  NV_ENC_INPUT_RESOURCE_OPENGL_TEX gl_texture_{};
  NV_ENC_REGISTERED_PTR registered_resource_ = nullptr;
  NV_ENC_INPUT_PTR mapped_resource_ = nullptr;
  NV_ENC_OUTPUT_PTR bitstream_ = nullptr;
  bool first_frame_ = true;

  static std::uint64_t timestamp_us() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  [[noreturn]] void fail(NVENCSTATUS status, const char* operation) const {
    std::ostringstream message;
    message << operation << " failed with NVENC status "
            << static_cast<int>(status);
    if (encoder_ != nullptr && functions_.nvEncGetLastErrorString != nullptr) {
      if (const char* detail = functions_.nvEncGetLastErrorString(encoder_)) {
        message << ": " << detail;
      }
    }
    throw std::runtime_error(message.str());
  }

  void check(NVENCSTATUS status, const char* operation) const {
    if (status != NV_ENC_SUCCESS) fail(status, operation);
  }

  void initialize() {
    library_ = dlopen("libnvidia-encode.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (library_ == nullptr) {
      throw std::runtime_error(std::string("failed to load libnvidia-encode.so.1: ") +
                               dlerror());
    }
    auto create_api = reinterpret_cast<CreateApiFn>(
        dlsym(library_, "NvEncodeAPICreateInstance"));
    if (create_api == nullptr) {
      throw std::runtime_error("libnvidia-encode is missing NvEncodeAPICreateInstance");
    }

    functions_.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    check(create_api(&functions_), "NvEncodeAPICreateInstance");

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
    open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open.deviceType = NV_ENC_DEVICE_TYPE_OPENGL;
    open.device = nullptr;
    open.apiVersion = NVENCAPI_VERSION;
    check(functions_.nvEncOpenEncodeSessionEx(&open, &encoder_),
          "nvEncOpenEncodeSessionEx");

    NV_ENC_PRESET_CONFIG preset{};
    preset.version = NV_ENC_PRESET_CONFIG_VER;
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    check(functions_.nvEncGetEncodePresetConfigEx(
              encoder_, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P7_GUID,
              NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset),
          "nvEncGetEncodePresetConfigEx");

    NV_ENC_CONFIG config = preset.presetCfg;
    config.version = NV_ENC_CONFIG_VER;
    config.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    config.gopLength = static_cast<std::uint32_t>(std::max(fps_ * 2, 1));
    config.frameIntervalP = 1;
    const std::uint32_t average_bitrate =
        static_cast<std::uint32_t>(bitrate_bps_);
    const std::uint32_t maximum_bitrate = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(
            static_cast<std::uint64_t>(average_bitrate) * 3U / 2U,
            std::numeric_limits<std::uint32_t>::max()));
    config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    config.rcParams.averageBitRate = average_bitrate;
    config.rcParams.maxBitRate = maximum_bitrate;
    config.rcParams.vbvBufferSize = std::max(
        maximum_bitrate / static_cast<std::uint32_t>(fps_) * 2U, 1U);
    config.rcParams.vbvInitialDelay = config.rcParams.vbvBufferSize;
    config.rcParams.multiPass = NV_ENC_TWO_PASS_FULL_RESOLUTION;
    config.rcParams.enableLookahead = 0;
    config.rcParams.enableAQ = 1;
    config.rcParams.aqStrength = 8;
    config.rcParams.enableTemporalAQ = 0;
    config.rcParams.zeroReorderDelay = 1;
    config.encodeCodecConfig.h264Config.idrPeriod = config.gopLength;
    config.encodeCodecConfig.h264Config.repeatSPSPPS = 1;

    NV_ENC_INITIALIZE_PARAMS init{};
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = NV_ENC_CODEC_H264_GUID;
    init.presetGUID = NV_ENC_PRESET_P7_GUID;
    init.encodeWidth = static_cast<std::uint32_t>(width_);
    init.encodeHeight = static_cast<std::uint32_t>(height_);
    init.darWidth = static_cast<std::uint32_t>(width_);
    init.darHeight = static_cast<std::uint32_t>(height_);
    init.frameRateNum = static_cast<std::uint32_t>(fps_);
    init.frameRateDen = 1;
    init.enableEncodeAsync = 0;
    init.enablePTD = 1;
    init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    init.encodeConfig = &config;
    check(functions_.nvEncInitializeEncoder(encoder_, &init),
          "nvEncInitializeEncoder");

    NV_ENC_CREATE_BITSTREAM_BUFFER create_bitstream{};
    create_bitstream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    check(functions_.nvEncCreateBitstreamBuffer(encoder_, &create_bitstream),
          "nvEncCreateBitstreamBuffer");
    bitstream_ = create_bitstream.bitstreamBuffer;

    GLint previous_read = 0, previous_draw = 0, previous_texture = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous_read);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous_draw);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous_texture);
    glGenTextures(1, &encode_texture_);
    glBindTexture(GL_TEXTURE_2D, encode_texture_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, width_, height_);
    glGenFramebuffers(1, &source_framebuffer_);
    glBindFramebuffer(GL_FRAMEBUFFER, source_framebuffer_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, texture_, 0);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    const GLenum source_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glGenFramebuffers(1, &encode_framebuffer_);
    glBindFramebuffer(GL_FRAMEBUFFER, encode_framebuffer_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, encode_texture_, 0);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);
    const GLenum encode_status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindTexture(GL_TEXTURE_2D, previous_texture);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, previous_read);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, previous_draw);
    if (source_status != GL_FRAMEBUFFER_COMPLETE ||
        encode_status != GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error("incomplete NVENC orientation framebuffer");
    }

    gl_texture_.texture = encode_texture_;
    gl_texture_.target = GL_TEXTURE_2D;
    NV_ENC_REGISTER_RESOURCE resource{};
    resource.version = NV_ENC_REGISTER_RESOURCE_VER;
    resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_OPENGL_TEX;
    resource.width = static_cast<std::uint32_t>(width_);
    resource.height = static_cast<std::uint32_t>(height_);
    resource.pitch = static_cast<std::uint32_t>(width_ * 4);
    resource.resourceToRegister = &gl_texture_;
    resource.bufferFormat = NV_ENC_BUFFER_FORMAT_ABGR;
    resource.bufferUsage = NV_ENC_INPUT_IMAGE;
    check(functions_.nvEncRegisterResource(encoder_, &resource),
          "nvEncRegisterResource");
    registered_resource_ = resource.registeredResource;
  }

  void unmap_noexcept() noexcept {
    if (mapped_resource_ != nullptr && encoder_ != nullptr &&
        functions_.nvEncUnmapInputResource != nullptr) {
      functions_.nvEncUnmapInputResource(encoder_, mapped_resource_);
      mapped_resource_ = nullptr;
    }
  }

  void destroy() noexcept {
    unmap_noexcept();
    if (registered_resource_ != nullptr && encoder_ != nullptr &&
        functions_.nvEncUnregisterResource != nullptr) {
      functions_.nvEncUnregisterResource(encoder_, registered_resource_);
      registered_resource_ = nullptr;
    }
    if (bitstream_ != nullptr && encoder_ != nullptr &&
        functions_.nvEncDestroyBitstreamBuffer != nullptr) {
      functions_.nvEncDestroyBitstreamBuffer(encoder_, bitstream_);
      bitstream_ = nullptr;
    }
    if (encoder_ != nullptr && functions_.nvEncDestroyEncoder != nullptr) {
      functions_.nvEncDestroyEncoder(encoder_);
      encoder_ = nullptr;
    }
    if (library_ != nullptr) {
      dlclose(library_);
      library_ = nullptr;
    }
    if (source_framebuffer_) glDeleteFramebuffers(1, &source_framebuffer_);
    if (encode_framebuffer_) glDeleteFramebuffers(1, &encode_framebuffer_);
    if (encode_texture_) glDeleteTextures(1, &encode_texture_);
    source_framebuffer_ = encode_framebuffer_ = encode_texture_ = 0;
  }
};

}  // namespace

struct Viewer::Impl {
  explicit Impl(ViewerConfig viewer_config) : config(std::move(viewer_config)) {
    if (active != nullptr) {
      throw std::runtime_error("the minimal viewer supports one window per process");
    }
    initialize_window();
    try {
      initialize_cuda_interop();
      initialize_gl();
      initialize_imgui();
      active = this;
      register_callbacks();
    } catch (...) {
      destroy_gl();
      if (window != 0) {
        glutDestroyWindow(window);
        window = 0;
      }
      throw;
    }
  }

  ~Impl() {
    if (active == this) {
      active = nullptr;
    }
    cudaDeviceSynchronize();
    if (window != 0) {
      if (glutGetWindow() != window) glutSetWindow(window);
      destroy_gl();
      glutDestroyWindow(window);
      window = 0;
    }
  }

  static Impl* active;
  static bool glut_initialized;

  ViewerConfig config;
  int window = 0;
  int framebuffer_width = 1;
  int framebuffer_height = 1;
  bool open = true;
  bool middle_dragging = false;
  bool right_dragging = false;
  bool imgui_initialized = false;
  float ui_panel_x = 10.0F;
  float ui_panel_y = 10.0F;
  float ui_panel_width = 390.0F;
  float ui_panel_height = 0.0F;
  int last_mouse_x = 0;
  int last_mouse_y = 0;

  Vec3 camera_target{0.0F, 0.0F, 0.0F};
  float camera_distance = 3.0F;
  float camera_yaw = 0.75F;
  float camera_pitch = 0.45F;

  GLuint framebuffer = 0;
  GLuint color_target = 0;
  GLuint id_target = 0;
  GLuint depth_target = 0;
  int target_width = 0;
  int target_height = 0;
  std::unique_ptr<NvencH264Encoder> h264_encoder;

  GLuint point_program = 0;
  GLuint voxel_program = 0;
  GLuint box_program = 0;
  GLuint image_program = 0;
  std::uint32_t robot_mask_label = 0;
  std::uint32_t mask_label_offset = 0;
  GLuint box2d_program = 0;
  GLuint mesh_program = 0;
  GLuint robot_program = 0;
  GLuint sphere_program = 0;
  InteropBuffer robot_spheres;
  std::size_t robot_sphere_count = 0;
  std::array<float, 16> sphere_world{};
  GLuint grid_program = 0;
  GLuint axis_marker_program = 0;
  GLuint pose_marker_program = 0;
  GLuint draw_vao = 0;
  GLuint grid_vao = 0;
  GLuint grid_vbo = 0;
  GLsizei grid_vertices = 0;
  bool grid_visible = true;
  std::optional<std::array<float, 6>> world_bounds;
  std::optional<std::array<float, 6>> selection_bounds;
  bool world_bounds_visible = true;
  bool grid_dirty = false;

  InteropBuffer point_positions;
  InteropBuffer point_colors;
  InteropBuffer voxels;
  InteropBuffer voxel_colors;
  InteropBuffer esdf_slice_voxels;
  InteropBuffer esdf_slice_colors;
  InteropBuffer boxes_2d;
  InteropBuffer box_2d_colors;
  InteropBuffer boxes_3d;
  InteropBuffer box_3d_colors;
  InteropBuffer mesh_vertices;
  InteropBuffer mesh_indices;
  InteropBuffer mesh_transforms;
  InteropBuffer mesh_colors;
  InteropBuffer robot_vertices;
  InteropBuffer robot_vertex_link_indices;
  InteropBuffer robot_vertex_colors;
  InteropBuffer robot_indices;
  InteropBuffer robot_state_transforms;
  InteropBuffer robot_target_transforms;
  InteropBuffer robot_trajectory_transforms;
  InteropTexture image;
  InteropTexture mask;

  std::size_t point_count = 0;
  std::size_t voxel_count = 0;
  std::size_t esdf_slice_count = 0;
  bool voxel_has_color = false;
  bool esdf_slice_has_color = false;
  std::size_t box_2d_count = 0;
  std::size_t box_3d_count = 0;
  std::size_t mesh_vertex_count = 0;
  std::size_t mesh_triangle_count = 0;
  std::size_t mesh_instance_count = 0;
  std::size_t robot_vertex_count = 0;
  std::size_t robot_triangle_count = 0;
  std::size_t robot_link_count = 0;
  std::size_t robot_trajectory_step_count = 0;
  bool robot_state_visible = false;
  bool robot_target_visible = false;
  bool robot_joint_focus = false;
  std::array<float, 3> robot_focus_center{};
  float robot_focus_radius = 0.1F;
  std::array<GLuint, 2> robot_focus_links{};
  bool robot_has_vertex_color = false;
  float robot_trajectory_alpha = 0.12F;
  std::vector<double> robot_preview_times;
  std::chrono::steady_clock::time_point robot_preview_started;
  bool mesh_has_color = false;
  bool point_has_color = false;
  bool box_2d_has_color = false;
  bool box_3d_has_color = false;
  bool semantic_view = false;
  std::unique_ptr<CudaBoxFitter> box_fitter;
  std::unique_ptr<CudaDetectionScene> detection_scene;
  std::unique_ptr<CudaScoredInstances> scored_instances;
  float mask_alpha = 0.42F;
  std::uint32_t selected_token = 0;
  std::optional<std::array<int, 2>> pending_pick;
  std::optional<Selection> pending_selection;
  Mat4 rendered_mvp;
  int rendered_world_width = 0;
  int rendered_world_height = 0;
  std::vector<UiControl> ui_controls;
  std::string ui_profile;
  bool image_focused = false;
  int drag_region = -1, drag_vertex = -1;
  std::vector<std::pair<std::string, std::string>> activity_cards;
  std::vector<std::chrono::steady_clock::time_point> activity_changed;
  std::map<std::string, double> ui_defaults;
  std::vector<UiSection> ui_sections;
  std::vector<WorldLabel> world_labels;
  std::vector<JointTelemetry> joint_telemetry;
  std::chrono::steady_clock::time_point telemetry_updated{};
  WorldLabel status_label{};
  struct ImageRegion {
    std::string key, label;
    int camera_index, camera_count;
    std::array<std::uint8_t, 4> color;
    std::vector<std::array<float, 2>> polygon{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  };
  std::vector<ImageRegion> image_regions;
  bool image_regions_visible = true;
  int editing_image_region = -1;
  std::vector<std::array<float, 2>> image_region_draft;
  AxisMarker axis_marker{};
  bool axis_marker_visible = false;
  bool axis_marker_dragging = false;
  float axis_marker_drag_value = 0.0F;
  std::optional<float> pending_axis_marker_value;
  PoseMarker pose_marker{};
  bool pose_marker_visible = false;
  int pose_marker_drag_handle = -1;
  std::array<float, 16> pose_marker_drag_start{};
  float pose_marker_drag_accumulator = 0.0F;
  float pose_marker_drag_applied = 0.0F;
  std::array<float, 2> pose_marker_rotation_tangent{};
  float pose_marker_rotation_pixels_per_radian = 1.0F;
  std::optional<std::array<float, 16>> pending_pose_marker_value;
  ImFont* ui_font = nullptr;
  ImFont* ui_heading_font = nullptr;
  ImFont* status_font = nullptr;

  static void display_callback() {}
  static void reshape_callback(int width, int height) {
    if (ImGui::GetCurrentContext() != nullptr) {
      ImGui_ImplGLUT_ReshapeFunc(width, height);
    }
    if (active != nullptr) {
      active->framebuffer_width = std::max(width, 1);
      active->framebuffer_height = std::max(height, 1);
    }
  }
  static void close_callback() {
    // FreeGLUT can defer destruction until the next window pumps events.
    // A retired window must not close the replacement viewer.
    if (active != nullptr && active->window == glutGetWindow()) {
      active->open = false;
      active->window = 0;
    }
  }
  static void mouse_callback(int button, int state, int x, int y) {
    if (active == nullptr) return;
    ImGui_ImplGLUT_MouseFunc(button, state, x, y);
    active->last_mouse_x = x;
    active->last_mouse_y = y;
    if (button == GLUT_LEFT_BUTTON && state == GLUT_UP) {
      active->drag_region = active->drag_vertex = -1;
      if (active->editing_image_region >= 0) return;
      if (active->pose_marker_drag_handle >= 0) {
        active->pose_marker_drag_handle = -1;
        return;
      }
      if (active->axis_marker_dragging) {
        active->axis_marker_dragging = false;
        return;
      }
    }
    if (ImGui::GetIO().WantCaptureMouse || active->ui_contains(x, y)) {
      if (button == GLUT_MIDDLE_BUTTON && state == GLUT_UP) {
        active->middle_dragging = false;
      }
      if (button == GLUT_RIGHT_BUTTON && state == GLUT_UP) {
        active->right_dragging = false;
      }
      return;
    }
    if (button == GLUT_MIDDLE_BUTTON) {
      active->middle_dragging = state == GLUT_DOWN &&
                                !active->image_contains_top(x, y);
    } else if (button == GLUT_RIGHT_BUTTON) {
      active->right_dragging = state == GLUT_DOWN &&
                               !active->image_contains_top(x, y);
    } else if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN) {
      if (active->editing_image_region >= 0 && active->image_contains_top(x, y)) {
        const auto position = active->image_region_position(x, y);
        if (position[0] >= 0.0F && position[0] <= 1.0F && position[1] >= 0 && position[1] <= 1) {
          auto& draft = active->image_region_draft;
          const auto rect = active->image_rect();
          const auto& region = active->image_regions[active->editing_image_region];
          if (draft.size() >= 3 &&
              std::hypot((position[0] - draft[0][0]) * rect.width / region.camera_count,
                         (position[1] - draft[0][1]) * rect.height) < 10.0F) {
            active->finish_image_region();
          } else if (draft.size() < 32) {
            draft.push_back(position);
          }
        }
        return;
      }
      if (active->image_focused && active->image_contains_top(x, y)) {
        const auto rect = active->image_rect();
        const float top = active->framebuffer_height - rect.y - rect.height;
        for (std::size_t r = 0; r < active->image_regions.size(); ++r) {
          const auto& region = active->image_regions[r];
          for (std::size_t i = 0; i < region.polygon.size(); ++i) {
            const auto& p = region.polygon[i];
            if (std::hypot(x - (rect.x + (region.camera_index + p[0]) * rect.width / region.camera_count), y - (top + p[1] * rect.height)) < 14) {
              active->drag_region = r; active->drag_vertex = i; return;
            }
          }
        }
        return;
      }
      if (active->begin_pose_marker_drag(x, y)) return;
      if (active->begin_axis_marker_drag(x, y)) return;
      active->pending_pick = std::array<int, 2>{x, y};
    } else if (state == GLUT_DOWN && (button == 3 || button == 4)) {
      active->zoom(button == 3 ? 1 : -1);
    }
  }
  static void motion_callback(int x, int y) {
    if (active == nullptr) return;
    ImGui_ImplGLUT_MotionFunc(x, y);
    if (active->drag_region >= 0 && active->drag_vertex >= 0) {
      auto& region = active->image_regions[active->drag_region];
      const auto rect = active->image_rect();
      const float top = active->framebuffer_height - rect.y - rect.height;
      region.polygon[active->drag_vertex] = {
          std::clamp((x - rect.x) * float(region.camera_count) / rect.width - region.camera_index, 0.F, 1.F),
          std::clamp((y - top) / rect.height, 0.F, 1.F)};
      return;
    }
    if (active->editing_image_region >= 0) return;
    if (active->pose_marker_drag_handle >= 0) {
      active->drag_pose_marker(x, y);
      active->last_mouse_x = x;
      active->last_mouse_y = y;
      return;
    }
    if (active->axis_marker_dragging) {
      active->drag_axis_marker(x, y);
      active->last_mouse_x = x;
      active->last_mouse_y = y;
      return;
    }
    if (ImGui::GetIO().WantCaptureMouse || active->ui_contains(x, y)) {
      active->middle_dragging = false;
      active->right_dragging = false;
      active->last_mouse_x = x;
      active->last_mouse_y = y;
      return;
    }
    const int dx = x - active->last_mouse_x;
    const int dy = y - active->last_mouse_y;
    if (active->middle_dragging) {
      active->pan(dx, dy);
    } else if (active->right_dragging) {
      active->camera_yaw += static_cast<float>(dx) * 0.008F;
      active->camera_pitch = std::clamp(
          active->camera_pitch + static_cast<float>(dy) * 0.008F,
          -0.49F * kPi, 0.49F * kPi);
    }
    active->last_mouse_x = x;
    active->last_mouse_y = y;
  }
  static void passive_motion_callback(int x, int y) {
    if (active != nullptr) ImGui_ImplGLUT_MotionFunc(x, y);
  }
  static void wheel_callback(int wheel, int direction, int x, int y) {
    if (active == nullptr) return;
    ImGui_ImplGLUT_MouseWheelFunc(wheel, direction, x, y);
    if (!ImGui::GetIO().WantCaptureMouse && !active->ui_contains(x, y) &&
        !active->image_contains_top(x, y)) {
      active->zoom(direction);
    }
  }
  static void keyboard_callback(unsigned char key, int x, int y) {
    if (active == nullptr) return;
    ImGui_ImplGLUT_KeyboardFunc(key, x, y);
    if (ImGui::GetIO().WantCaptureKeyboard) return;
    active->handle_key_press(key);
  }
  void handle_key_press(std::uint8_t key) {
    if (editing_image_region >= 0 && (key == 13U || key == 8U || key == 127U)) {
      if (key == 13U) finish_image_region();
      else if (!image_region_draft.empty()) image_region_draft.pop_back();
      return;
    }
    if (key == 27U && editing_image_region >= 0) {
      editing_image_region = -1;
      image_region_draft.clear();
      return;
    }
    if (key == 27U || key == 'q' || key == 'Q') {
      open = false;
    } else if (key == 'r' || key == 'R') {
      camera_target = {0.0F, 0.0F, 0.0F};
      camera_distance = 3.0F;
      camera_yaw = 0.75F;
      camera_pitch = 0.45F;
    }
  }
  static void keyboard_up_callback(unsigned char key, int x, int y) {
    if (active != nullptr) ImGui_ImplGLUT_KeyboardUpFunc(key, x, y);
  }
  static void special_callback(int key, int x, int y) {
    if (active != nullptr) ImGui_ImplGLUT_SpecialFunc(key, x, y);
  }
  static void special_up_callback(int key, int x, int y) {
    if (active != nullptr) ImGui_ImplGLUT_SpecialUpFunc(key, x, y);
  }

  void initialize_window() {
    if (!glut_initialized) {
      int argc = 1;
      char program_name[] = "viz";
      char* argv[] = {program_name, nullptr};
      glutInit(&argc, argv);
      glut_initialized = true;
    }
    glutInitContextVersion(4, 5);
    glutInitContextProfile(GLUT_CORE_PROFILE);
    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE | GLUT_DEPTH);
    glutInitWindowSize(std::max(config.width, 1), std::max(config.height, 1));
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_CONTINUE_EXECUTION);
    window = glutCreateWindow(config.title.c_str());
    if (window <= 0) {
      throw std::runtime_error("failed to create an OpenGL window");
    }
    framebuffer_width = std::max(glutGet(GLUT_WINDOW_WIDTH), 1);
    framebuffer_height = std::max(glutGet(GLUT_WINDOW_HEIGHT), 1);

    glewExperimental = GL_TRUE;
    const GLenum glew_result = glewInit();
    // glewInit may generate GL_INVALID_ENUM in a core context.
    glGetError();
    if (glew_result != GLEW_OK) {
      throw std::runtime_error(reinterpret_cast<const char*>(
          glewGetErrorString(glew_result)));
    }
    if (!GLEW_VERSION_4_5) {
      throw std::runtime_error("Viz requires OpenGL 4.5 core");
    }
    disable_display_vsync();
  }

  void initialize_cuda_interop() {
    int device = 0;
    if (config.cuda_device >= 0) {
      cuda_check(cudaSetDevice(config.cuda_device), "cudaSetDevice");
      device = config.cuda_device;
    } else {
      cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    }

    std::array<int, 16> gl_devices{};
    unsigned int count = 0;
    cuda_check(cudaGLGetDevices(&count, gl_devices.data(),
                                static_cast<unsigned int>(gl_devices.size()),
                                cudaGLDeviceListAll),
               "cudaGLGetDevices");
    if (std::find(gl_devices.begin(), gl_devices.begin() + count, device) ==
        gl_devices.begin() + count) {
      throw std::runtime_error(
          "the current CUDA device does not match the OpenGL display GPU");
    }
  }

  void register_callbacks() {
    glutDisplayFunc(display_callback);
    glutReshapeFunc(reshape_callback);
    glutCloseFunc(close_callback);
    glutMouseFunc(mouse_callback);
    glutMotionFunc(motion_callback);
    glutPassiveMotionFunc(passive_motion_callback);
    glutMouseWheelFunc(wheel_callback);
    glutKeyboardFunc(keyboard_callback);
    glutKeyboardUpFunc(keyboard_up_callback);
    glutSpecialFunc(special_callback);
    glutSpecialUpFunc(special_up_callback);
  }

  void initialize_gl() {
    point_program = make_program(kPointVertex, kPointFragment, "point shader");
    voxel_program = make_program(kVoxelVertex, kSolidFragment, "voxel shader");
    box_program = make_program(kBoxVertex, kBoxFragment, "3D box shader");
    image_program = make_program(kImageVertex, kImageFragment, "image shader");
    box2d_program = make_program(kBox2DVertex, kBox2DFragment, "2D box shader");
    mesh_program = make_program(kMeshVertex, kMeshFragment, "instanced mesh shader");
    robot_program =
        make_program(kRobotVertex, kRobotFragment, "articulated robot shader");
    sphere_program = make_program(kSphereVertex, kSphereFragment, "robot spheres");
    grid_program = make_program(kGridVertex, kGridFragment, "grid shader");
    axis_marker_program = make_program(
        kAxisMarkerVertex, kAxisMarkerFragment, "axis marker shader");
    pose_marker_program = make_program(
        kPoseMarkerVertex, kPoseMarkerFragment, "pose marker shader");
    glGenVertexArrays(1, &draw_vao);
    create_grid();
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
  }

  void initialize_imgui() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(kUiScale);
    style.WindowRounding = 7.0F;
    style.FrameRounding = 4.0F;
    style.GrabRounding = 3.0F;
    style.ScrollbarRounding = 6.0F;
    style.WindowBorderSize = 1.0F;
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = ImVec4(0.94F, 0.94F, 0.94F, 1.00F);
    colors[ImGuiCol_TextDisabled] = ImVec4(0.60F, 0.60F, 0.60F, 1.00F);
    colors[ImGuiCol_WindowBg] = ImVec4(0.045F, 0.045F, 0.045F, 0.97F);
    colors[ImGuiCol_Border] = ImVec4(0.26F, 0.26F, 0.26F, 0.85F);
    colors[ImGuiCol_FrameBg] = ImVec4(0.10F, 0.10F, 0.10F, 1.00F);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.18F, 0.18F, 0.18F, 1.00F);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.26F, 0.26F, 0.26F, 1.00F);
    colors[ImGuiCol_TitleBg] = ImVec4(0.055F, 0.055F, 0.055F, 1.00F);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.16F, 0.16F, 0.16F, 1.00F);
    colors[ImGuiCol_Header] = ImVec4(0.15F, 0.15F, 0.15F, 1.00F);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.25F, 0.25F, 0.25F, 1.00F);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.34F, 0.34F, 0.34F, 1.00F);
    colors[ImGuiCol_CheckMark] = ImVec4(0.76F, 0.76F, 0.76F, 1.00F);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.70F, 0.70F, 0.70F, 1.00F);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.88F, 0.88F, 0.88F, 1.00F);
    colors[ImGuiCol_Button] = ImVec4(0.18F, 0.18F, 0.18F, 1.00F);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.28F, 0.28F, 0.28F, 1.00F);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.38F, 0.38F, 0.38F, 1.00F);
    colors[ImGuiCol_Tab] = ImVec4(0.07F, 0.07F, 0.07F, 1.00F);
    colors[ImGuiCol_TabHovered] = ImVec4(0.28F, 0.28F, 0.28F, 1.00F);
    colors[ImGuiCol_TabSelected] = ImVec4(0.18F, 0.18F, 0.18F, 1.00F);
    colors[ImGuiCol_TabSelectedOverline] =
        ImVec4(0.72F, 0.72F, 0.72F, 1.00F);
    colors[ImGuiCol_TabDimmed] = ImVec4(0.055F, 0.055F, 0.055F, 1.00F);
    colors[ImGuiCol_TabDimmedSelected] =
        ImVec4(0.12F, 0.12F, 0.12F, 1.00F);
    colors[ImGuiCol_ScrollbarBg] = ImVec4(0.025F, 0.025F, 0.025F, 0.55F);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.26F, 0.26F, 0.26F, 0.90F);
    colors[ImGuiCol_ScrollbarGrabHovered] =
        ImVec4(0.40F, 0.40F, 0.40F, 1.00F);
    colors[ImGuiCol_ScrollbarGrabActive] =
        ImVec4(0.52F, 0.52F, 0.52F, 1.00F);
    ImGuiIO& io = ImGui::GetIO();
    ImFont* scene_font =
        io.Fonts->AddFontFromFileTTF(kUiFontPath, kSceneFontSize);
    ui_font = io.Fonts->AddFontFromFileTTF(kUiFontPath, kUiFontSize);
    ui_heading_font =
        io.Fonts->AddFontFromFileTTF(kUiHeadingFontPath, kUiFontSize);
    status_font = io.Fonts->AddFontFromFileTTF(kUiHeadingFontPath, 32.0F);
    if (scene_font == nullptr || ui_font == nullptr ||
        ui_heading_font == nullptr || status_font == nullptr) {
      ImGui::DestroyContext();
      throw std::runtime_error("failed to load DejaVu Sans UI fonts");
    }
    io.FontDefault = scene_font;
    if (!ImGui_ImplGLUT_Init()) {
      ImGui::DestroyContext();
      throw std::runtime_error("failed to initialize Dear ImGui GLUT backend");
    }
    if (!ImGui_ImplOpenGL3_Init("#version 450 core")) {
      ImGui_ImplGLUT_Shutdown();
      ImGui::DestroyContext();
      throw std::runtime_error("failed to initialize Dear ImGui OpenGL backend");
    }
    imgui_initialized = true;
  }

  void destroy_gl() noexcept {
    h264_encoder.reset();
    if (imgui_initialized) {
      ImGui_ImplOpenGL3_Shutdown();
      ImGui_ImplGLUT_Shutdown();
      ImGui::DestroyContext();
      imgui_initialized = false;
    }
    point_positions.destroy();
    point_colors.destroy();
    voxels.destroy();
    voxel_colors.destroy();
    esdf_slice_voxels.destroy();
    esdf_slice_colors.destroy();
    boxes_2d.destroy();
    box_2d_colors.destroy();
    boxes_3d.destroy();
    box_3d_colors.destroy();
    mesh_vertices.destroy();
    mesh_indices.destroy();
    mesh_transforms.destroy();
    mesh_colors.destroy();
    robot_vertices.destroy();
    robot_vertex_link_indices.destroy();
    robot_vertex_colors.destroy();
    robot_indices.destroy();
    robot_state_transforms.destroy();
    robot_target_transforms.destroy();
    robot_spheres.destroy();
    if (sphere_program != 0) glDeleteProgram(sphere_program);
    robot_trajectory_transforms.destroy();
    image.destroy();
    mask.destroy();

    if (grid_vbo != 0) glDeleteBuffers(1, &grid_vbo);
    if (grid_vao != 0) glDeleteVertexArrays(1, &grid_vao);
    if (draw_vao != 0) glDeleteVertexArrays(1, &draw_vao);
    if (point_program != 0) glDeleteProgram(point_program);
    if (voxel_program != 0) glDeleteProgram(voxel_program);
    if (box_program != 0) glDeleteProgram(box_program);
    if (image_program != 0) glDeleteProgram(image_program);
    if (box2d_program != 0) glDeleteProgram(box2d_program);
    if (mesh_program != 0) glDeleteProgram(mesh_program);
    if (robot_program != 0) glDeleteProgram(robot_program);
    if (grid_program != 0) glDeleteProgram(grid_program);
    if (axis_marker_program != 0) glDeleteProgram(axis_marker_program);
    if (pose_marker_program != 0) glDeleteProgram(pose_marker_program);
    if (color_target != 0) glDeleteTextures(1, &color_target);
    if (id_target != 0) glDeleteTextures(1, &id_target);
    if (depth_target != 0) glDeleteTextures(1, &depth_target);
    if (framebuffer != 0) glDeleteFramebuffers(1, &framebuffer);
  }

  void create_grid() {
    std::vector<float> data;
    auto line = [&data](Vec3 a, Vec3 b, Vec3 color) {
      const std::array<float, 12> values{
          a.x, a.y, a.z, color.x, color.y, color.z,
          b.x, b.y, b.z, color.x, color.y, color.z};
      data.insert(data.end(), values.begin(), values.end());
    };
    const Vec3 minor{0.30F, 0.32F, 0.34F};
    for (int i = -10; i <= 10; ++i) {
      const float p = static_cast<float>(i) * 0.2F;
      line({p, -2.0F, 0.0F}, {p, 2.0F, 0.0F}, minor);
      line({-2.0F, p, 0.0F}, {2.0F, p, 0.0F}, minor);
    }
    line({0.0F, 0.0F, 0.0F}, {0.6F, 0.0F, 0.0F}, {1.0F, 0.2F, 0.2F});
    line({0.0F, 0.0F, 0.0F}, {0.0F, 0.6F, 0.0F}, {0.2F, 1.0F, 0.2F});
    line({0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.6F}, {0.2F, 0.5F, 1.0F});
    grid_vertices = static_cast<GLsizei>(data.size() / 6U);
    auto box = [&](const std::array<float, 6>& b, Vec3 color) {
      std::array<Vec3, 8> corners;
      for (int i = 0; i < 8; ++i)
        corners[i] = {b[(i & 1) ? 3 : 0], b[(i & 2) ? 4 : 1], b[(i & 4) ? 5 : 2]};
      for (int i = 0; i < 8; ++i)
        for (int axis = 0; axis < 3; ++axis)
          if (!(i & (1 << axis))) line(corners[i], corners[i | (1 << axis)], color);
    };
    if (world_bounds) box(*world_bounds, {1.0F, 0.85F, 0.05F});
    if (selection_bounds) box(*selection_bounds, {0.12F, 0.85F, 0.22F});

    if (grid_vao == 0) glGenVertexArrays(1, &grid_vao);
    if (grid_vbo == 0) glGenBuffers(1, &grid_vbo);
    glBindVertexArray(grid_vao);
    glBindBuffer(GL_ARRAY_BUFFER, grid_vbo);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(data.size() * sizeof(float)), data.data(),
                 GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                          reinterpret_cast<void*>(3 * sizeof(float)));
    glBindVertexArray(0);
    grid_dirty = false;
  }

  void ensure_framebuffer() {
    if (framebuffer != 0 && target_width == framebuffer_width &&
        target_height == framebuffer_height) {
      return;
    }
    if (framebuffer == 0) glGenFramebuffers(1, &framebuffer);
    if (color_target == 0) glGenTextures(1, &color_target);
    if (id_target == 0) glGenTextures(1, &id_target);
    if (depth_target == 0) glGenTextures(1, &depth_target);
    // NVENC registration refers to the current texture storage, so release it
    // before reallocating that storage after a window resize.
    h264_encoder.reset();
    target_width = framebuffer_width;
    target_height = framebuffer_height;

    glBindTexture(GL_TEXTURE_2D, color_target);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, target_width, target_height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, id_target);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, target_width, target_height, 0,
                 GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    glBindTexture(GL_TEXTURE_2D, depth_target);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, target_width,
                 target_height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);

    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           color_target, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D,
                           id_target, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           depth_target, 0);
    const GLenum draw_buffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, draw_buffers);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      throw std::runtime_error("failed to create the viewer framebuffer");
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
  }

  int world_width() const { return std::max(framebuffer_width, 1); }

  ImageRect image_rect() const {
    if (image.width <= 0 || image.height <= 0) {
      return {};
    }
    constexpr int margin = 16;
    if (image_focused) {
      const int left = static_cast<int>(ui_panel_width) + 32;
      const int available_width = std::max(1, framebuffer_width - left - 32);
      const int available_height = std::max(1, framebuffer_height - 130);
      const float scale = std::min(float(available_width) / image.width, float(available_height) / image.height);
      const int w = std::max(1, int(image.width * scale));
      const int h = std::max(1, int(image.height * scale));
      return {left + (available_width - w) / 2, 100 + (available_height - h) / 2, w, h};
    }
    const int maximum_width = std::max(
        1, std::min(framebuffer_width - 2 * margin,
                    static_cast<int>(std::round(framebuffer_width * 0.35F))));
    const int maximum_height = std::max(
        1, std::min(framebuffer_height - 2 * margin,
                    static_cast<int>(std::round(framebuffer_height * 0.40F))));
    const float scale = std::min(
        static_cast<float>(maximum_width) / static_cast<float>(image.width),
        static_cast<float>(maximum_height) / static_cast<float>(image.height));
    const int width = std::max(
        1, static_cast<int>(std::round(static_cast<float>(image.width) * scale)));
    const int height = std::max(
        1, static_cast<int>(std::round(static_cast<float>(image.height) * scale)));
    return {std::max(0, framebuffer_width - margin - width),
            std::min(ui_profile.empty() ? margin : 100, std::max(0, framebuffer_height - height)), width,
            height};
  }

  bool image_contains_top(int x, int y_top) const {
    if (image.gl == 0) return false;
    const ImageRect rect = image_rect();
    const int y = framebuffer_height - 1 - y_top;
    return x >= rect.x && x < rect.x + rect.width && y >= rect.y &&
           y < rect.y + rect.height;
  }

  int image_region_index(const std::string& key) const {
    for (std::size_t i = 0; i < image_regions.size(); ++i)
      if (image_regions[i].key == key) return static_cast<int>(i);
    throw std::invalid_argument("unknown image region: " + key);
  }

  std::array<float, 2> image_region_position(int x, int y) const {
    const auto rect = image_rect();
    const auto& region = image_regions[editing_image_region];
    const float top = framebuffer_height - rect.y - rect.height;
    return {(x - rect.x) * static_cast<float>(region.camera_count) / rect.width - region.camera_index,
            (y - top) / rect.height};
  }

  void finish_image_region() {
    if (image_region_draft.size() < 3) return;
    float area = 0;
    for (std::size_t i = 0; i < image_region_draft.size(); ++i) {
      const auto& a = image_region_draft[i];
      const auto& b = image_region_draft[(i + 1) % image_region_draft.size()];
      area += a[0] * b[1] - b[0] * a[1];
    }
    if (std::abs(area) < 1.0e-6F) return;
    image_regions[editing_image_region].polygon = image_region_draft;
    editing_image_region = -1;
    image_region_draft.clear();
  }

  void draw_image_regions() const {
    if (image.gl == 0) return;
    const auto rect = image_rect();
    const float top = framebuffer_height - rect.y - rect.height;
    auto* draw = ImGui::GetBackgroundDrawList();
    for (std::size_t i = 0; i < image_regions.size(); ++i) {
      const bool editing = static_cast<int>(i) == editing_image_region;
      if (!image_regions_visible && !editing) continue;
      const auto& region = image_regions[i];
      const auto& polygon = editing ? image_region_draft : region.polygon;
      const float tile = static_cast<float>(rect.width) / region.camera_count;
      const float left = rect.x + region.camera_index * tile;
      std::vector<ImVec2> vertices;
      for (const auto& p : polygon) vertices.emplace_back(left + p[0] * tile, top + p[1] * rect.height);
      const auto& c = region.color;
      const ImU32 color = IM_COL32(c[0], c[1], c[2], c[3]);
      if (vertices.size() >= 2) draw->AddPolyline(vertices.data(), static_cast<int>(vertices.size()), color,
          editing ? 0 : ImDrawFlags_Closed, editing ? 3.0F : 2.0F);
      if (image_focused && vertices.size() >= 3 && !editing) {
        // Even/odd scanlines dim the exterior of arbitrary simple polygons.
        for (float y = top; y < top + rect.height; y += 3) {
          std::vector<float> edges{left, left + tile};
          for (std::size_t j = 0; j < vertices.size(); ++j) {
            const auto a = vertices[j], b = vertices[(j + 1) % vertices.size()];
            if ((a.y <= y && b.y > y) || (b.y <= y && a.y > y)) edges.push_back(a.x + (y-a.y)*(b.x-a.x)/(b.y-a.y));
          }
          std::sort(edges.begin(), edges.end());
          for (std::size_t j = 0; j + 1 < edges.size(); j += 2)
            draw->AddRectFilled(ImVec2(edges[j],y), ImVec2(edges[j+1],std::min(y+3,top+rect.height)), IM_COL32(0,0,0,115));
        }
      }
      if (editing || image_focused) for (const auto& p : vertices) {
        draw->AddCircleFilled(p, 7.0F, IM_COL32(240,245,255,255));
        draw->AddCircleFilled(p, 4.0F, color);
      }
      const ImVec2 a = vertices.empty() ? ImVec2(left, top) : vertices.front();
      const std::string label = region.label + (editing ? " - click vertices; Enter closes; Backspace undo; Esc cancel" : " region");
      const ImVec2 label_position(a.x + 5, a.y + 4 + static_cast<float>(i % 2) * 20);
      const auto extent = ImGui::CalcTextSize(label.c_str());
      draw->AddRectFilled(label_position, ImVec2(label_position.x + extent.x, label_position.y + extent.y), IM_COL32(0, 0, 0, 190));
      draw->AddText(label_position, color, label.c_str());
    }
  }

  Mat4 camera_mvp() const {
    const float cp = std::cos(camera_pitch);
    const Vec3 eye{
        camera_target.x + camera_distance * cp * std::cos(camera_yaw),
        camera_target.y + camera_distance * cp * std::sin(camera_yaw),
        camera_target.z + camera_distance * std::sin(camera_pitch)};
    const Mat4 view = look_at(eye, camera_target, {0.0F, 0.0F, 1.0F});
    const Mat4 projection = perspective(
        55.0F * kPi / 180.0F,
        static_cast<float>(world_width()) / static_cast<float>(framebuffer_height),
        0.01F, 1000.0F);
    return multiply(projection, view);
  }

  Vec3 axis_marker_direction() const {
    if (axis_marker.axis == 0) return {1.0F, 0.0F, 0.0F};
    if (axis_marker.axis == 1) return {0.0F, 1.0F, 0.0F};
    return {0.0F, 0.0F, 1.0F};
  }

  static Vec3 pose_marker_position(const std::array<float, 16>& transform) {
    return {transform[3], transform[7], transform[11]};
  }

  static Vec3 pose_marker_axis(const std::array<float, 16>& transform,
                               int axis) {
    return {transform[axis], transform[4 + axis], transform[8 + axis]};
  }

  static Vec3 pose_marker_point(const std::array<float, 16>& transform,
                                Vec3 local) {
    Vec3 world = pose_marker_position(transform);
    world = world + pose_marker_axis(transform, 0) * local.x;
    world = world + pose_marker_axis(transform, 1) * local.y;
    return world + pose_marker_axis(transform, 2) * local.z;
  }

  Vec3 pose_marker_ring_point(const std::array<float, 16>& transform,
                              int axis, float angle) const {
    const float radius = pose_marker.size * 0.72F;
    const float cosine = std::cos(angle) * radius;
    const float sine = std::sin(angle) * radius;
    if (axis == 0) return pose_marker_point(transform, {0.0F, cosine, sine});
    if (axis == 1) return pose_marker_point(transform, {sine, 0.0F, cosine});
    return pose_marker_point(transform, {cosine, sine, 0.0F});
  }

  std::optional<std::array<float, 2>> project_to_window(Vec3 point) const {
    const Mat4 mvp = camera_mvp();
    const float clip_x = mvp.m[0] * point.x + mvp.m[4] * point.y +
                         mvp.m[8] * point.z + mvp.m[12];
    const float clip_y = mvp.m[1] * point.x + mvp.m[5] * point.y +
                         mvp.m[9] * point.z + mvp.m[13];
    const float clip_w = mvp.m[3] * point.x + mvp.m[7] * point.y +
                         mvp.m[11] * point.z + mvp.m[15];
    if (!(clip_w > 1.0e-6F)) return std::nullopt;
    return std::array<float, 2>{
        (0.5F * clip_x / clip_w + 0.5F) * static_cast<float>(world_width()),
        (0.5F - 0.5F * clip_y / clip_w) *
            static_cast<float>(framebuffer_height)};
  }

  std::uint32_t pick_token_at(int x, int y_top) const {
    if (framebuffer == 0 || x < 0 || x >= framebuffer_width || y_top < 0 ||
        y_top >= framebuffer_height) {
      return 0;
    }
    std::uint32_t token = 0;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(x, framebuffer_height - 1 - y_top, 1, 1, GL_RED_INTEGER,
                 GL_UNSIGNED_INT, &token);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    return token;
  }

  bool begin_axis_marker_drag(int x, int y) {
    if (!axis_marker_visible || pick_token_at(x, y) != kAxisMarkerToken) {
      return false;
    }
    axis_marker_dragging = true;
    axis_marker_drag_value = axis_marker.position[axis_marker.axis];
    pending_pick.reset();
    return true;
  }

  bool begin_pose_marker_drag(int x, int y) {
    if (!pose_marker_visible) return false;
    const std::uint32_t token = pick_token_at(x, y);
    if (token < kPoseMarkerTokenBase ||
        token >= kPoseMarkerTokenBase + kPoseMarkerHandleCount) {
      return false;
    }
    pose_marker_drag_handle = static_cast<int>(token - kPoseMarkerTokenBase);
    pose_marker_drag_start = pose_marker.world_from_marker;
    pose_marker_drag_accumulator = 0.0F;
    pose_marker_drag_applied = 0.0F;
    pending_pick.reset();
    if (pose_marker_drag_handle < 3) return true;

    const int axis = pose_marker_drag_handle - 3;
    constexpr int samples = 64;
    int closest = 0;
    float closest_distance = std::numeric_limits<float>::max();
    for (int sample = 0; sample < samples; ++sample) {
      const float angle = 2.0F * kPi * static_cast<float>(sample) /
                          static_cast<float>(samples);
      const auto projected = project_to_window(
          pose_marker_ring_point(pose_marker_drag_start, axis, angle));
      if (!projected.has_value()) continue;
      const float dx = (*projected)[0] - static_cast<float>(x);
      const float dy = (*projected)[1] - static_cast<float>(y);
      const float distance = dx * dx + dy * dy;
      if (distance < closest_distance) {
        closest_distance = distance;
        closest = sample;
      }
    }
    const float angle = 2.0F * kPi * static_cast<float>(closest) /
                        static_cast<float>(samples);
    constexpr float angle_probe = 0.03F;
    const auto previous = project_to_window(pose_marker_ring_point(
        pose_marker_drag_start, axis, angle - angle_probe));
    const auto next = project_to_window(pose_marker_ring_point(
        pose_marker_drag_start, axis, angle + angle_probe));
    if (previous.has_value() && next.has_value()) {
      const float tangent_x = (*next)[0] - (*previous)[0];
      const float tangent_y = (*next)[1] - (*previous)[1];
      const float length =
          std::sqrt(tangent_x * tangent_x + tangent_y * tangent_y);
      if (length > 0.5F) {
        pose_marker_rotation_tangent = {tangent_x / length,
                                        tangent_y / length};
        pose_marker_rotation_pixels_per_radian =
            std::max(length / (2.0F * angle_probe), 2.0F);
        return true;
      }
    }
    pose_marker_rotation_tangent = {1.0F, 0.0F};
    pose_marker_rotation_pixels_per_radian = 50.0F;
    return true;
  }

  void drag_axis_marker(int x, int y) {
    const Vec3 position{axis_marker.position[0], axis_marker.position[1],
                        axis_marker.position[2]};
    const Vec3 direction = axis_marker_direction();
    const float probe_distance = std::max(0.05F, axis_marker.size);
    const auto projected_origin = project_to_window(position);
    const auto projected_probe =
        project_to_window(position + direction * probe_distance);
    if (!projected_origin.has_value() || !projected_probe.has_value()) return;
    const float screen_x = (*projected_probe)[0] - (*projected_origin)[0];
    const float screen_y = (*projected_probe)[1] - (*projected_origin)[1];
    const float screen_length_squared = screen_x * screen_x + screen_y * screen_y;
    if (screen_length_squared < 1.0F) return;
    const float mouse_x = static_cast<float>(x - last_mouse_x);
    const float mouse_y = static_cast<float>(y - last_mouse_y);
    const float world_delta =
        (mouse_x * screen_x + mouse_y * screen_y) /
        screen_length_squared * probe_distance;
    axis_marker_drag_value = std::clamp(
        axis_marker_drag_value + world_delta, axis_marker.minimum,
        axis_marker.maximum);
    const float step = axis_marker.step;
    float snapped = axis_marker.minimum +
                    std::round((axis_marker_drag_value - axis_marker.minimum) /
                               step) *
                        step;
    snapped = std::clamp(snapped, axis_marker.minimum, axis_marker.maximum);
    float& current = axis_marker.position[axis_marker.axis];
    if (std::abs(current - snapped) > 0.25F * step) {
      current = snapped;
      pending_axis_marker_value = snapped;
    }
  }

  void drag_pose_marker(int x, int y) {
    const float mouse_x = static_cast<float>(x - last_mouse_x);
    const float mouse_y = static_cast<float>(y - last_mouse_y);
    float step = pose_marker.translation_step;
    if (pose_marker_drag_handle < 3) {
      const int axis = pose_marker_drag_handle;
      const Vec3 position = pose_marker_position(pose_marker_drag_start);
      const Vec3 direction = pose_marker.world_axes ? (axis == 0 ? Vec3{1,0,0} : axis == 1 ? Vec3{0,1,0} : Vec3{0,0,1}) : pose_marker_axis(pose_marker_drag_start, axis);
      const float probe_distance = std::max(0.05F, pose_marker.size);
      const auto projected_origin = project_to_window(position);
      const auto projected_probe =
          project_to_window(position + direction * probe_distance);
      if (!projected_origin.has_value() || !projected_probe.has_value()) return;
      const float screen_x = (*projected_probe)[0] - (*projected_origin)[0];
      const float screen_y = (*projected_probe)[1] - (*projected_origin)[1];
      const float screen_length_squared =
          screen_x * screen_x + screen_y * screen_y;
      if (screen_length_squared < 1.0F) return;
      pose_marker_drag_accumulator +=
          (mouse_x * screen_x + mouse_y * screen_y) /
          screen_length_squared * probe_distance;
    } else {
      step = pose_marker.rotation_step_radians;
      pose_marker_drag_accumulator +=
          (mouse_x * pose_marker_rotation_tangent[0] +
           mouse_y * pose_marker_rotation_tangent[1]) /
          pose_marker_rotation_pixels_per_radian;
    }
    const float snapped =
        std::round(pose_marker_drag_accumulator / step) * step;
    if (std::abs(snapped - pose_marker_drag_applied) <= 0.25F * step) return;
    pose_marker_drag_applied = snapped;
    pose_marker.world_from_marker = pose_marker_drag_start;
    if (pose_marker_drag_handle < 3) {
      const Vec3 start = pose_marker_position(pose_marker_drag_start);
      const int axis = pose_marker_drag_handle;
      const Vec3 direction = pose_marker.world_axes ? (axis == 0 ? Vec3{1,0,0} : axis == 1 ? Vec3{0,1,0} : Vec3{0,0,1}) : pose_marker_axis(pose_marker_drag_start, axis);
      const Vec3 position = start + direction * snapped;
      pose_marker.world_from_marker[3] = position.x;
      pose_marker.world_from_marker[7] = position.y;
      pose_marker.world_from_marker[11] = position.z;
    } else {
      const int axis = pose_marker_drag_handle - 3;
      const float cosine = std::cos(snapped);
      const float sine = std::sin(snapped);
      std::array<float, 9> delta{
          1.0F, 0.0F, 0.0F,
          0.0F, 1.0F, 0.0F,
          0.0F, 0.0F, 1.0F};
      if (axis == 0) {
        delta = {1.0F, 0.0F, 0.0F, 0.0F, cosine, -sine,
                 0.0F, sine, cosine};
      } else if (axis == 1) {
        delta = {cosine, 0.0F, sine, 0.0F, 1.0F, 0.0F,
                 -sine, 0.0F, cosine};
      } else {
        delta = {cosine, -sine, 0.0F, sine, cosine, 0.0F,
                 0.0F, 0.0F, 1.0F};
      }
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          float value = 0.0F;
          for (int inner = 0; inner < 3; ++inner) {
            value += pose_marker_drag_start[row * 4 + inner] *
                     delta[inner * 3 + column];
          }
          pose_marker.world_from_marker[row * 4 + column] = value;
        }
      }
    }
    pending_pose_marker_value = pose_marker.world_from_marker;
  }

  void set_mvp(GLuint program, const Mat4& mvp) {
    glUniformMatrix4fv(glGetUniformLocation(program, "u_mvp"), 1, GL_FALSE,
                       mvp.m.data());
  }

  void draw_robot_instances(const Mat4& mvp, const InteropBuffer& transforms,
                            std::size_t instance_count, float alpha,
                            bool pick_links, std::size_t step_offset = 0,
                            bool preview = false, bool target = false) {
    if (instance_count == 0 || robot_vertex_count == 0 ||
        robot_triangle_count == 0 || robot_link_count == 0) {
      return;
    }
    glUseProgram(robot_program);
    set_mvp(robot_program, mvp);
    glUniform1ui(glGetUniformLocation(robot_program, "u_step_offset"),
                 static_cast<GLuint>(step_offset));
    glUniform1i(glGetUniformLocation(robot_program, "u_preview"), preview);
    glUniform1i(glGetUniformLocation(robot_program, "u_target"), target);
    glUniform1i(glGetUniformLocation(robot_program, "u_joint_focus"), robot_joint_focus);
    glUniform3fv(glGetUniformLocation(robot_program, "u_focus_center"), 1, robot_focus_center.data());
    glUniform1f(glGetUniformLocation(robot_program, "u_focus_radius"), robot_focus_radius);
    glUniform2uiv(glGetUniformLocation(robot_program, "u_focus_links"), 1, robot_focus_links.data());
    glUniform1ui(glGetUniformLocation(robot_program, "u_link_count"),
                 static_cast<GLuint>(robot_link_count));
    glUniform1ui(glGetUniformLocation(robot_program, "u_selected"),
                 selected_token);
    glUniform1f(glGetUniformLocation(robot_program, "u_alpha"), alpha);
    glUniform1i(glGetUniformLocation(robot_program, "u_pick_links"),
                pick_links ? GL_TRUE : GL_FALSE);
    glUniform1i(glGetUniformLocation(robot_program, "u_semantic_view"),
                semantic_view ? GL_TRUE : GL_FALSE);

    glBindBuffer(GL_ARRAY_BUFFER, robot_vertices.gl);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glVertexAttribDivisor(0, 0);
    glBindBuffer(GL_ARRAY_BUFFER, robot_vertex_link_indices.gl);
    glEnableVertexAttribArray(1);
    glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, sizeof(std::uint32_t), nullptr);
    glVertexAttribDivisor(1, 0);
    if (robot_has_vertex_color) {
      glBindBuffer(GL_ARRAY_BUFFER, robot_vertex_colors.gl);
      glEnableVertexAttribArray(2);
      glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                            4 * sizeof(std::uint8_t), nullptr);
    } else {
      glDisableVertexAttribArray(2);
      glVertexAttrib4f(2, 0.72F, 0.75F, 0.78F, 1.0F);
    }
    glVertexAttribDivisor(2, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, transforms.gl);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, robot_indices.gl);
    glDrawElementsInstanced(
        GL_TRIANGLES, static_cast<GLsizei>(robot_triangle_count * 3U),
        GL_UNSIGNED_INT, nullptr, static_cast<GLsizei>(instance_count));
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
  }

  void draw_axis_marker(const Mat4& mvp) {
    if (!axis_marker_visible) return;
    constexpr std::array<std::array<float, 3>, 3> colors{{
        {0.95F, 0.24F, 0.22F},
        {0.463F, 0.725F, 0.00F},
        {0.20F, 0.55F, 1.00F},
    }};
    auto color = colors[static_cast<std::size_t>(axis_marker.axis)];
    if (axis_marker_dragging) {
      for (float& channel : color) channel = std::min(1.0F, channel + 0.18F);
    }
    glUseProgram(axis_marker_program);
    set_mvp(axis_marker_program, mvp);
    glUniform3f(glGetUniformLocation(axis_marker_program, "u_position"),
                axis_marker.position[0], axis_marker.position[1],
                axis_marker.position[2]);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_axis"),
                axis_marker.axis);
    glUniform1f(glGetUniformLocation(axis_marker_program, "u_size"),
                axis_marker.size);
    glUniform1ui(glGetUniformLocation(axis_marker_program, "u_token"),
                 kAxisMarkerToken);

    // The handle stays visible over the slice so it remains easy to acquire in
    // dense maps. Only the color attachment blends; the ID remains exact.
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glEnablei(GL_BLEND, 0);
    glDisablei(GL_BLEND, 1);
    glBlendFunci(0, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_part"), 0);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_round_point"),
                GL_FALSE);
    glUniform4f(glGetUniformLocation(axis_marker_program, "u_color"),
                color[0], color[1], color[2], 0.18F);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDisablei(GL_BLEND, 0);
    glUniform4f(glGetUniformLocation(axis_marker_program, "u_color"),
                color[0], color[1], color[2], 1.0F);
    glLineWidth(3.0F);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_part"), 1);
    glDrawArrays(GL_LINE_LOOP, 0, 4);
    glLineWidth(5.0F);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_part"), 2);
    glDrawArrays(GL_LINES, 0, 2);
    glLineWidth(1.0F);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_round_point"),
                GL_TRUE);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_part"), 4);
    glDrawArrays(GL_POINTS, 0, 2);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_part"), 3);
    glDrawArrays(GL_POINTS, 0, 1);
    glUniform1i(glGetUniformLocation(axis_marker_program, "u_round_point"),
                GL_FALSE);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
  }

  void draw_pose_marker(const Mat4& mvp) {
    if (!pose_marker_visible) return;
    constexpr std::array<std::array<float, 3>, 3> colors{{
        {0.95F, 0.24F, 0.22F},
        {0.463F, 0.725F, 0.00F},
        {0.20F, 0.55F, 1.00F},
    }};
    std::array<float, 16> column_major{};
    for (int row = 0; row < 4; ++row) {
      for (int column = 0; column < 4; ++column) {
        column_major[column * 4 + row] =
            pose_marker.world_from_marker[row * 4 + column];
      }
    }
    glUseProgram(pose_marker_program);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_world_axes"), pose_marker.world_axes);
    set_mvp(pose_marker_program, mvp);
    glUniformMatrix4fv(
        glGetUniformLocation(pose_marker_program, "u_world_from_marker"),
        1, GL_FALSE, column_major.data());
    glUniform1f(glGetUniformLocation(pose_marker_program, "u_size"),
                pose_marker.size);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisablei(GL_BLEND, 0);
    glDisablei(GL_BLEND, 1);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"),
                GL_FALSE);

    glLineWidth(4.0F);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 0);
    for (int axis = 0; pose_marker.rotation_enabled && axis < 3; ++axis) {
      auto color = colors[static_cast<std::size_t>(axis)];
      if (pose_marker_drag_handle == axis + 3) {
        for (float& channel : color) channel = std::min(1.0F, channel + 0.18F);
      }
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_axis"), axis);
      glUniform1ui(glGetUniformLocation(pose_marker_program, "u_token"),
                   kPoseMarkerTokenBase + 3U + static_cast<unsigned>(axis));
      glUniform4f(glGetUniformLocation(pose_marker_program, "u_color"),
                  color[0], color[1], color[2], 0.92F);
      glDrawArrays(GL_LINE_LOOP, 0, 64);
    }

    glLineWidth(6.0F);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 1);
    for (int axis = 0; axis < 3; ++axis) {
      auto color = colors[static_cast<std::size_t>(axis)];
      if (pose_marker_drag_handle == axis) {
        for (float& channel : color) channel = std::min(1.0F, channel + 0.18F);
      }
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_axis"), axis);
      glUniform1ui(glGetUniformLocation(pose_marker_program, "u_token"),
                   kPoseMarkerTokenBase + static_cast<unsigned>(axis));
      glUniform4f(glGetUniformLocation(pose_marker_program, "u_color"),
                  color[0], color[1], color[2], 1.0F);
      glDrawArrays(GL_LINES, 0, 2);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 2);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"),
                  GL_TRUE);
      glDrawArrays(GL_POINTS, 0, 1);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"), GL_FALSE);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 4);
      glDrawArrays(GL_TRIANGLES, 0, 6);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 1);
      glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"),
                  GL_FALSE);
    }
    glLineWidth(1.0F);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_part"), 3);
    glUniform1ui(glGetUniformLocation(pose_marker_program, "u_token"), 0U);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"),
                GL_TRUE);
    glUniform4f(glGetUniformLocation(pose_marker_program, "u_color"),
                0.92F, 0.95F, 0.98F, 1.0F);
    glDrawArrays(GL_POINTS, 0, 1);
    glUniform1i(glGetUniformLocation(pose_marker_program, "u_round_point"),
                GL_FALSE);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
  }

  void draw_world() {
    if (grid_dirty) create_grid();
    const int width = world_width();
    glViewport(0, 0, width, framebuffer_height);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    const Mat4 mvp = camera_mvp();

    glUseProgram(grid_program);
    rendered_mvp = mvp;
    rendered_world_width = width;
    rendered_world_height = framebuffer_height;
    set_mvp(grid_program, mvp);
    glBindVertexArray(grid_vao);
    if (grid_visible) glDrawArrays(GL_LINES, 0, grid_vertices);
    if (world_bounds && world_bounds_visible) {
      glLineWidth(4.0F);
      glDrawArrays(GL_LINES, grid_vertices, 24);
      glLineWidth(1.0F);
    }
    if (selection_bounds) {
      glLineWidth(3.0F);
      glDrawArrays(GL_LINES, grid_vertices + (world_bounds ? 24 : 0), 24);
      glLineWidth(1.0F);
    }

    glBindVertexArray(draw_vao);
    const auto draw_voxel_layer = [&](const InteropBuffer& positions,
                                      const InteropBuffer& colors,
                                      std::size_t count, bool has_color,
                                      SelectionType selection_type,
                                      const std::array<float, 4>& fallback) {
      if (count == 0) return;
      glUseProgram(voxel_program);
      set_mvp(voxel_program, mvp);
      glUniform4f(glGetUniformLocation(voxel_program, "u_color"),
                  fallback[0], fallback[1], fallback[2], fallback[3]);
      glUniform1ui(glGetUniformLocation(voxel_program, "u_selected"),
                   selected_token);
      glUniform1ui(glGetUniformLocation(voxel_program, "u_selection_type"),
                   static_cast<std::uint32_t>(selection_type));
      glBindBuffer(GL_ARRAY_BUFFER, positions.gl);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(SparseVoxel), nullptr);
      glVertexAttribDivisor(0, 1);
      if (has_color) {
        glBindBuffer(GL_ARRAY_BUFFER, colors.gl);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                              4 * sizeof(std::uint8_t), nullptr);
      } else {
        glDisableVertexAttribArray(1);
        glVertexAttrib4f(1, fallback[0], fallback[1], fallback[2], -1.0F);
      }
      glVertexAttribDivisor(1, 1);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 36,
                            static_cast<GLsizei>(count));
      glVertexAttribDivisor(0, 0);
      glVertexAttribDivisor(1, 0);
    };
    draw_voxel_layer(voxels, voxel_colors, voxel_count, voxel_has_color,
                     SelectionType::Voxel,
                     {0.2F, 0.55F, 0.95F, 1.0F});
    draw_voxel_layer(esdf_slice_voxels, esdf_slice_colors, esdf_slice_count,
                     esdf_slice_has_color, SelectionType::EsdfVoxel,
                     {0.95F, 0.8F, 0.18F, 1.0F});

    if (point_count > 0) {
      glUseProgram(point_program);
      set_mvp(point_program, mvp);
      glUniform1f(glGetUniformLocation(point_program, "u_point_size"),
                  config.point_size);
      glUniform1ui(glGetUniformLocation(point_program, "u_selected"),
                   selected_token);
      glUniform1i(glGetUniformLocation(point_program, "u_semantic_view"),
                  semantic_view ? GL_TRUE : GL_FALSE);
      glBindBuffer(GL_ARRAY_BUFFER, point_positions.gl);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
      if (point_has_color) {
        glBindBuffer(GL_ARRAY_BUFFER, point_colors.gl);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                              4 * sizeof(std::uint8_t), nullptr);
      } else {
        glDisableVertexAttribArray(1);
        glVertexAttrib4f(1, 0.12F, 0.15F, 0.18F, 1.0F);
      }
      glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(point_count));
    }

    if (mesh_instance_count > 0 && mesh_vertex_count > 0 &&
        mesh_triangle_count > 0) {
      glUseProgram(mesh_program);
      set_mvp(mesh_program, mvp);
      glUniform1ui(glGetUniformLocation(mesh_program, "u_selected"),
                   selected_token);
      glBindBuffer(GL_ARRAY_BUFFER, mesh_vertices.gl);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
      glVertexAttribDivisor(0, 0);
      glBindBuffer(GL_ARRAY_BUFFER, mesh_transforms.gl);
      for (GLuint row = 0; row < 3; ++row) {
        const GLuint attribute = row + 1;
        glEnableVertexAttribArray(attribute);
        glVertexAttribPointer(
            attribute, 4, GL_FLOAT, GL_FALSE, 16 * sizeof(float),
            reinterpret_cast<void*>(static_cast<std::size_t>(row) * 4U *
                                    sizeof(float)));
        glVertexAttribDivisor(attribute, 1);
      }
      if (mesh_has_color) {
        glBindBuffer(GL_ARRAY_BUFFER, mesh_colors.gl);
        glEnableVertexAttribArray(4);
        glVertexAttribPointer(4, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                              4 * sizeof(std::uint8_t), nullptr);
        glVertexAttribDivisor(4, 1);
      } else {
        glDisableVertexAttribArray(4);
        glVertexAttrib4f(4, 0.25F, 0.85F, 0.95F, 1.0F);
      }
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh_indices.gl);
      glDrawElementsInstanced(
          GL_TRIANGLES, static_cast<GLsizei>(mesh_triangle_count * 3U),
          GL_UNSIGNED_INT, nullptr, static_cast<GLsizei>(mesh_instance_count));
      for (GLuint attribute = 1; attribute <= 4; ++attribute) {
        glVertexAttribDivisor(attribute, 0);
      }
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    }

    if (robot_target_visible || robot_trajectory_step_count > 0) {
      glDepthMask(GL_FALSE);
      glEnablei(GL_BLEND, 0);
      glBlendFunci(0, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glDisablei(GL_BLEND, 1);
      glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
      if (robot_target_visible) {
        draw_robot_instances(mvp, robot_target_transforms, 1, 0.55F,
                             false, 0, false, true);
      }
      if (robot_trajectory_step_count > 0 && !robot_preview_times.empty()) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - robot_preview_started).count();
        const double t = std::min(elapsed, robot_preview_times.back());
        const auto next = std::upper_bound(robot_preview_times.begin(),
                                            robot_preview_times.end(), t);
        const auto row = static_cast<std::size_t>(
            std::max<std::ptrdiff_t>(0, next - robot_preview_times.begin() - 1));
        draw_robot_instances(mvp, robot_trajectory_transforms, 1, 0.75F,
                             false, row, true);
      } else if (robot_trajectory_step_count > 0) {
        draw_robot_instances(mvp, robot_trajectory_transforms,
                             robot_trajectory_step_count,
                             robot_trajectory_alpha, false);
      }
      glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      glDisablei(GL_BLEND, 0);
      glDepthMask(GL_TRUE);
    }

    if (robot_state_visible) {
      draw_robot_instances(mvp, robot_state_transforms, 1U, 1.0F, true);
    }
    if (robot_sphere_count > 0) {
      // Opaque sphere surfaces share scene depth with the robot and objects.
      // Keep the existing robot/object selection IDs beneath this overlay.
      glEnable(GL_DEPTH_TEST);
      glDepthMask(GL_TRUE);
      glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
      glUseProgram(sphere_program);
      set_mvp(sphere_program, mvp);
      glUniformMatrix4fv(glGetUniformLocation(sphere_program, "u_world"),
                         1, GL_TRUE, sphere_world.data());
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, robot_spheres.gl);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 16 * 32 * 6,
                            static_cast<GLsizei>(robot_sphere_count));
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
      glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      glDepthMask(GL_TRUE);
      glEnable(GL_DEPTH_TEST);
    }

    if (box_3d_count > 0) {
      glUseProgram(box_program);
      set_mvp(box_program, mvp);
      glUniform1ui(glGetUniformLocation(box_program, "u_selected"), selected_token);
      glUniform1i(glGetUniformLocation(box_program, "u_semantic_view"),
                  semantic_view ? GL_TRUE : GL_FALSE);
      glBindBuffer(GL_ARRAY_BUFFER, boxes_3d.gl);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Box3D), nullptr);
      glVertexAttribDivisor(0, 1);
      glEnableVertexAttribArray(1);
      glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Box3D),
                            reinterpret_cast<void*>(3 * sizeof(float)));
      glVertexAttribDivisor(1, 1);
      glEnableVertexAttribArray(2);
      glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(Box3D),
                            reinterpret_cast<void*>(6 * sizeof(float)));
      glVertexAttribDivisor(2, 1);
      if (box_3d_has_color) {
        glBindBuffer(GL_ARRAY_BUFFER, box_3d_colors.gl);
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                              4 * sizeof(std::uint8_t), nullptr);
        glVertexAttribDivisor(3, 1);
      } else {
        glDisableVertexAttribArray(3);
        glVertexAttrib4f(3, kDetectionBoxColor[0], kDetectionBoxColor[1],
                         kDetectionBoxColor[2], 1.0F);
      }

      glEnablei(GL_BLEND, 0);
      glDisablei(GL_BLEND, 1);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glUniform1i(glGetUniformLocation(box_program, "u_wire"), GL_FALSE);
      glUniform1f(glGetUniformLocation(box_program, "u_alpha"), 0.16F);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 36,
                            static_cast<GLsizei>(box_3d_count));
      glDisablei(GL_BLEND, 0);

      glLineWidth(4.0F);
      glUniform1i(glGetUniformLocation(box_program, "u_wire"), GL_TRUE);
      glUniform1f(glGetUniformLocation(box_program, "u_alpha"), 1.0F);
      glDrawArraysInstanced(GL_LINES, 0, 24,
                            static_cast<GLsizei>(box_3d_count));
      glLineWidth(1.0F);
      for (GLuint attribute = 0; attribute < 4; ++attribute) {
        glVertexAttribDivisor(attribute, 0);
      }
    }
    draw_axis_marker(mvp);
    draw_pose_marker(mvp);
    glBindVertexArray(0);
  }

  void draw_image() {
    if (image.gl == 0) return;
    const ImageRect rect = image_rect();
    constexpr int border_width = 4;
    const int border_x = std::max(0, rect.x - border_width);
    const int border_y = std::max(0, rect.y - border_width);
    const int border_right =
        std::min(framebuffer_width, rect.x + rect.width + border_width);
    const int border_top =
        std::min(framebuffer_height, rect.y + rect.height + border_width);
    const GLfloat border_color[4] = {0.055F, 0.06F, 0.07F, 1.0F};
    const GLuint clear_id = 0;
    glEnable(GL_SCISSOR_TEST);
    glScissor(border_x, border_y, border_right - border_x,
              border_top - border_y);
    glClearBufferfv(GL_COLOR, 0, border_color);
    glClearBufferuiv(GL_COLOR, 1, &clear_id);
    glDisable(GL_SCISSOR_TEST);
    glViewport(rect.x, rect.y, rect.width, rect.height);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glBindVertexArray(draw_vao);

    glUseProgram(image_program);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, image.gl);
    glUniform1i(glGetUniformLocation(image_program, "u_image"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, mask.gl);
    glUniform1i(glGetUniformLocation(image_program, "u_mask"), 1);
    const bool compatible_mask = mask.gl != 0 && mask.width == image.width &&
                                 mask.height == image.height;
    glUniform1i(glGetUniformLocation(image_program, "u_has_mask"),
                compatible_mask ? GL_TRUE : GL_FALSE);
    glUniform1ui(glGetUniformLocation(image_program, "u_selected"), selected_token);
    glUniform1f(glGetUniformLocation(image_program, "u_mask_alpha"), mask_alpha);
    glUniform1ui(glGetUniformLocation(image_program, "u_robot_mask_label"), robot_mask_label);
    glUniform1ui(glGetUniformLocation(image_program, "u_label_offset"), mask_label_offset);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    if (box_2d_count > 0) {
      glUseProgram(box2d_program);
      glUniform2f(glGetUniformLocation(box2d_program, "u_image_size"),
                  static_cast<float>(image.width), static_cast<float>(image.height));
      glUniform1ui(glGetUniformLocation(box2d_program, "u_selected"),
                   selected_token);
      glUniform1i(glGetUniformLocation(box2d_program, "u_semantic_view"),
                  semantic_view ? GL_TRUE : GL_FALSE);
      glUniform1f(glGetUniformLocation(box2d_program, "u_line_alpha"), mask_alpha);
      glEnablei(GL_BLEND, 0);
      glBlendFunci(0, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glDisablei(GL_BLEND, 1);
      glBindBuffer(GL_ARRAY_BUFFER, boxes_2d.gl);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(Box2D), nullptr);
      glVertexAttribDivisor(0, 1);
      if (box_2d_has_color) {
        glBindBuffer(GL_ARRAY_BUFFER, box_2d_colors.gl);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE,
                              4 * sizeof(std::uint8_t), nullptr);
        glVertexAttribDivisor(1, 1);
      } else {
        glDisableVertexAttribArray(1);
        glVertexAttrib4f(1, kDetectionBoxColor[0], kDetectionBoxColor[1],
                         kDetectionBoxColor[2], 1.0F);
      }
      glLineWidth(3.0F);
      glDrawArraysInstanced(GL_LINES, 0, 8,
                            static_cast<GLsizei>(box_2d_count));
      glLineWidth(1.0F);
      glVertexAttribDivisor(0, 0);
      glVertexAttribDivisor(1, 0);
      glDisablei(GL_BLEND, 0);
    }
    glBindVertexArray(0);
  }

  UiControl* find_ui_control(const std::string& key) {
    const auto found = std::find_if(
        ui_controls.begin(), ui_controls.end(),
        [&key](const UiControl& control) { return control.key == key; });
    return found == ui_controls.end() ? nullptr : &*found;
  }

  const UiControl* find_ui_control(const std::string& key) const {
    const auto found = std::find_if(
        ui_controls.begin(), ui_controls.end(),
        [&key](const UiControl& control) { return control.key == key; });
    return found == ui_controls.end() ? nullptr : &*found;
  }

  UiControl& require_ui_control(const std::string& key, UiKind kind) {
    UiControl* control = find_ui_control(key);
    if (control == nullptr) {
      throw std::out_of_range("unknown UI control key: " + key);
    }
    if (control->kind != kind) {
      throw std::invalid_argument("UI control has the wrong type: " + key);
    }
    return *control;
  }

  const UiControl& require_ui_control(const std::string& key, UiKind kind) const {
    const UiControl* control = find_ui_control(key);
    if (control == nullptr) {
      throw std::out_of_range("unknown UI control key: " + key);
    }
    if (control->kind != kind) {
      throw std::invalid_argument("UI control has the wrong type: " + key);
    }
    return *control;
  }

  void add_ui_control(UiControl control) {
    if (control.key.empty()) {
      throw std::invalid_argument("UI control key must not be empty");
    }
    if (find_ui_control(control.key) != nullptr) {
      throw std::invalid_argument("duplicate UI control key: " + control.key);
    }
    if (!control.section.empty()) ensure_ui_section(control.section);
    const auto saved = ui_defaults.find(control.key);
    if (saved != ui_defaults.end() && std::isfinite(saved->second)) {
      const double value = saved->second;
      switch (control.kind) {
        case UiKind::Checkbox: control.bool_value = value != 0.; break;
        case UiKind::SliderFloat:
          control.float_value = static_cast<float>(std::clamp(value,
              double(control.float_minimum), double(control.float_maximum))); break;
        case UiKind::SliderInt:
          control.int_value = static_cast<int>(std::clamp(value,
              double(control.int_minimum), double(control.int_maximum))); break;
        case UiKind::Combo:
          control.int_value = static_cast<int>(std::clamp(value, 0.,
              double(std::max(0, int(control.items.size()) - 1)))); break;
        default: break;
      }
    }
    ui_controls.push_back(std::move(control));
  }

  UiSection& ensure_ui_section(const std::string& name) {
    const auto found = std::find_if(
        ui_sections.begin(), ui_sections.end(),
        [&name](const UiSection& section) { return section.name == name; });
    if (found != ui_sections.end()) return *found;
    const std::size_t insertion_order = ui_sections.size();
    ui_sections.push_back(
        {name, "Controls", 1000 + static_cast<int>(insertion_order), true,
         insertion_order});
    return ui_sections.back();
  }

  void configure_ui_section(std::string name, std::string tab, int order,
                            bool initially_open) {
    if (name.empty()) {
      throw std::invalid_argument("UI section name must not be empty");
    }
    if (tab.empty()) {
      throw std::invalid_argument("UI tab name must not be empty");
    }
    UiSection& section = ensure_ui_section(name);
    section.tab = std::move(tab);
    section.order = order;
    section.initially_open = initially_open;
  }

  bool ui_contains(int x, int y) const {
    return !ui_controls.empty() &&
           static_cast<float>(x) >= ui_panel_x &&
           static_cast<float>(x) < ui_panel_x + ui_panel_width &&
           static_cast<float>(y) >= ui_panel_y &&
           static_cast<float>(y) < ui_panel_y + ui_panel_height;
  }

  void draw_ui_control(UiControl& control) {
    if (!control.visible) return;
    ImGui::PushID(control.key.c_str());
    ImGui::BeginDisabled(!control.enabled);
    const auto slider_width = [&control]() {
      const float available = ImGui::GetContentRegionAvail().x;
      const float label_width = ImGui::CalcTextSize(control.label.c_str()).x;
      return std::clamp(
          available - label_width - ImGui::GetStyle().ItemInnerSpacing.x,
          kUiSliderMinimumWidth, kUiSliderMaximumWidth);
    };
    switch (control.kind) {
      case UiKind::Checkbox:
        ImGui::Checkbox(control.label.c_str(), &control.bool_value);
        break;
      case UiKind::SliderFloat:
        ImGui::SetNextItemWidth(slider_width());
        if (ImGui::SliderFloat(control.label.c_str(), &control.float_value,
                               control.float_minimum, control.float_maximum,
                               "%.3f")) {
          const float steps = std::round(
              (control.float_value - control.float_minimum) /
              control.float_step);
          control.float_value = std::clamp(
              control.float_minimum + steps * control.float_step,
              control.float_minimum, control.float_maximum);
        }
        break;
      case UiKind::SliderInt:
        ImGui::SetNextItemWidth(slider_width());
        if (ImGui::SliderInt(control.label.c_str(), &control.int_value,
                             control.int_minimum, control.int_maximum)) {
          const int offset = control.int_value - control.int_minimum;
          control.int_value = std::clamp(
              control.int_minimum +
                  static_cast<int>(std::round(
                      static_cast<float>(offset) /
                      static_cast<float>(control.int_step))) *
                      control.int_step,
              control.int_minimum, control.int_maximum);
        }
        break;
      case UiKind::Combo:
        ImGui::SetNextItemWidth(slider_width());
        if (ImGui::BeginCombo(control.label.c_str(),
                              control.items[control.int_value].c_str())) {
          for (int index = 0; index < static_cast<int>(control.items.size());
               ++index) {
            const bool selected = control.int_value == index;
            if (ImGui::Selectable(control.items[index].c_str(), selected)) {
              control.int_value = index;
            }
            if (selected) ImGui::SetItemDefaultFocus();
          }
          ImGui::EndCombo();
        }
        break;
      case UiKind::Button:
        if (ImGui::Button(control.label.c_str(), ui_profile.empty() ? ImVec2(0,0) : ImVec2(-1,44))) control.button_pending = true;
        break;
      case UiKind::Text:
        if (!control.label.empty()) {
          ImGui::TextDisabled("%s", control.label.c_str());
          if (control.text_value.find('\n') == std::string::npos) {
            ImGui::SameLine();
          }
        }
        ImGui::TextWrapped("%s", control.text_value.c_str());
        break;
    }
    ImGui::EndDisabled();
    ImGui::PopID();
  }

  void draw_ui() {
    if (ui_controls.empty()) return;
    const bool compact = !ui_profile.empty();
    if (compact) {
      ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.F);
      ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 7.F);
      ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(.075F,.09F,.12F,.98F));
    }
    const float panel_width = ui_profile.empty() ? 390.0F * kUiScale : 300.0F;
    constexpr float panel_margin = 10.0F * kUiScale;
    ImGui::SetNextWindowPos(ImVec2(panel_margin, panel_margin),
                            ImGuiCond_Always);
    ImGui::SetNextWindowSize(
        ImVec2(panel_width,
               static_cast<float>(std::max(
                   framebuffer_height - static_cast<int>(2.0F * panel_margin),
                   100))),
        ImGuiCond_Always);
    const ImGuiWindowFlags panel_flags = ImGuiWindowFlags_NoMove |
                                         ImGuiWindowFlags_NoResize |
                                         ImGuiWindowFlags_NoSavedSettings;
    if (ui_font != nullptr) ImGui::PushFont(ui_font);
    const std::string panel_title = config.title + (ui_profile.empty() ? " Debugger" : "");
    const bool expanded = ImGui::Begin(panel_title.c_str(), nullptr, panel_flags);
    const ImVec2 panel_position = ImGui::GetWindowPos();
    const ImVec2 panel_size = ImGui::GetWindowSize();
    ui_panel_x = panel_position.x;
    ui_panel_y = panel_position.y;
    ui_panel_width = panel_size.x;
    ui_panel_height = panel_size.y;
    if (expanded) {
      for (UiControl& control : ui_controls) {
        if (control.section.empty()) draw_ui_control(control);
      }
      std::vector<UiSection*> ordered_sections;
      ordered_sections.reserve(ui_sections.size());
      for (UiSection& section : ui_sections) {
        if (ui_profile.empty() ? section.tab != "Operator" && section.tab != "Region editor" && section.tab != "Drop editor"
                               : section.tab == ui_profile || section.tab == "Safety")
          ordered_sections.push_back(&section);
      }
      std::stable_sort(
          ordered_sections.begin(), ordered_sections.end(),
          [](const UiSection* first, const UiSection* second) {
            if (first->order != second->order) {
              return first->order < second->order;
            }
            return first->insertion_order < second->insertion_order;
          });
      std::vector<std::string> tabs;
      for (const UiSection* section : ordered_sections) {
        if (std::find(tabs.begin(), tabs.end(), section->tab) == tabs.end()) {
          tabs.push_back(section->tab);
        }
      }
      if (!ui_profile.empty()) {
        ImGui::BeginChild("Workspace actions", ImVec2(0,-130), false);
        for (const UiSection* section : ordered_sections) {
          if (section->tab == "Safety") continue;
          ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();
          ImGui::TextDisabled("%s", section->name.c_str());
          for (UiControl& control : ui_controls)
            if (control.section == section->name) draw_ui_control(control);
        }
        ImGui::EndChild();
        ImGui::Separator(); ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(.55F,.16F,.20F,1.F));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(.70F,.20F,.25F,1.F));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(.43F,.12F,.16F,1.F));
        for (const UiSection* section : ordered_sections) if (section->tab == "Safety")
          for (UiControl& control : ui_controls) if (control.section == section->name) draw_ui_control(control);
        ImGui::PopStyleColor(3);
      } else if (ImGui::BeginTabBar("ControlTabs",
                             ImGuiTabBarFlags_FittingPolicyResizeDown)) {
        for (const std::string& tab : tabs) {
          if (!ImGui::BeginTabItem(tab.c_str())) continue;
          for (const UiSection* section : ordered_sections) {
            if (section->tab != tab) continue;
            if (ui_heading_font != nullptr) ImGui::PushFont(ui_heading_font);
            const ImGuiTreeNodeFlags flags =
                section->initially_open ? ImGuiTreeNodeFlags_DefaultOpen : 0;
            const bool section_visible =
                ImGui::CollapsingHeader(section->name.c_str(), flags);
            if (ui_heading_font != nullptr) ImGui::PopFont();
            if (!section_visible) continue;
            for (UiControl& control : ui_controls) {
              if (control.section == section->name) draw_ui_control(control);
            }
          }
          ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
      }
    }
    ImGui::End();
    if (ui_font != nullptr) ImGui::PopFont();
    if (compact) { ImGui::PopStyleColor(); ImGui::PopStyleVar(2); }
  }

  void draw_activity_cards() {
    if (activity_cards.empty() || ui_profile.empty()) return;
    const float left = ui_panel_width + 26;
    const float available = std::max(100.F, float(framebuffer_width) - left - 18);
    const float card_width = available / activity_cards.size();
    ImGui::SetNextWindowPos(ImVec2(left, framebuffer_height - 86), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(available, 76), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.F);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(.075F,.09F,.12F,.96F));
    ImGui::Begin("Library activity", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings);
    for (std::size_t i = 0; i < activity_cards.size(); ++i) {
      if (i) ImGui::SameLine();
      ImGui::BeginGroup();
      const bool active = std::chrono::steady_clock::now() - activity_changed[i] < std::chrono::milliseconds(250);
      ImGui::TextColored(active ? ImVec4(.32F,.85F,.78F,1) : ImVec4(.65F,.71F,.8F,1), "%s", activity_cards[i].first.c_str());
      ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + card_width - 24);
      ImGui::TextUnformatted(activity_cards[i].second.c_str());
      ImGui::PopTextWrapPos();
      ImGui::Dummy(ImVec2(card_width - 18, 0));
      ImGui::EndGroup();
    }
    ImGui::End(); ImGui::PopStyleColor(); ImGui::PopStyleVar();
  }

  void draw_world_labels() const {
    if (world_labels.empty() && status_label.text.empty()) return;
    const Mat4 mvp = camera_mvp();
    ImDrawList* draw_list = ImGui::GetBackgroundDrawList();
    std::vector<ImVec4> occupied;
    const auto overlaps = [](const ImVec4& first, const ImVec4& second) {
      return first.x < second.z && first.z > second.x &&
             first.y < second.w && first.w > second.y;
    };
    for (std::size_t index = 0; index <= world_labels.size(); ++index) {
      const WorldLabel& label = index == 0 ? status_label : world_labels[index - 1];
      if (label.text.empty()) continue;
      const float x = label.position[0];
      const float y = label.position[1];
      const float z = label.position[2];
      const float clip_x = mvp.m[0] * x + mvp.m[4] * y + mvp.m[8] * z + mvp.m[12];
      const float clip_y = mvp.m[1] * x + mvp.m[5] * y + mvp.m[9] * z + mvp.m[13];
      const float clip_z = mvp.m[2] * x + mvp.m[6] * y + mvp.m[10] * z + mvp.m[14];
      const float clip_w = mvp.m[3] * x + mvp.m[7] * y + mvp.m[11] * z + mvp.m[15];
      if (clip_w <= 0.0F && index != 0) continue;
      if (index == 0) {
        // A large, calm task badge. Keep it visible when the robot anchor is
        // outside a close-up camera view; detection labels keep their own style.
        constexpr float size = 32.0F;
        const ImVec2 extent = status_font->CalcTextSizeA(size, FLT_MAX, 0, label.text.c_str());
        const float width = static_cast<float>(world_width());
        const float height = static_cast<float>(framebuffer_height);
        float cx = width * .5F, cy = 52.0F;
        if (clip_w > 0 && std::abs(clip_x / clip_w) < .85F &&
            std::abs(clip_y / clip_w) < .85F) {
          cx = (clip_x / clip_w * .5F + .5F) * width;
          cy = (.5F - clip_y / clip_w * .5F) * height - 26.0F;
        }
        const float half_width = extent.x * .5F + 22.0F;
        const float half_height = extent.y * .5F + 14.0F;
        cx = std::clamp(cx, half_width + 12.0F, std::max(half_width + 12.0F, width - half_width - 12.0F));
        cy = std::clamp(cy, half_height + 12.0F, std::max(half_height + 12.0F, height - half_height - 12.0F));
        const ImVec2 a(cx - half_width, cy - half_height), b(cx + half_width, cy + half_height);
        auto* overlay = ImGui::GetForegroundDrawList();
        overlay->AddRectFilled(ImVec2(a.x, a.y + 3), ImVec2(b.x, b.y + 3), IM_COL32(0,0,0,40), 12.0F);
        overlay->AddRectFilled(a, b, IM_COL32(30,32,36,238), 12.0F);
        overlay->AddRect(a, b, IM_COL32(255,255,255,45), 12.0F);
        overlay->AddText(status_font, size, ImVec2(cx - extent.x*.5F, cy - extent.y*.5F),
                         IM_COL32(245,246,248,255), label.text.c_str());
        occupied.emplace_back(a.x, a.y, b.x, b.y);
        continue;
      }
      const float ndc_x = clip_x / clip_w;
      const float ndc_y = clip_y / clip_w;
      const float ndc_z = clip_z / clip_w;
      if (std::abs(ndc_x) > 1.0F || std::abs(ndc_y) > 1.0F ||
          ndc_z < -1.0F || ndc_z > 1.0F) {
        continue;
      }
      const ImVec2 text_size = ImGui::CalcTextSize(label.text.c_str());
      ImVec2 text_position{
          (ndc_x * 0.5F + 0.5F) * static_cast<float>(world_width()) -
              0.5F * text_size.x,
          (0.5F - ndc_y * 0.5F) * static_cast<float>(framebuffer_height) -
              text_size.y - 5.0F};
      text_position.x = std::clamp(
          text_position.x, 6.0F,
          std::max(6.0F, static_cast<float>(framebuffer_width) - text_size.x -
                             6.0F));
      text_position.y = std::clamp(
          text_position.y, 6.0F,
          std::max(6.0F, static_cast<float>(framebuffer_height) - text_size.y -
                             6.0F));
      const ImVec4 bounds{text_position.x - 6.0F, text_position.y - 3.0F,
                          text_position.x + text_size.x + 6.0F,
                          text_position.y + text_size.y + 3.0F};
      const ImVec4 panel_bounds{ui_panel_x, ui_panel_y,
                                ui_panel_x + ui_panel_width,
                                ui_panel_y + ui_panel_height};
      if (ui_panel_width > 0.0F && ui_panel_height > 0.0F &&
          overlaps(bounds, panel_bounds)) {
        continue;
      }
      if (image.gl != 0) {
        const ImageRect rect = image_rect();
        const float image_top =
            static_cast<float>(framebuffer_height - rect.y - rect.height);
        const float image_bottom =
            static_cast<float>(framebuffer_height - rect.y);
        const ImVec4 image_bounds{static_cast<float>(rect.x), image_top,
                                  static_cast<float>(rect.x + rect.width),
                                  image_bottom};
        if (overlaps(bounds, image_bounds)) continue;
      }
      if (std::any_of(occupied.begin(), occupied.end(),
                      [&bounds, &overlaps](const ImVec4& other) {
                        return overlaps(bounds, other);
                      })) {
        continue;
      }
      occupied.push_back(bounds);
      draw_list->AddRectFilled(
          ImVec2(bounds.x, bounds.y), ImVec2(bounds.z, bounds.w),
          IM_COL32(17, 22, 29, 220), 4.0F);
      draw_list->AddRect(ImVec2(bounds.x, bounds.y),
                         ImVec2(bounds.z, bounds.w),
                         IM_COL32(255, 255, 255, 38), 4.0F);
      draw_list->AddText(text_position, IM_COL32(255, 255, 255, 255),
                         label.text.c_str());
    }
  }

  void draw_joint_telemetry() {
    if (joint_telemetry.empty() ||
        std::chrono::steady_clock::now() - telemetry_updated > std::chrono::milliseconds(500)) return;
    std::vector<const JointTelemetry*> rows;
    for (const auto& joint : joint_telemetry) {
      if (joint.velocity_unit == "rad/s" && rows.size() < 6) rows.push_back(&joint);
    }
    if (rows.empty()) return;

    // Screen-space panel above the image inset; no FK or GPU readback needed.
    constexpr float scale = 1.15F;
    constexpr float font_size = 14.0F * scale;
    const auto rect = image_rect();
    const float width = std::min(440.0F * scale, static_cast<float>(framebuffer_width) - 32.0F);
    constexpr float height = 268.0F * scale;
    if (width < 280 * scale || framebuffer_height < height + 32) return;
    const float left = framebuffer_width - 16.0F - width;
    const float image_top = image.gl != 0
        ? static_cast<float>(framebuffer_height - rect.y - rect.height)
        : static_cast<float>(framebuffer_height - 16);
    const float top = std::max(16.0F, image_top - height - 8.0F);
    auto* draw = ImGui::GetBackgroundDrawList();
    auto* font = ImGui::GetFont();
    const auto text = [&](float x, float y, const std::string& label,
                          ImU32 color = IM_COL32(225,228,233,255)) {
      draw->AddText(font, font_size, ImVec2(x,y), color, label.c_str());
    };
    const auto number = [](float value, int precision) {
      std::ostringstream out;
      out << std::fixed << std::setprecision(precision) << value;
      return out.str();
    };
    draw->AddRectFilled(ImVec2(left,top), ImVec2(left+width,top+height),
                        IM_COL32(25,27,31,245), 8 * scale);
    const float column = (width - 52.0F * scale) * .5F;
    text(left+40*scale, top+10*scale, "Torque (Nm)");
    text(left+40*scale+column, top+10*scale, "Velocity (rad/s)");
    text(left+12*scale, top+height-20*scale, "Fill: measured   |   Tick: torque command",
         IM_COL32(165,172,182,255));

    const auto bar = [&](float x, float y, float value, float limit,
                         int precision, const float* command) {
      const float right = x + column - 12 * scale;
      const float center = (x+right)*.5F, half = (right-x)*.5F;
      const auto position = [&](float v) {
        return center + half * std::clamp(v/(1.25F*limit), -1.0F, 1.0F);
      };
      const float danger = std::clamp((std::abs(value)/limit - .75F)/.25F, 0.0F, 1.0F);
      const ImU32 color = IM_COL32(static_cast<int>(180+65*danger),
                                  static_cast<int>(185-125*danger),
                                  static_cast<int>(195-135*danger),255);
      const auto label = number(value,precision);
      text(center-font->CalcTextSizeA(font_size,FLT_MAX,0,label.c_str()).x*.5F, y, label, color);
      text(x, y, "-" + number(limit,precision), IM_COL32(135,143,155,255));
      const auto maximum = "+" + number(limit,precision);
      text(right-font->CalcTextSizeA(font_size,FLT_MAX,0,maximum.c_str()).x, y,
           maximum, IM_COL32(135,143,155,255));
      y += 18 * scale;
      draw->AddRectFilled(ImVec2(x,y),ImVec2(right,y+9*scale),IM_COL32(60,64,72,255),2*scale);
      const float end = position(value);
      draw->AddRectFilled(ImVec2(std::min(center,end),y),
                          ImVec2(std::max(center,end),y+9*scale),color);
      for (float v : {-limit,0.0F,limit}) {
        const float px = position(v);
        draw->AddLine(ImVec2(px,y-2*scale),ImVec2(px,y+11*scale),IM_COL32(135,143,155,255),scale);
      }
      if (command) {
        const float px = position(*command);
        draw->AddLine(ImVec2(px,y-3*scale),ImVec2(px,y+12*scale),IM_COL32(255,255,255,255),2*scale);
      }
    };
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& joint = *rows[i];
      const float y = top + (34 + i*34)*scale;
      text(left+10*scale,y+8*scale,joint.name);
      bar(left+40*scale,y,joint.reported_torque,joint.torque_limit,1,&joint.commanded_torque);
      bar(left+40*scale+column,y,joint.velocity,joint.velocity_limit,2,nullptr);
    }
  }

  void draw_frame(bool present) {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGLUT_NewFrame();
    ImGui::NewFrame();
    ensure_framebuffer();
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    const GLfloat world_color[4] = {image_focused ? .075F : 1.F, image_focused ? .09F : 1.F, image_focused ? .12F : 1.F, 1.F};
    const GLuint clear_id = 0;
    const GLfloat clear_depth = 1.0F;
    glClearBufferfv(GL_COLOR, 0, world_color);
    glClearBufferuiv(GL_COLOR, 1, &clear_id);
    glClearBufferfv(GL_DEPTH, 0, &clear_depth);
    if (!image_focused) draw_world();
    draw_image();
    if (pending_pick.has_value()) {
      const auto [x, y] = *pending_pick;
      pending_pick.reset();
      pick(x, y);
    }

    // Render the overlays into the same texture as the 3D scene. This makes
    // local display, CPU capture, and NVENC capture represent one exact frame.
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glViewport(0, 0, framebuffer_width, framebuffer_height);
    if (!image_focused) draw_world_labels();
    if (ui_profile.empty()) draw_joint_telemetry();
    draw_image_regions();
    draw_ui();
    draw_activity_cards();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    if (present) {
      glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
      glReadBuffer(GL_COLOR_ATTACHMENT0);
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
      glBlitFramebuffer(0, 0, framebuffer_width, framebuffer_height,
                        0, 0, framebuffer_width, framebuffer_height,
                        GL_COLOR_BUFFER_BIT, GL_NEAREST);
      glBindFramebuffer(GL_FRAMEBUFFER, 0);
      glutSwapBuffers();
    } else {
      glBindFramebuffer(GL_FRAMEBUFFER, 0);
      glFlush();
    }
  }

  H264Frame capture_h264(int fps, int bitrate_bps, bool force_idr) {
    if (window == 0 || !open || framebuffer == 0 || color_target == 0) {
      throw std::runtime_error("cannot encode a closed or unrendered viewer");
    }
    if (fps <= 0 || bitrate_bps <= 0) {
      throw std::invalid_argument("H.264 FPS and bitrate must be positive");
    }
    glutSetWindow(window);
    if (!h264_encoder ||
        !h264_encoder->matches(color_target, framebuffer_width,
                               framebuffer_height, fps, bitrate_bps)) {
      h264_encoder = std::make_unique<NvencH264Encoder>(
          color_target, framebuffer_width, framebuffer_height, fps,
          bitrate_bps);
      force_idr = true;
    }
    return h264_encoder->encode(force_idr);
  }

  void capture_rgba(std::uint8_t* destination,
                    std::size_t destination_bytes) const {
    if (window == 0 || !open || framebuffer == 0) {
      throw std::runtime_error("cannot capture a closed or unrendered viewer");
    }
    const std::size_t width = static_cast<std::size_t>(framebuffer_width);
    const std::size_t height = static_cast<std::size_t>(framebuffer_height);
    const std::size_t row_bytes = width * 4U;
    const std::size_t required_bytes = row_bytes * height;
    if (destination == nullptr || destination_bytes < required_bytes) {
      throw std::invalid_argument("RGBA capture destination is too small");
    }

    glutSetWindow(window);
    std::vector<std::uint8_t> bottom_origin(required_bytes);
    GLint previous_pack_alignment = 4;
    GLint previous_read_framebuffer = 0;
    GLint previous_read_buffer = 0;
    glGetIntegerv(GL_PACK_ALIGNMENT, &previous_pack_alignment);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous_read_framebuffer);
    glGetIntegerv(GL_READ_BUFFER, &previous_read_buffer);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, framebuffer_width, framebuffer_height, GL_RGBA,
                 GL_UNSIGNED_BYTE, bottom_origin.data());
    glPixelStorei(GL_PACK_ALIGNMENT, previous_pack_alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, previous_read_framebuffer);
    glReadBuffer(previous_read_buffer);
    for (std::size_t row = 0; row < height; ++row) {
      const std::uint8_t* source =
          bottom_origin.data() + (height - 1U - row) * row_bytes;
      std::memcpy(destination + row * row_bytes, source, row_bytes);
    }
  }

  void zoom(int direction) {
    camera_distance *= std::exp(-0.13F * static_cast<float>(direction));
    camera_distance = std::clamp(camera_distance, 0.02F, 1000.0F);
  }

  void pan(int dx, int dy) {
    const float cp = std::cos(camera_pitch);
    const Vec3 eye{
        camera_target.x + camera_distance * cp * std::cos(camera_yaw),
        camera_target.y + camera_distance * cp * std::sin(camera_yaw),
        camera_target.z + camera_distance * std::sin(camera_pitch)};
    const Vec3 forward = normalize(camera_target - eye);
    const Vec3 side = normalize(cross(forward, {0.0F, 0.0F, 1.0F}));
    const Vec3 camera_up = cross(side, forward);
    constexpr float vertical_fov = 55.0F * kPi / 180.0F;
    const float world_per_pixel =
        2.0F * camera_distance * std::tan(vertical_fov * 0.5F) /
        static_cast<float>(std::max(framebuffer_height, 1));
    camera_target = camera_target - side * (static_cast<float>(dx) * world_per_pixel) +
                    camera_up * (static_cast<float>(dy) * world_per_pixel);
  }

  void pick(int x, int y_top) {
    if (framebuffer == 0 || x < 0 || x >= framebuffer_width || y_top < 0 ||
        y_top >= framebuffer_height) {
      return;
    }
    const int y = framebuffer_height - 1 - y_top;
    std::uint32_t token = 0;
    float depth = 1.0F;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    glReadPixels(x, y, 1, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, &token);
    glReadPixels(x, y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);

    Selection result;
    result.window_x = x;
    result.window_y = y_top;
    result.depth = depth;
    const std::uint32_t kind = token >> kKindShift;
    const std::uint32_t encoded_index = token & kIndexMask;
    if (kind >= static_cast<std::uint32_t>(SelectionType::Point) &&
        kind <= static_cast<std::uint32_t>(SelectionType::EsdfVoxel) &&
        encoded_index != 0) {
      result.type = static_cast<SelectionType>(kind);
      result.index = result.type == SelectionType::Mask2D
                         ? encoded_index
                         : encoded_index - 1U;
      selected_token = token;
    } else {
      selected_token = 0;
    }

    const ImageRect rect = image_rect();
    if (image.gl != 0 && x >= rect.x && x < rect.x + rect.width && y >= rect.y &&
        y < rect.y + rect.height) {
      result.image_x = std::clamp(
          static_cast<int>((static_cast<long long>(x - rect.x) * image.width) /
                           std::max(rect.width, 1)),
          0, image.width - 1);
      const int image_y_from_top = rect.height - 1 - (y - rect.y);
      result.image_y = std::clamp(
          static_cast<int>((static_cast<long long>(image_y_from_top) * image.height) /
                           std::max(rect.height, 1)),
          0, image.height - 1);
    }
    if (result.type != SelectionType::None &&
        result.type != SelectionType::Box2D &&
        result.type != SelectionType::Mask2D && result.image_x < 0 &&
        rendered_world_height == framebuffer_height) {
      result.world_position = detail::unproject(
          rendered_mvp.m, x, y, depth, rendered_world_width, rendered_world_height);
    }
    pending_selection = result;
  }
};

Viewer::Impl* Viewer::Impl::active = nullptr;
bool Viewer::Impl::glut_initialized = false;

Viewer::Viewer(ViewerConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
Viewer::~Viewer() = default;

void Viewer::set_point_cloud(PointCloudView view, cudaStream_t stream) {
  validate_count(view.count, "point cloud");
  if (view.count == 0) {
    clear_point_cloud();
    return;
  }
  impl_->point_positions.upload(view.xyz, view.count * 3U * sizeof(float), stream);
  impl_->point_has_color = view.rgba != nullptr;
  if (impl_->point_has_color) {
    impl_->point_colors.upload(view.rgba,
                               view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->point_count = view.count;
}

void Viewer::set_sparse_voxels(SparseVoxelView view, cudaStream_t stream) {
  validate_count(view.count, "voxel");
  if (view.count == 0) {
    clear_sparse_voxels();
    return;
  }
  impl_->voxels.upload(view.voxels, view.count * sizeof(SparseVoxel), stream);
  impl_->voxel_has_color = view.rgba != nullptr;
  if (impl_->voxel_has_color) {
    impl_->voxel_colors.upload(
        view.rgba, view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->voxel_count = view.count;
}

void Viewer::set_esdf_slice(SparseVoxelView view, cudaStream_t stream) {
  validate_count(view.count, "ESDF slice voxel");
  if (view.count == 0) {
    clear_esdf_slice();
    return;
  }
  impl_->esdf_slice_voxels.upload(
      view.voxels, view.count * sizeof(SparseVoxel), stream);
  impl_->esdf_slice_has_color = view.rgba != nullptr;
  if (impl_->esdf_slice_has_color) {
    impl_->esdf_slice_colors.upload(
        view.rgba, view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->esdf_slice_count = view.count;
}

void Viewer::set_image(ImageView view, cudaStream_t stream) {
  if (view.width <= 0 || view.height <= 0 || view.rgba == nullptr) {
    throw std::invalid_argument("image must have a non-null pointer and positive size");
  }
  impl_->image.ensure(view.width, view.height, GL_RGBA8, GL_RGBA,
                      GL_UNSIGNED_BYTE, 4U, true);
  impl_->image.upload(view.rgba, view.pitch_bytes, stream);
}

void Viewer::set_mask(MaskView view, cudaStream_t stream) {
  if (view.width <= 0 || view.height <= 0 || view.labels == nullptr) {
    throw std::invalid_argument("mask must have a non-null pointer and positive size");
  }
  impl_->mask.ensure(view.width, view.height, GL_R32UI, GL_RED_INTEGER,
                     GL_UNSIGNED_INT, sizeof(std::uint32_t), false);
  impl_->mask.upload(view.labels, view.pitch_bytes, stream);
  impl_->robot_mask_label = view.robot_label;
  impl_->mask_label_offset = view.label_offset;
}

void Viewer::set_boxes_2d(Box2DView view, cudaStream_t stream) {
  validate_count(view.count, "2D box");
  if (view.count == 0) {
    clear_boxes_2d();
    return;
  }
  impl_->boxes_2d.upload(view.boxes, view.count * sizeof(Box2D), stream);
  impl_->box_2d_has_color = view.rgba != nullptr;
  if (impl_->box_2d_has_color) {
    impl_->box_2d_colors.upload(
        view.rgba, view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->box_2d_count = view.count;
}

void Viewer::set_boxes_3d(Box3DView view, cudaStream_t stream) {
  validate_count(view.count, "3D box");
  if (view.count == 0) {
    clear_boxes_3d();
    return;
  }
  impl_->boxes_3d.upload(view.boxes, view.count * sizeof(Box3D), stream);
  impl_->box_3d_has_color = view.rgba != nullptr;
  if (impl_->box_3d_has_color) {
    impl_->box_3d_colors.upload(
        view.rgba, view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->box_3d_count = view.count;
}

DetectionSceneResult Viewer::update_detection_scene(
    DetectionSceneView view, cudaStream_t stream) {
  if (!impl_->detection_scene || !impl_->detection_scene->matches(view)) {
    impl_->detection_scene = std::make_unique<CudaDetectionScene>(
        view.width, view.height, view.detection_capacity, view.roi_width,
        view.roi_height, static_cast<int>(view.cameras.size()));
  }
  impl_->semantic_view = view.semantic_view;
  set_point_size(view.point_size);
  set_mask_alpha(view.mask_alpha);
  PreparedDetectionScene prepared = impl_->detection_scene->prepare(view, stream);
  if (prepared.point_count == 0U) {
    clear_point_cloud();
  } else {
    set_point_cloud(
        PointCloudView{prepared.point_xyz, prepared.point_rgba,
                       prepared.point_count},
        stream);
  }
  if (view.update_image) {
    set_image(ImageView{prepared.image_rgba, prepared.width, prepared.height,
                       static_cast<std::size_t>(prepared.width) * 4U},
              stream);
    set_mask(MaskView{prepared.label_map, prepared.width, prepared.height,
                     static_cast<std::size_t>(prepared.width) *
                         sizeof(std::uint32_t)},
             stream);
    if (prepared.box_count == 0U) {
      clear_boxes_2d();
    } else {
      set_boxes_2d(Box2DView{prepared.boxes_2d, prepared.box_count,
                            view.semantic_view ? prepared.box_colors : nullptr},
                   stream);
    }
  }

  std::vector<DetectionBoxFitResult> fitted_boxes;
  if (prepared.box_fit.count == 0U) {
    clear_boxes_3d();
  } else {
    if (!impl_->box_fitter) {
      impl_->box_fitter = std::make_unique<CudaBoxFitter>(1024U);
    }
    FittedBoxBatch batch =
        impl_->box_fitter->fit(prepared.box_fit, view.semantic_view, stream);
    fitted_boxes = std::move(batch.results);
    if (fitted_boxes.empty()) {
      clear_boxes_3d();
    } else {
      set_boxes_3d(
          Box3DView{batch.device_boxes, fitted_boxes.size(),
                    batch.device_colors},
          stream);
    }
  }
  impl_->detection_scene->set_box_results(fitted_boxes);
  const DetectionSceneResult& result = impl_->detection_scene->result();

  if (view.show_3d_labels && !fitted_boxes.empty()) {
    std::vector<WorldLabel> labels;
    labels.reserve(fitted_boxes.size());
    std::vector<bool> labeled(fitted_boxes.size(), false);
    for (const DetectionSceneObject& object : result.objects) {
      if (object.box_3d_index < 0 ||
          object.box_3d_index >= static_cast<int>(labeled.size()) ||
          labeled[object.box_3d_index]) {
        continue;
      }
      labeled[object.box_3d_index] = true;
      WorldLabel label;
      label.position = {
          object.box_3d.center[0], object.box_3d.center[1],
          object.box_3d.center[2] + object.box_3d.half_extent[2]};
      const char* class_name = "object";
      std::ostringstream text;
      text << class_name << '-' << object.track_id << " (" << std::fixed
           << std::setprecision(2) << object.score << ')';
      label.text = text.str();
      labels.push_back(std::move(label));
    }
    set_world_labels(std::move(labels));
  } else {
    clear_world_labels();
  }

  if (view.focused_track_id < 0) {
    clear_selected();
  } else {
    const auto found = std::find_if(
        result.objects.begin(), result.objects.end(),
        [&view](const DetectionSceneObject& object) {
          return object.track_id == view.focused_track_id;
        });
    if (found == result.objects.end()) {
      clear_selected();
    } else if (found->box_3d_index >= 0) {
      set_selected(SelectionType::Box3D,
                   static_cast<std::uint32_t>(found->box_3d_index));
    } else {
      set_selected(SelectionType::Mask2D,
                   static_cast<std::uint32_t>(found->track_id));
    }
  }
  return result;
}

std::optional<DetectionSceneSelection> Viewer::resolve_detection_selection(
    Selection selection) {
  return impl_->detection_scene
             ? impl_->detection_scene->resolve_selection(selection)
             : std::nullopt;
}

std::optional<DetectionSceneSelection> Viewer::resolve_detection_pixel(
    int x, int y) {
  return impl_->detection_scene ? impl_->detection_scene->resolve_pixel(x, y)
                                : std::nullopt;
}

std::optional<DetectionSceneSelection> Viewer::resolve_detection_track(
    std::int32_t track_id) {
  return impl_->detection_scene
             ? impl_->detection_scene->resolve_track(track_id)
             : std::nullopt;
}

DevicePointView Viewer::detection_points_camera(
    std::int32_t track_id, std::size_t maximum_points, cudaStream_t stream) {
  return impl_->detection_scene
             ? impl_->detection_scene->points_camera(track_id, maximum_points,
                                                     stream)
             : DevicePointView{};
}

void Viewer::set_mesh_geometry(MeshGeometryView view, cudaStream_t stream) {
  if (view.vertex_count == 0 || view.triangle_count == 0) {
    clear_instanced_mesh();
    return;
  }
  if (view.vertex_count > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) ||
      view.triangle_count >
          static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) / 3U) {
    throw std::invalid_argument("mesh geometry exceeds OpenGL draw-count limits");
  }
  impl_->mesh_vertices.upload(view.vertices,
                              view.vertex_count * 3U * sizeof(float), stream);
  impl_->mesh_indices.upload(
      view.triangle_indices,
      view.triangle_count * 3U * sizeof(std::uint32_t), stream);
  impl_->mesh_vertex_count = view.vertex_count;
  impl_->mesh_triangle_count = view.triangle_count;
}

void Viewer::set_mesh_instances(MeshInstanceView view, cudaStream_t stream) {
  validate_count(view.count, "mesh instance");
  if (view.count == 0) {
    impl_->mesh_instance_count = 0;
    impl_->mesh_has_color = false;
    return;
  }
  if (impl_->mesh_vertex_count == 0 || impl_->mesh_triangle_count == 0) {
    throw std::logic_error("set_mesh_geometry must be called before mesh instances");
  }
  impl_->mesh_transforms.upload(view.transforms,
                                view.count * 16U * sizeof(float), stream);
  impl_->mesh_has_color = view.rgba != nullptr;
  if (impl_->mesh_has_color) {
    impl_->mesh_colors.upload(view.rgba,
                              view.count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->mesh_instance_count = view.count;
}

std::vector<std::int32_t> Viewer::set_scored_mesh_instances(
    ScoredMeshInstanceView view, std::size_t maximum_instances,
    float minimum_score, cudaStream_t stream) {
  if (view.count == 0U || maximum_instances == 0U) {
    impl_->mesh_instance_count = 0U;
    impl_->mesh_has_color = false;
    return {};
  }
  if (!impl_->scored_instances ||
      !impl_->scored_instances->can_hold(view.count)) {
    impl_->scored_instances =
        std::make_unique<CudaScoredInstances>(view.count);
  }
  PreparedScoredInstances prepared = impl_->scored_instances->prepare(
      view, maximum_instances, minimum_score, stream);
  if (prepared.source_indices.empty()) {
    impl_->mesh_instance_count = 0U;
    impl_->mesh_has_color = false;
    return {};
  }
  set_mesh_instances(
      MeshInstanceView{prepared.transforms, prepared.colors,
                       prepared.source_indices.size()},
      stream);
  return std::move(prepared.source_indices);
}

void Viewer::set_robot_geometry(RobotGeometryView view, cudaStream_t stream) {
  if (view.vertex_count == 0U && view.triangle_count == 0U &&
      view.link_count == 0U) {
    clear_robot();
    return;
  }
  if (view.vertex_count == 0U || view.triangle_count == 0U ||
      view.link_count == 0U) {
    throw std::invalid_argument(
        "robot geometry requires non-empty vertices, triangles, and links");
  }
  if (view.vertices == nullptr || view.triangle_indices == nullptr ||
      view.vertex_link_indices == nullptr) {
    throw std::invalid_argument(
        "robot geometry requires non-null vertex, triangle, and link buffers");
  }
  if (impl_->robot_vertex_count != 0U) {
    throw std::logic_error(
        "robot geometry is immutable; call clear_robot before replacing it");
  }
  validate_count(view.link_count, "robot link");
  if (view.vertex_count >
          static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) ||
      view.triangle_count >
          static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()) / 3U) {
    throw std::invalid_argument(
        "robot geometry exceeds OpenGL draw-count limits");
  }
  impl_->robot_vertices.upload(
      view.vertices, view.vertex_count * 3U * sizeof(float), stream);
  impl_->robot_indices.upload(
      view.triangle_indices,
      view.triangle_count * 3U * sizeof(std::uint32_t), stream);
  impl_->robot_vertex_link_indices.upload(
      view.vertex_link_indices,
      view.vertex_count * sizeof(std::uint32_t), stream);
  impl_->robot_has_vertex_color = view.vertex_rgba != nullptr;
  if (impl_->robot_has_vertex_color) {
    impl_->robot_vertex_colors.upload(
        view.vertex_rgba,
        view.vertex_count * 4U * sizeof(std::uint8_t), stream);
  }
  impl_->robot_vertex_count = view.vertex_count;
  impl_->robot_triangle_count = view.triangle_count;
  impl_->robot_link_count = view.link_count;
  impl_->joint_telemetry.clear();
}

void Viewer::set_robot_spheres(const float* spheres, std::size_t count,
                               const std::array<float,16>& world,
                               cudaStream_t stream) {
  validate_count(count, "robot sphere");
  if (count > 0) {
    if (!spheres) throw std::invalid_argument("robot spheres require CUDA data");
    impl_->robot_spheres.upload(spheres, count * 4 * sizeof(float), stream);
  }
  impl_->sphere_world = world;
  impl_->robot_sphere_count = count;
}
void Viewer::clear_robot_spheres() { impl_->robot_sphere_count = 0; }

void Viewer::set_robot_joint_telemetry(std::vector<JointTelemetry> telemetry) {
  for (const auto& joint : telemetry) {
    if ((impl_->robot_link_count != 0 && joint.link_index >= impl_->robot_link_count) ||
        joint.name.empty() ||
        !std::isfinite(joint.reported_torque) || !std::isfinite(joint.commanded_torque) ||
        !std::isfinite(joint.velocity) || !std::isfinite(joint.torque_limit) ||
        !std::isfinite(joint.velocity_limit) || joint.torque_limit <= 0 || joint.velocity_limit <= 0)
      throw std::invalid_argument("invalid joint telemetry anchor, values or limits");
  }
  impl_->joint_telemetry = std::move(telemetry);
  impl_->telemetry_updated = std::chrono::steady_clock::now();
}

void Viewer::set_robot_state(RobotStateView view, cudaStream_t stream) {
  if (view.link_count == 0U) {
    clear_robot_state();
    return;
  }
  if (impl_->robot_link_count == 0U) {
    throw std::logic_error(
        "set_robot_geometry must be called before robot state");
  }
  if (view.link_count != impl_->robot_link_count) {
    throw std::invalid_argument("robot state link count does not match geometry");
  }
  if (view.link_transforms == nullptr) {
    throw std::invalid_argument("robot state requires non-null transforms");
  }
  impl_->robot_state_transforms.upload(
      view.link_transforms, view.link_count * 16U * sizeof(float), stream);
  impl_->robot_state_visible = true;
}

void Viewer::set_robot_trajectory(RobotTrajectoryView view,
                                  cudaStream_t stream) {
  if (view.step_count == 0U) {
    clear_robot_trajectory();
    return;
  }
  if (impl_->robot_link_count == 0U) {
    throw std::logic_error(
        "set_robot_geometry must be called before robot trajectory");
  }
  if (view.link_count != impl_->robot_link_count) {
    throw std::invalid_argument(
        "robot trajectory link count does not match geometry");
  }
  if (view.link_transforms == nullptr) {
    throw std::invalid_argument("robot trajectory requires non-null transforms");
  }
  if (view.step_count >
      static_cast<std::size_t>(std::numeric_limits<GLsizei>::max())) {
    throw std::invalid_argument(
        "robot trajectory exceeds OpenGL instance-count limits");
  }
  if (!std::isfinite(view.alpha) || view.alpha < 0.0F || view.alpha > 1.0F) {
    throw std::invalid_argument("robot trajectory alpha must be in [0, 1]");
  }
  impl_->robot_trajectory_transforms.upload(
      view.link_transforms,
      view.step_count * view.link_count * 16U * sizeof(float), stream);
  impl_->robot_trajectory_step_count = view.step_count;
  impl_->robot_trajectory_alpha = view.alpha;
  impl_->robot_preview_times.clear();
}

void Viewer::set_robot_target(RobotStateView view, cudaStream_t stream) {
  if (view.link_count == 0U) {
    clear_robot_target();
    return;
  }
  if (impl_->robot_link_count == 0U || view.link_count != impl_->robot_link_count ||
      view.link_transforms == nullptr) {
    throw std::invalid_argument("Robot target requires transforms matching loaded geometry");
  }
  impl_->robot_target_transforms.upload(
      view.link_transforms, view.link_count * 16U * sizeof(float), stream);
  impl_->robot_target_visible = true;
}

void Viewer::play_robot_trajectory(const std::vector<float>& phase_dt,
                                   std::size_t steps_per_phase) {
  if (phase_dt.empty() || steps_per_phase < 2 ||
      impl_->robot_trajectory_step_count / steps_per_phase != phase_dt.size() ||
      impl_->robot_trajectory_step_count % steps_per_phase != 0)
    throw std::invalid_argument("preview timing must match uploaded trajectory phases");
  std::vector<double> times;
  times.reserve(impl_->robot_trajectory_step_count);
  double start = 0;
  for (float dt : phase_dt) {
    if (!std::isfinite(dt) || dt <= 0)
      throw std::invalid_argument("preview timestep must be finite and positive");
    for (std::size_t row = 0; row < steps_per_phase; ++row)
      times.push_back(start + row * static_cast<double>(dt));
    start = times.back();
  }
  impl_->robot_preview_times = std::move(times);
  impl_->robot_preview_started = std::chrono::steady_clock::now();
}

void Viewer::clear_point_cloud() {
  impl_->point_count = 0;
  impl_->point_has_color = false;
}
void Viewer::clear_sparse_voxels() { impl_->voxel_count = 0; }
void Viewer::clear_esdf_slice() { impl_->esdf_slice_count = 0; }
void Viewer::clear_image() {
  impl_->editing_image_region = -1;
  impl_->image_region_draft.clear();
  impl_->image.destroy();
}
void Viewer::clear_mask() { impl_->mask.destroy(); }
void Viewer::clear_boxes_2d() {
  impl_->box_2d_count = 0;
  impl_->box_2d_has_color = false;
}
void Viewer::clear_boxes_3d() {
  impl_->box_3d_count = 0;
  impl_->box_3d_has_color = false;
}
void Viewer::clear_instanced_mesh() {
  impl_->mesh_vertex_count = 0;
  impl_->mesh_triangle_count = 0;
  impl_->mesh_instance_count = 0;
  impl_->mesh_has_color = false;
}
void Viewer::clear_robot_state() { impl_->robot_state_visible = false; }
void Viewer::clear_robot_target() { impl_->robot_target_visible = false; }
void Viewer::set_robot_joint_focus(std::array<float, 3> center, float radius,
                                  std::size_t parent, std::size_t child) {
  if (!std::isfinite(radius) || radius <= 0 || parent >= impl_->robot_link_count ||
      child >= impl_->robot_link_count ||
      !std::all_of(center.begin(), center.end(), [](float v) { return std::isfinite(v); }))
    throw std::invalid_argument("Joint focus needs a finite center, positive radius and loaded links");
  impl_->robot_focus_center = center;
  impl_->robot_focus_radius = radius;
  impl_->robot_focus_links = {static_cast<GLuint>(parent), static_cast<GLuint>(child)};
  impl_->robot_joint_focus = true;
}
void Viewer::clear_robot_joint_focus() { impl_->robot_joint_focus = false; }
void Viewer::clear_robot_trajectory() {
  impl_->robot_trajectory_step_count = 0U;
  impl_->robot_preview_times.clear();
}
void Viewer::clear_robot() {
  impl_->robot_vertex_count = 0U;
  impl_->robot_triangle_count = 0U;
  impl_->robot_link_count = 0U;
  impl_->robot_has_vertex_color = false;
  clear_robot_state();
  clear_robot_target();
  clear_robot_joint_focus();
  clear_robot_trajectory();
}

void Viewer::configure_ui_section(std::string section, std::string tab,
                                  int order, bool initially_open) {
  impl_->configure_ui_section(std::move(section), std::move(tab), order,
                              initially_open);
}

void Viewer::add_ui_checkbox(std::string key, std::string label,
                             bool initial_value, std::string section) {
  UiControl control;
  control.kind = UiKind::Checkbox;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  control.bool_value = initial_value;
  impl_->add_ui_control(std::move(control));
}

void Viewer::add_ui_slider_float(std::string key, std::string label,
                                 float minimum, float maximum, float step,
                                 float initial_value, std::string section) {
  if (!std::isfinite(minimum) || !std::isfinite(maximum) ||
      !std::isfinite(step) || !std::isfinite(initial_value) ||
      maximum <= minimum || step <= 0.0F || initial_value < minimum ||
      initial_value > maximum) {
    throw std::invalid_argument("invalid floating-point UI slider range");
  }
  UiControl control;
  control.kind = UiKind::SliderFloat;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  control.float_minimum = minimum;
  control.float_maximum = maximum;
  control.float_step = step;
  control.float_value = initial_value;
  impl_->add_ui_control(std::move(control));
}

void Viewer::add_ui_slider_int(std::string key, std::string label,
                               int minimum, int maximum, int step,
                               int initial_value, std::string section) {
  if (maximum < minimum || step <= 0 || initial_value < minimum ||
      initial_value > maximum) {
    throw std::invalid_argument("invalid integer UI slider range");
  }
  UiControl control;
  control.kind = UiKind::SliderInt;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  control.int_minimum = minimum;
  control.int_maximum = maximum;
  control.int_step = step;
  control.int_value = initial_value;
  impl_->add_ui_control(std::move(control));
}

void Viewer::add_ui_combo(std::string key, std::string label,
                          std::vector<std::string> items, int initial_index,
                          std::string section) {
  if (items.empty() || initial_index < 0 ||
      initial_index >= static_cast<int>(items.size()) ||
      std::any_of(items.begin(), items.end(),
                  [](const std::string& item) { return item.empty(); })) {
    throw std::invalid_argument("invalid UI combo items or initial index");
  }
  UiControl control;
  control.kind = UiKind::Combo;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  control.int_value = initial_index;
  control.items = std::move(items);
  impl_->add_ui_control(std::move(control));
}

void Viewer::add_ui_button(std::string key, std::string label,
                           std::string section) {
  UiControl control;
  control.kind = UiKind::Button;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  impl_->add_ui_control(std::move(control));
}

void Viewer::add_ui_text(std::string key, std::string label, std::string value,
                         std::string section) {
  UiControl control;
  control.kind = UiKind::Text;
  control.key = std::move(key);
  control.label = std::move(label);
  control.section = std::move(section);
  control.text_value = std::move(value);
  impl_->add_ui_control(std::move(control));
}

bool Viewer::ui_checkbox(const std::string& key) const {
  return impl_->require_ui_control(key, UiKind::Checkbox).bool_value;
}

std::map<std::string, double> Viewer::ui_values() const {
  std::map<std::string, double> values;
  for (const auto& control : impl_->ui_controls) {
    switch (control.kind) {
      case UiKind::Checkbox: values[control.key] = control.bool_value; break;
      case UiKind::SliderFloat: values[control.key] = control.float_value; break;
      case UiKind::SliderInt:
      case UiKind::Combo: values[control.key] = control.int_value; break;
      default: break;
    }
  }
  values["@camera_x"] = impl_->camera_target.x;
  values["@camera_y"] = impl_->camera_target.y;
  values["@camera_z"] = impl_->camera_target.z;
  values["@camera_distance"] = impl_->camera_distance;
  values["@camera_yaw"] = impl_->camera_yaw;
  values["@camera_pitch"] = impl_->camera_pitch;
  return values;
}

void Viewer::set_ui_defaults(std::map<std::string, double> values) {
  impl_->ui_defaults = std::move(values);
  const auto& saved = impl_->ui_defaults;
  const std::array<const char*, 6> keys{"@camera_x", "@camera_y", "@camera_z",
      "@camera_distance", "@camera_yaw", "@camera_pitch"};
  if (std::all_of(keys.begin(), keys.end(), [&](const char* key) {
        const auto found = saved.find(key);
        return found != saved.end() && std::isfinite(found->second);
      }) && saved.at("@camera_distance") > 0.) {
    set_camera(saved.at(keys[0]), saved.at(keys[1]), saved.at(keys[2]),
               saved.at(keys[3]), saved.at(keys[4]), saved.at(keys[5]));
  }
}

float Viewer::ui_float(const std::string& key) const {
  return impl_->require_ui_control(key, UiKind::SliderFloat).float_value;
}

int Viewer::ui_int(const std::string& key) const {
  return impl_->require_ui_control(key, UiKind::SliderInt).int_value;
}
void Viewer::set_ui_int(const std::string& key, int value) {
  auto& control = impl_->require_ui_control(key, UiKind::SliderInt);
  if (value < control.int_minimum || value > control.int_maximum)
    throw std::out_of_range("UI integer value is out of range: " + key);
  control.int_value = value;
}
void Viewer::set_ui_float(const std::string& key, float value) {
  auto& control = impl_->require_ui_control(key, UiKind::SliderFloat);
  if (!std::isfinite(value) || value < control.float_minimum || value > control.float_maximum)
    throw std::out_of_range("UI float value is out of range: " + key);
  control.float_value = value;
}

int Viewer::ui_combo(const std::string& key) const {
  return impl_->require_ui_control(key, UiKind::Combo).int_value;
}

bool Viewer::consume_ui_button(const std::string& key) {
  UiControl& control = impl_->require_ui_control(key, UiKind::Button);
  const bool result = control.button_pending;
  control.button_pending = false;
  return result;
}

void Viewer::set_ui_combo(const std::string& key, int index) {
  UiControl& control = impl_->require_ui_control(key, UiKind::Combo);
  if (index < 0 || index >= static_cast<int>(control.items.size())) {
    throw std::out_of_range("UI combo index is out of range: " + key);
  }
  control.int_value = index;
}

void Viewer::set_ui_text(const std::string& key, std::string value) {
  impl_->require_ui_control(key, UiKind::Text).text_value = std::move(value);
}

void Viewer::cancel_image_region() {
  impl_->editing_image_region = -1;
  impl_->image_region_draft.clear();
  impl_->drag_region = impl_->drag_vertex = -1;
}
void Viewer::set_ui_profile(std::string profile) { impl_->ui_profile = std::move(profile); }
void Viewer::set_image_focus(bool focused) { impl_->image_focused = focused; }
void Viewer::set_ui_enabled(const std::string& key, bool enabled) {
  auto found = std::find_if(impl_->ui_controls.begin(), impl_->ui_controls.end(), [&](const auto& control) { return control.key == key; });
  if (found == impl_->ui_controls.end()) throw std::invalid_argument("Unknown UI control: " + key);
  found->enabled = enabled;
  if (!enabled) found->button_pending = false;
}
void Viewer::set_ui_visible(const std::string& key, bool visible) {
  auto found = std::find_if(impl_->ui_controls.begin(), impl_->ui_controls.end(), [&](const auto& control) { return control.key == key; });
  if (found == impl_->ui_controls.end()) throw std::invalid_argument("Unknown UI control: " + key);
  found->visible = visible;
  if (!visible) found->button_pending = false;
}
void Viewer::set_activity_cards(std::vector<std::pair<std::string, std::string>> cards) {
  const auto now = std::chrono::steady_clock::now();
  impl_->activity_changed.resize(cards.size());
  for (std::size_t i = 0; i < cards.size(); ++i)
    if (i >= impl_->activity_cards.size() || cards[i] != impl_->activity_cards[i]) impl_->activity_changed[i] = now;
  impl_->activity_cards = std::move(cards);
}

void Viewer::set_point_size(float pixels) {
  if (!(pixels > 0.0F) || !std::isfinite(pixels)) {
    throw std::invalid_argument("point size must be finite and positive");
  }
  impl_->config.point_size = pixels;
}

void Viewer::add_image_region(std::string key, std::string label,
                              int camera_index, int camera_count,
                              std::array<std::uint8_t, 4> color) {
  if (key.empty() || camera_count < 1 || camera_index < 0 || camera_index >= camera_count)
    throw std::invalid_argument("invalid image region key or camera tile");
  for (const auto& region : impl_->image_regions)
    if (region.key == key) throw std::invalid_argument("duplicate image region: " + key);
  impl_->image_regions.push_back({std::move(key), std::move(label), camera_index, camera_count, color});
}

void Viewer::begin_image_region(const std::string& key) {
  impl_->editing_image_region = impl_->image_region_index(key);
  impl_->image_region_draft.clear();
}

void Viewer::reset_image_region(const std::string& key) {
  const int index = impl_->image_region_index(key);
  impl_->image_regions[index].polygon = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
  if (impl_->editing_image_region == index) {
    impl_->editing_image_region = -1;
    impl_->image_region_draft.clear();
  }
}

std::vector<std::array<float, 2>> Viewer::image_region(const std::string& key) const {
  return impl_->image_regions[impl_->image_region_index(key)].polygon;
}

bool Viewer::image_region_editing() const {
  return impl_->editing_image_region >= 0;
}

void Viewer::set_image_region(const std::string& key, std::vector<std::array<float, 2>> polygon) {
  if (polygon.size() < 3 || polygon.size() > 32)
    throw std::invalid_argument("image region needs 3..32 vertices");
  for (const auto& point : polygon) for (float value : point)
    if (!std::isfinite(value) || value < 0 || value > 1)
      throw std::invalid_argument("image region must be finite and normalized");
  reset_image_region(key);
  impl_->image_regions[impl_->image_region_index(key)].polygon = std::move(polygon);
}

void Viewer::set_image_regions_visible(bool visible) {
  impl_->image_regions_visible = visible;
}

void Viewer::set_ui_checkbox(const std::string& key, bool value) {
  impl_->require_ui_control(key, UiKind::Checkbox).bool_value = value;
}

void Viewer::set_mask_alpha(float alpha) {
  if (!std::isfinite(alpha) || alpha < 0.0F || alpha > 1.0F) {
    throw std::invalid_argument("mask alpha must be in [0, 1]");
  }
  impl_->mask_alpha = alpha;
}

void Viewer::set_semantic_view(bool enabled) { impl_->semantic_view = enabled; }
void Viewer::set_world_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum) {
  for (int i = 0; i < 3; ++i)
    if (!std::isfinite(minimum[i]) || !std::isfinite(maximum[i]) || minimum[i] >= maximum[i])
      throw std::invalid_argument("world bounds require finite minimum < maximum");
  impl_->world_bounds = {minimum[0], minimum[1], minimum[2], maximum[0], maximum[1], maximum[2]};
  impl_->grid_dirty = true;
}
void Viewer::set_world_bounds_visible(bool visible) { impl_->world_bounds_visible = visible; }

void Viewer::set_selection_bounds(std::array<float, 3> minimum, std::array<float, 3> maximum) {
  for (int i = 0; i < 3; ++i)
    if (!std::isfinite(minimum[i]) || !std::isfinite(maximum[i]) || minimum[i] >= maximum[i])
      throw std::invalid_argument("selection bounds require finite minimum < maximum");
  impl_->selection_bounds = {minimum[0], minimum[1], minimum[2], maximum[0], maximum[1], maximum[2]};
  impl_->grid_dirty = true;
}

void Viewer::clear_selection_bounds() {
  if (!impl_->selection_bounds) return;
  impl_->selection_bounds.reset();
  impl_->grid_dirty = true;
}
void Viewer::set_grid_visible(bool visible) { impl_->grid_visible = visible; }

void Viewer::set_world_labels(std::vector<WorldLabel> labels) {
  if (labels.size() > 10'000U) {
    throw std::invalid_argument("world label count exceeds 10,000");
  }
  for (const WorldLabel& label : labels) {
    if (!std::all_of(label.position.begin(), label.position.end(),
                     [](float value) { return std::isfinite(value); })) {
      throw std::invalid_argument("world label position is not finite");
    }
  }
  impl_->world_labels = std::move(labels);
}

void Viewer::clear_world_labels() { impl_->world_labels.clear(); }

void Viewer::set_status_label(std::array<float, 3> position, std::string text) {
  for (float value : position) if (!std::isfinite(value))
    throw std::invalid_argument("status label position must be finite");
  impl_->status_label = WorldLabel{position, std::move(text)};
}

void Viewer::set_axis_marker(AxisMarker marker) {
  if (marker.axis < 0 || marker.axis > 2) {
    throw std::invalid_argument("axis marker axis must be 0, 1, or 2");
  }
  const bool finite_position = std::all_of(
      marker.position.begin(), marker.position.end(),
      [](float value) { return std::isfinite(value); });
  if (!finite_position || !std::isfinite(marker.minimum) ||
      !std::isfinite(marker.maximum) || !std::isfinite(marker.step) ||
      !std::isfinite(marker.size)) {
    throw std::invalid_argument("axis marker values must be finite");
  }
  if (marker.minimum > marker.maximum) {
    throw std::invalid_argument(
        "axis marker minimum must not exceed maximum");
  }
  if (!(marker.step > 0.0F) || !(marker.size > 0.0F)) {
    throw std::invalid_argument("axis marker step and size must be positive");
  }
  float& value = marker.position[marker.axis];
  value = marker.minimum +
          std::round((std::clamp(value, marker.minimum, marker.maximum) -
                      marker.minimum) /
                     marker.step) *
              marker.step;
  value = std::clamp(value, marker.minimum, marker.maximum);
  if (impl_->axis_marker_visible &&
      marker.axis != impl_->axis_marker.axis) {
    impl_->axis_marker_dragging = false;
    impl_->pending_axis_marker_value.reset();
  }
  impl_->axis_marker = marker;
  impl_->axis_marker_visible = true;
}

void Viewer::clear_axis_marker() {
  impl_->axis_marker_visible = false;
  impl_->axis_marker_dragging = false;
  impl_->pending_axis_marker_value.reset();
}

std::optional<float> Viewer::poll_axis_marker() {
  std::optional<float> result = impl_->pending_axis_marker_value;
  impl_->pending_axis_marker_value.reset();
  return result;
}

void Viewer::set_pose_marker(PoseMarker marker) {
  const auto& transform = marker.world_from_marker;
  if (!std::all_of(transform.begin(), transform.end(),
                   [](float value) { return std::isfinite(value); }) ||
      !std::isfinite(marker.size) ||
      !std::isfinite(marker.translation_step) ||
      !std::isfinite(marker.rotation_step_radians)) {
    throw std::invalid_argument("pose marker values must be finite");
  }
  if (!(marker.size > 0.0F) || !(marker.translation_step > 0.0F) ||
      !(marker.rotation_step_radians > 0.0F)) {
    throw std::invalid_argument("pose marker size and steps must be positive");
  }
  if (std::abs(transform[12]) > 1.0e-5F ||
      std::abs(transform[13]) > 1.0e-5F ||
      std::abs(transform[14]) > 1.0e-5F ||
      std::abs(transform[15] - 1.0F) > 1.0e-5F) {
    throw std::invalid_argument("pose marker must be a homogeneous transform");
  }
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      float product = 0.0F;
      for (int inner = 0; inner < 3; ++inner) {
        product += transform[inner * 4 + row] *
                   transform[inner * 4 + column];
      }
      const float expected = row == column ? 1.0F : 0.0F;
      if (std::abs(product - expected) > 5.0e-3F) {
        throw std::invalid_argument(
            "pose marker rotation must be orthonormal");
      }
    }
  }
  const float determinant =
      transform[0] * (transform[5] * transform[10] -
                      transform[6] * transform[9]) -
      transform[1] * (transform[4] * transform[10] -
                      transform[6] * transform[8]) +
      transform[2] * (transform[4] * transform[9] -
                      transform[5] * transform[8]);
  if (std::abs(determinant - 1.0F) > 5.0e-3F) {
    throw std::invalid_argument("pose marker rotation must be right-handed");
  }
  // Operator UIs refresh this value every frame. Reapplying the current pose
  // must preserve an in-progress drag and any unconsumed edit event.
  if (impl_->pose_marker_visible &&
      impl_->pose_marker.world_from_marker == marker.world_from_marker &&
      impl_->pose_marker.size == marker.size &&
      impl_->pose_marker.translation_step == marker.translation_step &&
      impl_->pose_marker.rotation_step_radians == marker.rotation_step_radians &&
      impl_->pose_marker.world_axes == marker.world_axes &&
      impl_->pose_marker.rotation_enabled == marker.rotation_enabled) {
    return;
  }
  impl_->pose_marker = marker;
  impl_->pose_marker_visible = true;
  impl_->pose_marker_drag_handle = -1;
  impl_->pending_pose_marker_value.reset();
}

void Viewer::clear_pose_marker() {
  impl_->pose_marker_visible = false;
  impl_->pose_marker_drag_handle = -1;
  impl_->pending_pose_marker_value.reset();
}

std::optional<std::array<float, 16>> Viewer::poll_pose_marker() {
  auto result = impl_->pending_pose_marker_value;
  impl_->pending_pose_marker_value.reset();
  return result;
}

bool Viewer::render(bool present) {
  if (!impl_->open || impl_->window == 0) return false;
  glutSetWindow(impl_->window);
  glutMainLoopEvent();
  if (!impl_->open || impl_->window == 0) return false;
  // Processing a retired FreeGLUT window may change the current GL context.
  glutSetWindow(impl_->window);
  impl_->draw_frame(present);
  return true;
}

bool Viewer::is_open() const { return impl_->open; }
void Viewer::close() { impl_->open = false; }

int Viewer::framebuffer_width() const { return impl_->framebuffer_width; }

int Viewer::framebuffer_height() const { return impl_->framebuffer_height; }

void Viewer::capture_rgba(std::uint8_t* destination,
                          std::size_t destination_bytes) const {
  impl_->capture_rgba(destination, destination_bytes);
}

H264Frame Viewer::capture_h264(int fps, int bitrate_bps, bool force_idr) {
  return impl_->capture_h264(fps, bitrate_bps, force_idr);
}

void Viewer::inject_mouse_move(int x, int y) {
  Impl::motion_callback(x, y);
}

void Viewer::inject_mouse_button(int button, bool pressed, int x, int y) {
  int glut_button = 0;
  switch (button) {
    case 0: glut_button = GLUT_LEFT_BUTTON; break;
    case 1: glut_button = GLUT_MIDDLE_BUTTON; break;
    case 2: glut_button = GLUT_RIGHT_BUTTON; break;
    default: throw std::invalid_argument("mouse button must be 0, 1, or 2");
  }
  Impl::mouse_callback(glut_button, pressed ? GLUT_DOWN : GLUT_UP, x, y);
}

void Viewer::inject_mouse_wheel(int direction, int x, int y) {
  if (direction == 0) return;
  Impl::wheel_callback(0, direction > 0 ? 1 : -1, x, y);
}

void Viewer::inject_key(std::uint8_t key, bool pressed) {
  ImGuiIO& io = ImGui::GetIO();
  const ImGuiKey imgui_key = imgui_key_for_ascii(key);
  if (imgui_key != ImGuiKey_None) io.AddKeyEvent(imgui_key, pressed);
  if (pressed && key >= 32U && key < 127U) io.AddInputCharacter(key);
  if (pressed && !io.WantCaptureKeyboard) impl_->handle_key_press(key);
}

std::optional<Selection> Viewer::poll_selection() {
  std::optional<Selection> result = impl_->pending_selection;
  impl_->pending_selection.reset();
  return result;
}

void Viewer::set_selected(SelectionType type, std::uint32_t index) {
  const std::uint32_t kind = static_cast<std::uint32_t>(type);
  if (type == SelectionType::None ||
      kind > static_cast<std::uint32_t>(SelectionType::EsdfVoxel)) {
    throw std::invalid_argument("selected type must name a selectable primitive");
  }
  const std::uint32_t encoded_index =
      type == SelectionType::Mask2D ? index : index + 1U;
  if (encoded_index == 0 || encoded_index > kIndexMask) {
    throw std::invalid_argument("selected index exceeds the 28-bit picking limit");
  }
  impl_->selected_token = (kind << kKindShift) | encoded_index;
}

void Viewer::clear_selected() { impl_->selected_token = 0; }

void Viewer::set_camera(float target_x, float target_y, float target_z,
                        float distance, float yaw_radians, float pitch_radians) {
  if (!(distance > 0.0F) || !std::isfinite(distance)) {
    throw std::invalid_argument("camera distance must be finite and positive");
  }
  impl_->camera_target = {target_x, target_y, target_z};
  impl_->camera_distance = distance;
  impl_->camera_yaw = yaw_radians;
  impl_->camera_pitch = std::clamp(pitch_radians, -0.49F * kPi, 0.49F * kPi);
}

const char* selection_type_name(SelectionType type) noexcept {
  switch (type) {
    case SelectionType::None: return "none";
    case SelectionType::Point: return "point";
    case SelectionType::Voxel: return "voxel";
    case SelectionType::Box3D: return "box3d";
    case SelectionType::Box2D: return "box2d";
    case SelectionType::Mask2D: return "mask2d";
    case SelectionType::MeshInstance: return "mesh_instance";
    case SelectionType::RobotLink: return "robot_link";
    case SelectionType::EsdfVoxel: return "esdf_voxel";
  }
  return "unknown";
}

}  // namespace viz
