// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native, synchronous HEVC/YUV444 recording. Only driver APIs; no FFmpeg.
#include <cuda.h>
#include <nvEncodeAPI.h>
#include <pybind11/pybind11.h>
#include <dlfcn.h>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;
namespace {
void cuda_check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "CUDA driver error");
  }
}
struct Context {
  explicit Context(CUcontext context) { cuda_check(cuCtxPushCurrent(context)); }
  ~Context() { CUcontext previous; cuCtxPopCurrent(&previous); }
};
class HevcEncoder {
 public:
  HevcEncoder(int width, int height, int fps, int device)
      : width_(width), height_(height) {
    if (width <= 0 || width > 16384 || width % 4 || height <= 0 || height > 16384 || fps <= 0 || fps > 1000)
      throw std::invalid_argument("Invalid HEVC stereo dimensions/frame rate");
    try {
      cuda_check(cuInit(0));
      cuda_check(cuDeviceGet(&device_, device));
      cuda_check(cuDevicePrimaryCtxRetain(&context_, device_));
      Context current(context_);
      initialize(fps);
    } catch (...) { close(); throw; }
  }
  ~HevcEncoder() { close(); }
  HevcEncoder(const HevcEncoder&) = delete;
  HevcEncoder& operator=(const HevcEncoder&) = delete;

  std::pair<std::string, bool> encode(const std::string& data, std::uint64_t timestamp) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!encoder_) throw std::runtime_error("HEVC encoder is closed");
    if (data.size() != static_cast<std::size_t>(width_) * height_ * 3)
      throw std::invalid_argument("Expected contiguous planar 8-bit YUV444");
    if (frames_ && timestamp <= last_timestamp_) throw std::invalid_argument("Non-monotonic HEVC timestamp");
    Context current(context_);
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST; copy.srcHost = data.data(); copy.srcPitch = width_;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE; copy.dstDevice = input_; copy.dstPitch = pitch_;
    copy.WidthInBytes = width_; copy.Height = static_cast<std::size_t>(height_) * 3;
    cuda_check(cuMemcpy2D(&copy));
    NV_ENC_MAP_INPUT_RESOURCE mapped{}; mapped.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mapped.registeredResource = resource_;
    check(api_.nvEncMapInputResource(encoder_, &mapped), "Map input");
    try {
      NV_ENC_PIC_PARAMS pic{}; pic.version = NV_ENC_PIC_PARAMS_VER;
      pic.inputBuffer = mapped.mappedResource; pic.bufferFmt = NV_ENC_BUFFER_FORMAT_YUV444;
      pic.inputWidth = width_; pic.inputHeight = height_; pic.inputPitch = pitch_;
      pic.outputBitstream = bitstream_; pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
      pic.inputTimeStamp = timestamp; pic.inputDuration = 1;
      if (frames_ == 0) pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
      check(api_.nvEncEncodePicture(encoder_, &pic), "Encode HEVC (zero-delay required)");
      NV_ENC_LOCK_BITSTREAM lock{}; lock.version = NV_ENC_LOCK_BITSTREAM_VER;
      lock.outputBitstream = bitstream_;
      check(api_.nvEncLockBitstream(encoder_, &lock), "Lock HEVC bitstream");
      std::string output;
      try {
        output.assign(static_cast<const char*>(lock.bitstreamBufferPtr), lock.bitstreamSizeInBytes);
      } catch (...) { api_.nvEncUnlockBitstream(encoder_, bitstream_); throw; }
      const bool keyframe = lock.pictureType == NV_ENC_PIC_TYPE_IDR || lock.pictureType == NV_ENC_PIC_TYPE_I;
      const bool timestamp_matches = lock.outputTimeStamp == timestamp;
      check(api_.nvEncUnlockBitstream(encoder_, bitstream_), "Unlock HEVC bitstream");
      if (!timestamp_matches || output.empty()) throw std::runtime_error("HEVC zero-delay timestamp contract failed");
      check(api_.nvEncUnmapInputResource(encoder_, mapped.mappedResource), "Unmap input");
      mapped.mappedResource = nullptr;
      ++frames_; last_timestamp_ = timestamp;
      return {std::move(output), keyframe};
    } catch (...) {
      if (mapped.mappedResource) api_.nvEncUnmapInputResource(encoder_, mapped.mappedResource);
      throw;
    }
  }

  void close() noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    if (context_) {
      // Cleanup must also be safe if Python destroys the object on another thread.
      CUcontext previous = nullptr;
      const bool pushed = cuCtxPushCurrent(context_) == CUDA_SUCCESS;
      if (encoder_) {
        if (resource_) api_.nvEncUnregisterResource(encoder_, resource_);
        if (bitstream_) api_.nvEncDestroyBitstreamBuffer(encoder_, bitstream_);
        api_.nvEncDestroyEncoder(encoder_);
      }
      if (input_) cuMemFree(input_);
      if (pushed) cuCtxPopCurrent(&previous);
      cuDevicePrimaryCtxRelease(device_);
    }
    context_ = nullptr; encoder_ = nullptr; resource_ = nullptr; bitstream_ = nullptr; input_ = 0;
    if (library_) dlclose(library_);
    library_ = nullptr;
  }
 private:
  std::mutex mutex_;
  int width_, height_;
  CUdevice device_ = 0;
  CUcontext context_ = nullptr;
  CUdeviceptr input_ = 0;
  std::size_t pitch_ = 0;
  void* library_ = nullptr;
  void* encoder_ = nullptr;
  NV_ENCODE_API_FUNCTION_LIST api_{};
  NV_ENC_REGISTERED_PTR resource_ = nullptr;
  NV_ENC_OUTPUT_PTR bitstream_ = nullptr;
  std::uint64_t frames_ = 0, last_timestamp_ = 0;

  void check(NVENCSTATUS status, const char* operation) {
    if (status == NV_ENC_SUCCESS) return;
    const char* detail = encoder_ && api_.nvEncGetLastErrorString ? api_.nvEncGetLastErrorString(encoder_) : nullptr;
    throw std::runtime_error(std::string(operation) + ": NVENC " + std::to_string(status) +
                             (detail ? std::string(" ") + detail : ""));
  }
  void initialize(int fps) {
    library_ = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library_) throw std::runtime_error(dlerror());
    using Create = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
    auto create = reinterpret_cast<Create>(dlsym(library_, "NvEncodeAPICreateInstance"));
    if (!create) throw std::runtime_error("Missing NvEncodeAPICreateInstance");
    api_.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    check(create(&api_), "Create NVENC API");
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{}; open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open.deviceType = NV_ENC_DEVICE_TYPE_CUDA; open.device = context_; open.apiVersion = NVENCAPI_VERSION;
    check(api_.nvEncOpenEncodeSessionEx(&open, &encoder_), "Open HEVC session");
    NV_ENC_CAPS_PARAM caps{}; caps.version = NV_ENC_CAPS_PARAM_VER;
    caps.capsToQuery = NV_ENC_CAPS_SUPPORT_YUV444_ENCODE;
    int supported = 0;
    check(api_.nvEncGetEncodeCaps(encoder_, NV_ENC_CODEC_HEVC_GUID, &caps, &supported), "Query YUV444 support");
    if (!supported) throw std::runtime_error("This device does not support HEVC YUV444 NVENC");
    NV_ENC_PRESET_CONFIG preset{}; preset.version = NV_ENC_PRESET_CONFIG_VER;
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    check(api_.nvEncGetEncodePresetConfigEx(encoder_, NV_ENC_CODEC_HEVC_GUID, NV_ENC_PRESET_P4_GUID,
          NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset), "HEVC preset");
    auto config = preset.presetCfg;
    config.profileGUID = NV_ENC_HEVC_PROFILE_FREXT_GUID;
    config.gopLength = 3; config.frameIntervalP = 1;
    config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    config.rcParams.averageBitRate = 0; config.rcParams.maxBitRate = 0;
    config.rcParams.targetQuality = 12; config.rcParams.targetQualityLSB = 0;
    config.rcParams.enableLookahead = 0; config.rcParams.zeroReorderDelay = 1;
    config.encodeCodecConfig.hevcConfig.chromaFormatIDC = 3;
    config.encodeCodecConfig.hevcConfig.idrPeriod = 3;
    config.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
    NV_ENC_INITIALIZE_PARAMS init{}; init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = NV_ENC_CODEC_HEVC_GUID; init.presetGUID = NV_ENC_PRESET_P4_GUID;
    init.encodeWidth = init.darWidth = width_; init.encodeHeight = init.darHeight = height_;
    init.frameRateNum = fps; init.frameRateDen = 1; init.enablePTD = 1;
    init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY; init.encodeConfig = &config;
    check(api_.nvEncInitializeEncoder(encoder_, &init), "Initialize HEVC YUV444");
    cuda_check(cuMemAllocPitch(&input_, &pitch_, width_, static_cast<std::size_t>(height_) * 3, 16));
    if (pitch_ > std::numeric_limits<std::uint32_t>::max()) throw std::runtime_error("Invalid HEVC pitch");
    NV_ENC_REGISTER_RESOURCE resource{}; resource.version = NV_ENC_REGISTER_RESOURCE_VER;
    resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    resource.resourceToRegister = reinterpret_cast<void*>(input_);
    resource.width = width_; resource.height = height_; resource.pitch = pitch_;
    resource.bufferFormat = NV_ENC_BUFFER_FORMAT_YUV444; resource.bufferUsage = NV_ENC_INPUT_IMAGE;
    check(api_.nvEncRegisterResource(encoder_, &resource), "Register HEVC input"); resource_ = resource.registeredResource;
    NV_ENC_CREATE_BITSTREAM_BUFFER stream{}; stream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    check(api_.nvEncCreateBitstreamBuffer(encoder_, &stream), "Create HEVC bitstream"); bitstream_ = stream.bitstreamBuffer;
  }
};
}
PYBIND11_MODULE(_video, module) {
  py::class_<HevcEncoder>(module, "HevcEncoder")
      .def(py::init<int, int, int, int>(), py::arg("width"), py::arg("height"), py::arg("fps"), py::arg("device") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("encode", [](HevcEncoder& encoder, py::bytes planes, std::uint64_t timestamp) {
        const std::string input = planes;
        std::pair<std::string, bool> result;
        { py::gil_scoped_release release; result = encoder.encode(input, timestamp); }
        return py::make_tuple(py::bytes(result.first), result.second);
      })
      .def("close", &HevcEncoder::close, py::call_guard<py::gil_scoped_release>());
}
