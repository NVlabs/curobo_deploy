// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Optional test oracle using separately installed BSD-licensed OpenH264.
#include <wels/codec_api.h>
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

struct DestroyDecoder {
  void operator()(ISVCDecoder* decoder) const { decoder->Uninitialize(); WelsDestroyDecoder(decoder); }
};
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("Expected width height; Annex-B IDR on stdin, RGB on stdout");
    const int width = std::stoi(argv[1]), height = std::stoi(argv[2]);
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384) throw std::runtime_error("Invalid dimensions");
    std::vector<unsigned char> input;
    char byte;
    while (std::cin.get(byte)) {
      if (input.size() >= (32U << 20)) throw std::runtime_error("Test packet exceeds size limit");
      input.push_back(static_cast<unsigned char>(byte));
    }
    ISVCDecoder* pointer = nullptr;
    if (WelsCreateDecoder(&pointer) || !pointer) throw std::runtime_error("Could not create OpenH264 decoder");
    std::unique_ptr<ISVCDecoder, DestroyDecoder> decoder(pointer);
    SDecodingParam config{}; config.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
    config.eEcActiveIdc = ERROR_CON_DISABLE;
    if (decoder->Initialize(&config)) throw std::runtime_error("Could not initialize OpenH264 decoder");
    unsigned char* planes[3]{}; SBufferInfo info{};
    auto status = decoder->DecodeFrameNoDelay(input.data(), input.size(), planes, &info);
    if (status != dsErrorFree) throw std::runtime_error("H.264 decode failed");
    if (info.iBufferStatus != 1) {
      int end = 1; decoder->SetOption(DECODER_OPTION_END_OF_STREAM, &end);
      status = decoder->FlushFrame(planes, &info);
    }
    const auto& frame = info.UsrData.sSystemBuffer;
    if (status != dsErrorFree || info.iBufferStatus != 1 || frame.iWidth != width || frame.iHeight != height)
      throw std::runtime_error("Decoded dimensions/frame count mismatch");
    auto write = [](int value) { std::cout.put(static_cast<char>(std::clamp(value, 0, 255))); };
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
      const int luma = planes[0][y * frame.iStride[0] + x] - 16;
      const int u = planes[1][(y/2) * frame.iStride[1] + x/2] - 128;
      const int v = planes[2][(y/2) * frame.iStride[1] + x/2] - 128;
      write((298*luma + 409*v + 128) >> 8);
      write((298*luma - 100*u - 208*v + 128) >> 8);
      write((298*luma + 516*u + 128) >> 8);
    }
    return std::cout ? 0 : 1;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
