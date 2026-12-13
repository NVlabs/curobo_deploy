<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pipeline third-party notices

## nlohmann/json

`deployment_assets.cpp`, `deployment_bundle.cpp`, and deployment bundle
tests include `nlohmann/json.hpp`. The inspected local build uses version
3.12.0, under MIT. Preserve the notice from the selected dependency when
building with another version.
Source: https://github.com/nlohmann/json/tree/v3.12.0

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## pybind11

The Python native modules compile pybind11 headers. The inspected local
build uses pybind11 3.1.0, under BSD-3-Clause. Preserve the notice
from the selected dependency when building with another version.
Source: https://github.com/pybind/pybind11

```text
Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Please also refer to the file .github/CONTRIBUTING.md, which clarifies licensing of
external contributions to this project including patches, pull requests, etc.
```

## Python launcher and recording dependencies

The launcher uses Python's tkinter binding (PSF terms) and system Tcl/Tk
[permissive license terms](https://www.tcl-lang.org/software/tcltk/license.html).
PNG screenshots use Pillow (MIT-CMU / HPND components). Recording uses NVIDIA's
NVENC driver API through the fetched `nvEncodeAPI.h` described in
`robot_viz/THIRD_PARTY_NOTICES.md` (repository-relative path), plus the
NVIDIA-authored MP4 writer. No third-party muxer source is copied into this repo.
The native camera probe uses Linux V4L2 UAPI; CAN setup uses Linux rtnetlink.
The host Linux kernel, glibc and other provisioned system components retain
their own licenses, including GPL/LGPL terms. This is not a copyleft-free OS.

cuRobo and GraspGenX remain external dependencies. Their Python installation and
export tools may require tqdm (MPL-2.0 and MIT); their transitive dependencies
must be included in the release review. OpenCV exporter dependencies and host
media libraries also require target-specific review. The opt-in video orientation
test uses a separately installed OpenH264 decoder (BSD-2-Clause), linked only
into `viz_h264_decode` when its headers/library are supplied during test builds.
No decoder or codec binaries are included in the source release.
