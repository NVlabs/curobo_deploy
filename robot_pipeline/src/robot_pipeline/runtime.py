# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin Python boundary for the native V4L2/CUDA/TensorRT runtime."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
from pathlib import Path
from typing import Any

import numpy as np

from .model_selection import validate_deployment_perception_bundle
from .paths import (
    PERCEPTION_ARTIFACTS,
    ROBOT_KINEMATICS,
    ZED_STATE,
)

DEFAULT_ARTIFACT_DIR = PERCEPTION_ARTIFACTS
DEFAULT_CALIBRATION_MAP = ZED_STATE / "SN14717848_native_1280x720.bin"
DEFAULT_ROBOT_MODEL = ROBOT_KINEMATICS

_DTYPES = {
    "uint8": np.dtype(np.uint8),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "int32": np.dtype(np.int32),
}


class CudaBufferView:
    """Borrowed native allocation exposed through the CUDA array interface."""

    def __init__(
        self,
        descriptor: dict[str, Any],
        stream: int,
        owner: Any,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        source_shape = tuple(int(value) for value in descriptor["shape"])
        view_shape = source_shape if shape is None else tuple(shape)
        if math.prod(source_shape) != math.prod(view_shape):
            raise ValueError(f"Cannot view CUDA output {source_shape} as {view_shape}")
        self._dtype = np.dtype(str(descriptor["dtype"]))
        self._pointer = int(descriptor["ptr"])
        self._shape = view_shape
        self._stream = int(stream)
        self._nbytes = math.prod(view_shape) * self._dtype.itemsize
        self._readonly = bool(descriptor.get("readonly", False))
        if self._pointer == 0:
            raise ValueError("CUDA buffer pointer must be nonzero")
        if int(descriptor["nbytes"]) < self._nbytes:
            raise ValueError("CUDA buffer descriptor is smaller than its shape")
        self.owner = owner
        self._buffer_owner = descriptor.get("owner")
        self.__cuda_array_interface__ = {
            "shape": view_shape,
            "strides": None,
            "typestr": self._dtype.str,
            "data": (self._pointer, self._readonly),
            "version": 3,
            "stream": self._stream,
        }

    def view(
        self, shape: tuple[int, ...], *, offset_elements: int = 0
    ) -> CudaBufferView:
        """Return a bounded zero-copy view into this contiguous CUDA buffer."""
        view_shape = tuple(int(value) for value in shape)
        element_count = math.prod(view_shape)
        if (
            not view_shape
            or any(value <= 0 for value in view_shape)
            or offset_elements < 0
            or offset_elements + element_count > math.prod(self._shape)
        ):
            raise ValueError("CUDA subview exceeds the source buffer")
        return CudaBufferView(
            {
                "ptr": self._pointer + offset_elements * self._dtype.itemsize,
                "shape": view_shape,
                "dtype": self._dtype.name,
                "nbytes": element_count * self._dtype.itemsize,
                "readonly": self._readonly,
                "owner": self._buffer_owner,
            },
            self._stream,
            self.owner,
        )

    def row(self, index: int) -> CudaBufferView:
        """Return row ``index`` as a zero-copy CUDA view."""
        if len(self._shape) < 2:
            raise ValueError("CUDA row access requires at least two dimensions")
        if index < 0 or index >= self._shape[0]:
            raise IndexError("CUDA row index is out of range")
        row_shape = self._shape[1:]
        row_elements = math.prod(row_shape)
        return self.view(row_shape, offset_elements=index * row_elements)

def _load_cudart() -> ctypes.CDLL:
    library = ctypes.util.find_library("cudart") or "libcudart.so"
    cudart = ctypes.CDLL(library)
    cudart.cudaMemcpyAsync.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    )
    cudart.cudaMemcpyAsync.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = (ctypes.c_void_p,)
    cudart.cudaStreamSynchronize.restype = ctypes.c_int
    return cudart


def _validate_cuda_capacity(descriptor, nbytes):
    if int(descriptor.get("nbytes", nbytes)) < nbytes:
        raise ValueError("CUDA buffer descriptor is smaller than its shape")
    if nbytes and int(descriptor["ptr"]) <= 0:
        raise ValueError("CUDA buffer pointer must be nonzero")


def _download_cuda_buffers(descriptors, stream, cuda):
    """Validate and own every host destination before submitting asynchronous copies."""
    output = {}
    for name, descriptor in descriptors.items():
        dtype = np.dtype(descriptor["dtype"])
        shape = tuple(int(value) for value in descriptor["shape"])
        if dtype.kind not in "biuf" or any(value < 0 for value in shape):
            raise ValueError(f"Invalid CUDA output shape or dtype for {name}")
        _validate_cuda_capacity(descriptor, math.prod(shape) * dtype.itemsize)
        output[name] = np.empty(shape, dtype=dtype)
    try:
        for name, array in output.items():
            if not array.nbytes:
                continue
            status = cuda.cudaMemcpyAsync(array.ctypes.data, int(descriptors[name]["ptr"]),
                                           array.nbytes, 2, stream)
            if status:
                raise RuntimeError(f"CUDA download {name} failed with status {status}")
    except BaseException:
        # Earlier copies may still target these arrays even if a later submit fails.
        cuda.cudaStreamSynchronize(stream)
        raise
    status = cuda.cudaStreamSynchronize(stream)
    if status:
        raise RuntimeError(f"cudaStreamSynchronize failed with CUDA status {status}")
    return output


class NativeDepthFilter:
    """Apply the native edge/flying-pixel and bilateral filters on CUDA."""

    def __init__(self, focal_baselines: np.ndarray | list[float], *,
                 height: int = 720, width: int = 1280) -> None:
        try:
            from robot_pipeline._native_runtime import (
                NativeDepthFilter as _NativeDepthFilter,
            )
        except ImportError as exc:
            raise RuntimeError(
                "The native runtime extension is not installed."
            ) from exc
        values = np.asarray(focal_baselines, dtype=np.float32).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("focal baselines must be finite and positive")
        self._filter = _NativeDepthFilter(values.tolist(), int(height), int(width))

    def filter_cuda(
        self,
        disparity_pointer: int,
        depth_pointer: int,
        stream_pointer: int,
    ) -> None:
        """Filter contiguous float32 ``[N,1,height,width]`` CUDA storage."""
        self._filter.filter_cuda(
            int(disparity_pointer),
            int(depth_pointer),
            int(stream_pointer),
        )


class PerceptionRuntime:
    """Run shared SceneFields perception with deployment capture and geometry."""

    def __init__(
        self,
        artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
        *,
        robot_model: str | Path = DEFAULT_ROBOT_MODEL,
        calibration_map: str | Path = DEFAULT_CALIBRATION_MAP,
        enable_cuda_graph: bool = True,
    ) -> None:
        try:
            from robot_pipeline._native_runtime import NativeRuntime
        except ImportError as exc:
            raise RuntimeError(
                "The native runtime extension is not installed."
            ) from exc
        self.artifacts = Path(artifact_dir).expanduser().resolve()
        self.manifest = validate_deployment_perception_bundle(self.artifacts)
        self._runtime = NativeRuntime(
            str(self.artifacts),
            str(Path(robot_model).expanduser().resolve()),
            str(Path(calibration_map).expanduser().resolve()),
            bool(enable_cuda_graph),
        )
        self._cudart: ctypes.CDLL | None = None
        self._cuda_input_staging: dict[str, list[np.ndarray]] = {}

    @property
    def cuda_graph_enabled(self) -> bool:
        return bool(self._runtime.cuda_graph_enabled)

    def configure_foundation_refresh(self, engine):
        self._runtime.configure_foundation_refresh(str(engine))

    def set_hq_depth_only(self, enabled):
        self._mapped_hq_count = self.foundation_refresh_stats()[0]
        self._runtime.set_hq_depth_only(bool(enabled))
        self.hq_depth_only = bool(enabled)

    def consume_depth_update(self):
        if not getattr(self, 'hq_depth_only', False):
            return True
        count = self.foundation_refresh_stats()[0]
        if count == self._mapped_hq_count:
            return False
        self._mapped_hq_count = count
        return True

    def request_foundation_refresh(self, enabled=True):
        self._runtime.request_foundation_refresh(bool(enabled))

    def foundation_refresh_stats(self):
        return self._runtime.foundation_refresh_stats()

    def set_robot_mask_dilation(self, radius_px: int) -> None:
        self._runtime.set_robot_mask_dilation(int(radius_px))

    @property
    def calibration(self) -> dict[str, float]:
        return dict(self._runtime.calibration)

    @property
    def robot_joint_names(self) -> tuple[str, ...]:
        return tuple(self._runtime.robot_joint_names)

    @property
    def cuda_buffers(self) -> dict[str, Any]:
        """Borrowed persistent CUDA buffer descriptors owned by the runtime."""
        return dict(self._runtime.cuda_buffers)

    @property
    def cuda_stream(self) -> int:
        """Raw ``cudaStream_t`` value used by the native runtime."""
        return int(self._runtime.cuda_stream)

    def infer_rgb(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        robot_joints: np.ndarray | None = None,
        camera_from_base: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> dict[str, Any]:
        return dict(
            self._runtime.infer_rgb(
                np.ascontiguousarray(left_rgb, dtype=np.uint8),
                np.ascontiguousarray(right_rgb, dtype=np.uint8),
                None
                if robot_joints is None
                else np.ascontiguousarray(robot_joints, dtype=np.float32),
                None
                if camera_from_base is None
                else np.ascontiguousarray(camera_from_base, dtype=np.float32),
                None
                if intrinsics is None
                else np.ascontiguousarray(intrinsics, dtype=np.float32),
            )
        )

    def open_camera(
        self,
        device: str = "/dev/video0",
        *,
        calibration_map: str | Path = DEFAULT_CALIBRATION_MAP,
        fps: int = 60,
    ) -> None:
        self._runtime.open_camera(
            device,
            str(Path(calibration_map).expanduser().resolve()),
            int(fps),
        )

    def infer_cuda(
        self,
        *,
        robot_joints: np.ndarray | None = None,
        camera_from_base: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run from the persistent FP16 NCHW CUDA inputs without host copies.

        Populate ``cuda_buffers["inputs"]`` on ``cuda_stream`` before calling.
        Returned output descriptors are borrowed and overwritten by the next
        inference. This boundary intentionally has no Torch dependency.
        """
        result = dict(
            self._runtime.infer_cuda(
                None
                if robot_joints is None
                else np.ascontiguousarray(robot_joints, dtype=np.float32),
                None
                if camera_from_base is None
                else np.ascontiguousarray(camera_from_base, dtype=np.float32),
                None
                if intrinsics is None
                else np.ascontiguousarray(intrinsics, dtype=np.float32),
            )
        )
        # Native inference synchronizes its stream, so uploaded pageable arrays
        # may now be released safely.
        self._cuda_input_staging.clear()
        return result

    def capture_inputs(self) -> dict[str, Any]:
        """Capture and rectify one ZED frame without running TensorRT."""
        return dict(self._runtime.capture_inputs())

    def upload_cuda_input(self, name: str, value: np.ndarray) -> None:
        """Copy one NumPy input into a persistent CUDA input buffer in Python."""
        descriptor = self.cuda_buffers["inputs"].get(name)
        if descriptor is None:
            raise KeyError(f"Unknown CUDA input {name!r}")
        dtype = _DTYPES[str(descriptor["dtype"])]
        array = np.ascontiguousarray(value, dtype=dtype)
        expected_shape = tuple(int(item) for item in descriptor["shape"])
        if array.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {array.shape}")
        _validate_cuda_capacity(descriptor, array.nbytes)
        if self._cudart is None:
            self._cudart = _load_cudart()
        self._cuda_input_staging.setdefault(name, []).append(array)
        try:
            status = self._cudart.cudaMemcpyAsync(
                int(descriptor["ptr"]), int(array.ctypes.data), array.nbytes,
                1, self.cuda_stream,  # cudaMemcpyHostToDevice
            )
            if status != 0:
                raise RuntimeError(f"cudaMemcpyAsync(H2D) failed with CUDA status {status}")
        except BaseException:
            self._cudart.cudaStreamSynchronize(self.cuda_stream)
            self._cuda_input_staging.clear()
            raise

    def download_cuda_outputs(
        self, names: tuple[str, ...] | list[str] | None = None
    ) -> dict[str, np.ndarray]:
        """Selectively copy persistent CUDA outputs into NumPy arrays."""
        descriptors = self.cuda_buffers["outputs"]
        selected = tuple(descriptors) if names is None else tuple(names)
        selected_descriptors = {}
        for name in selected:
            descriptor = descriptors.get(name)
            if descriptor is None:
                raise KeyError(f"Unknown CUDA output {name!r}")
            selected_descriptors[name] = descriptor
        if self._cudart is None:
            self._cudart = _load_cudart()
        output = _download_cuda_buffers(selected_descriptors, self.cuda_stream, self._cudart)
        self._cuda_input_staging.clear()
        return output

    def capture(
        self,
        *,
        robot_joints: np.ndarray | None = None,
        camera_from_base: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Capture and infer with image-sized results kept in CUDA buffers.

        Descriptors borrow persistent runtime memory and are overwritten by the
        next call. Consumers must enqueue work on ``cuda_stream`` before then.
        """
        return dict(
            self._runtime.capture(
                None
                if robot_joints is None
                else np.ascontiguousarray(robot_joints, dtype=np.float32),
                None
                if camera_from_base is None
                else np.ascontiguousarray(camera_from_base, dtype=np.float32),
                None
                if intrinsics is None
                else np.ascontiguousarray(intrinsics, dtype=np.float32),
            )
        )

    def robot_sphere_mask_fullres(self) -> np.ndarray:
        """Return the most recently generated 720x1280 binary sphere prior."""
        return np.asarray(self._runtime.robot_sphere_mask_fullres(), dtype=np.uint8)

    def close_camera(self) -> None:
        self._runtime.close_camera()

    def reset_tracker(self) -> None:
        self._runtime.reset_tracker()

    def reset_depth_history(self) -> None:
        """Clear the persistent CUDA temporal-depth state."""
        self._runtime.reset_depth_history()

    def set_tracker_config(
        self,
        *,
        maximum_missed_frames: int,
        focused_maximum_missed_frames: int,
        base_center_distance: float,
        maximum_center_distance: float,
        minimum_feature_similarity: float,
        focused_track_id: int | None,
    ) -> None:
        """Configure the CUDA box-motion plus C-RADIO P2 tracker."""
        self._runtime.set_tracker_config(
            int(maximum_missed_frames),
            int(focused_maximum_missed_frames),
            float(base_center_distance),
            float(maximum_center_distance),
            float(minimum_feature_similarity),
            -1 if focused_track_id is None else int(focused_track_id),
        )



    def set_detection_regions(self, rows) -> None:
        """Set normalized object polygon rows."""
        self._runtime.set_detection_regions(rows)
