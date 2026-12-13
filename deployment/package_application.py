#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package an installed native runtime and prepared device bundle into a GUI installer."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPELINE_MODULES = (
    "__init__.py",
    "planning.py",
    "runtime.py",
    "model_selection.py",
    "paths.py",
    "transforms.py",
    "perception_metadata.py",
    "native_ui.py",
    "operator_ui.py",
    "viewer_settings.py",
    "viewer_defaults.py",
    "viewer_defaults.json",
    "run_video.py",
    "mp4.py",
    "raw_stereo_video.py",
    "joint_telemetry.py",
    "cli/__init__.py",
    "cli/deploy.py",
    "calibration_poses.py",
    "native_calibration.py",
    "cli/calibrate_native.py",
    "native_calibration_motion.py",
    "native_calibration_viewer.py",
)
REQUIRED_BINDINGS = (
    "_deployment",
    "_execution",
    "_controller_contract",
    "_native_runtime",
    "_calibration",
)


def elf_machine(path: Path) -> str:
    with path.open("rb") as stream:
        header = stream.read(20)
    if len(header) != 20 or header[:4] != b"\x7fELF" or header[5] != 1:
        raise ValueError(f"Expected a little-endian ELF binary: {path}")
    machine = struct.unpack_from("<H", header, 18)[0]
    if machine not in (62, 183):
        raise ValueError(f"Unsupported ELF CPU architecture: {path}")
    return {62: "x86_64", 183: "aarch64"}[machine]


def copy_file(source: Path, target: Path):
    if not source.is_file():
        raise ValueError(f"Missing runtime component: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def build_payload(
    install: Path,
    bundle: Path,
    output: Path,
    release_id: str,
    target_device: Path | None = None,
    *,
    runtime_library_dirs=(),
    python_packages=(),
    state_defaults: Path | None = None,
    controller_profile: Path | None = None,
    calibration_kernels: Path | None = None,
    warp_library: Path | None = None,
) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", release_id):
        raise ValueError(
            "Release ID must contain only letters, numbers, dot, underscore or dash"
        )
    if output.exists():
        raise FileExistsError(output)
    machine = elf_machine(install / "bin/robot-pipeline")
    manifest = json.loads((bundle / "deployment.json").read_text())
    if (
        manifest.get("schema") != "robot_deploy.deployment/4"
        or manifest.get("source", {}).get("kind") != "camera"
    ):
        raise ValueError(
            "A prepared schema-4 live-camera deployment bundle is required"
        )
    if len(manifest.get("cameras", [])) != 1:
        raise ValueError(
            "The operator application requires one calibrated stereo camera"
        )
    if target_device:
        target = json.loads(target_device.read_text())
        if (
            target.get("schema_version") != 1
            or target.get("arch") != f"sm_{manifest['gpu_arch']}"
        ):
            raise ValueError(
                "Target device and deployment bundle GPU architectures differ"
            )
    else:
        target = None
    output.mkdir(parents=True)
    for name in ("LICENSE", "LICENSE_ASSETS", "THIRD_PARTY_NOTICES.md"):
        copy_file(ROOT.parent / name, output / name)
    runtime = output / "runtime"
    kernels = calibration_kernels or install / "share/calibration-kernels"
    native_warp = warp_library or install / "lib/warp.so"
    metadata = (kernels / "pose_calibration.meta").read_text().splitlines()
    if (
        len(metadata) != 5
        or metadata[0] != "curobo-pose-calibration 1"
        or int(metadata[2]) != manifest["gpu_arch"]
    ):
        raise ValueError("Calibration kernels do not match the deployment GPU")
    copy_file(
        kernels / "pose_calibration.meta",
        runtime / "share/calibration-kernels/pose_calibration.meta",
    )
    cubin = f"pose_calibration.sm_{manifest['gpu_arch']}.cubin"
    copy_file(kernels / cubin, runtime / "share/calibration-kernels" / cubin)
    cluster = install / "share/cluster-sphere-fit"
    cluster_metadata = (cluster / "cluster_sphere_fit.meta").read_text().splitlines()
    if (len(cluster_metadata) < 10 or cluster_metadata[0] != "curobo-cluster-sphere-fit 1"
            or int(cluster_metadata[2]) != manifest["gpu_arch"]
            or Path(cluster_metadata[4]).name != cluster_metadata[4]):
        raise ValueError("Cluster fitting kernels must match the target GPU")
    for name in ("cluster_sphere_fit.meta", cluster_metadata[4]):
        copy_file(cluster / name, runtime / "share/cluster-sphere-fit" / name)
    if elf_machine(native_warp) != machine:
        raise ValueError(
            "Native Warp library CPU architecture differs from application"
        )
    copy_file(native_warp, runtime / "lib/warp.so")
    for name in ("LICENSE.md", "LICENSE.txt", "LICENSE"):
        notice = native_warp.parent.parent / name
        if notice.is_file():
            copy_file(notice, runtime / "share/licenses/warp" / name)
    for info in native_warp.parent.parent.parent.glob("warp_lang-*.dist-info"):
        if (info / "licenses").is_dir():
            shutil.copytree(info / "licenses", runtime / "share/licenses" / info.name)
    copy_file(
        ROOT.parent / "robot_pipeline/tools/mapping/static_obstacles.json",
        runtime / "share/static_obstacles.json",
    )
    for name in ("robot-pipeline", "robot-pipeline-ui", "yam_controller", "robot-camera-probe"):
        copy_file(install / "bin" / name, runtime / "bin" / name)
    for name in ("robot-pipeline", "yam_controller", "robot-camera-probe"):
        if elf_machine(runtime / "bin" / name) != machine:
            raise ValueError("Application and controller CPU architectures differ")
    for module in PIPELINE_MODULES:
        copy_file(
            install / "robot_pipeline" / module, runtime / "robot_pipeline" / module
        )
    versions = set()
    for module in REQUIRED_BINDINGS:
        matches = list((install / "robot_pipeline").glob(module + ".cpython-*.so"))
        if len(matches) != 1:
            raise ValueError(f"Expected one CPython binding for {module}")
        match = re.search(r"\.cpython-(\d)(\d+)-", matches[0].name)
        versions.add(f"{match[1]}.{match[2]}")
        copy_file(matches[0], runtime / "robot_pipeline" / matches[0].name)
    if len(versions) != 1:
        raise ValueError("Mixed Python ABIs in application bindings")
    viz = list((install / "robot_viz").glob("_viz.cpython-*.so"))
    if (
        len(viz) != 1
        or f"cpython-{next(iter(versions)).replace('.', '')}-" not in viz[0].name
    ):
        raise ValueError("Viewer binding must use the same Python ABI as the pipeline")
    copy_file(viz[0], runtime / "robot_viz" / viz[0].name)
    video = list((install / "robot_viz").glob("_video.cpython-*.so"))
    if len(video) != 1 or f"cpython-{next(iter(versions)).replace('.', '')}-" not in video[0].name:
        raise ValueError("Native video binding must use the pipeline Python ABI")
    if elf_machine(video[0]) != machine:
        raise ValueError("Native video binding CPU architecture differs from application")
    copy_file(video[0], runtime / "robot_viz" / video[0].name)
    for module in ("__init__.py", "web.py"):
        copy_file(install / "robot_viz" / module, runtime / "robot_viz" / module)
    # Shared libraries are installed in several binding directories. Keep one copy.
    for folder in ("lib", "robot_pipeline", "robot_viz"):
        source = install / folder
        if not source.is_dir():
            continue
        for library in sorted(source.glob("*.so*")):
            if library.name.startswith("_") or not library.is_file():
                continue
            if library.name.startswith(
                ("libnvinfer", "libnvonnxparser", "libcuda", "libcublas")
            ):
                continue  # Use the device's provisioned CUDA/TensorRT runtime.
            destination = runtime / "lib" / library.name
            if destination.exists():
                if library.read_bytes() != destination.read_bytes():
                    raise ValueError(f"Conflicting installed libraries: {library.name}")
            else:
                copy_file(library, destination)
    # Provisioned desktops may keep TensorRT only in a development environment.
    # Bundle its inference libraries explicitly, without parsers or builder resources.
    for directory in runtime_library_dirs:
        for pattern in ("libnvinfer.so.*", "libnvinfer_plugin.so.*"):
            for library in sorted(Path(directory).glob(pattern)):
                copy_file(library, runtime / "lib" / library.name)
    for package in python_packages:
        package = Path(package)
        if not package.is_dir() or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_.]*", package.name
        ):
            raise ValueError(f"Expected a runtime Python package directory: {package}")
        shutil.copytree(
            package,
            runtime / package.name,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "tests",
                "test",
                "test_data",
                "_pyinstaller",
                "include",
                "f2py",
                "*.pxd",
                "*.pyx",
                "*.a",
                "*.pc",
            ),
        )
        if package.name == "numpy":
            # NumPy 2's public testing namespace imports this sentinel module;
            # SciPy's array-API compatibility layer imports that namespace.
            # Preserve the runtime helper, without shipping the test suite.
            for relative in ("_core/tests/__init__.py", "_core/tests/_natype.py"):
                if (package / relative).is_file():
                    copy_file(package / relative, runtime / package.name / relative)
            if (package / "f2py").is_dir():
                # NumPy exports this namespace in __all__, so SciPy imports
                # its Python modules. No Fortran sources/compiler are needed.
                shutil.copytree(
                    package / "f2py",
                    runtime / "numpy/f2py",
                    ignore=shutil.ignore_patterns(
                        "tests", "__pycache__", "src", "*.pyc", "*.pxd", "*.pyx"
                    ),
                )
        for metadata_dir in package.parent.glob(f"{package.name}-*.dist-info"):
            for name in ("LICENSE", "LICENSE.txt", "licenses"):
                notice = metadata_dir / name
                if notice.is_file():
                    copy_file(
                        notice, runtime / "share/licenses" / metadata_dir.name / name
                    )
                elif notice.is_dir():
                    shutil.copytree(
                        notice, runtime / "share/licenses" / metadata_dir.name / name
                    )
    for binary in runtime.rglob("*.so*"):
        if elf_machine(binary) != machine:
            raise ValueError(f"Runtime mixes CPU architectures: {binary}")
    shutil.copytree(
        ROOT / "curobo_launcher",
        runtime / "curobo_launcher",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    copy_file(ROOT / "start.py", runtime / "bin/robot-launcher")
    askpass = runtime / "bin/curobo-askpass"
    askpass.write_text(
        '#!/usr/bin/python3 -I\n'
        '# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n'
        '# SPDX-License-Identifier: Apache-2.0\n'
        'import sys\n'
        'from pathlib import Path\n'
        'sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n'
        'from curobo_launcher.askpass import main\n'
        'raise SystemExit(main())\n'
    )
    for script in (runtime / "bin/robot-launcher", askpass):
        script.chmod(0o755)
    copy_file(ROOT / "start_calibration.py", runtime / "bin/robot-camera-calibration")
    (runtime / "bin/robot-camera-calibration").chmod(0o755)
    # Keep the metadata contract owned by SceneFields without shipping Torch.
    import scenefields.perception
    metadata_source = Path(scenefields.perception.__file__).parent
    for name in ("__init__.py", "perception.py"):
        copy_file(metadata_source / name, runtime / "scenefields" / name)
    # Resolve source symlinks into a self-contained bundle; do not ship logs or recordings.
    shutil.copytree(
        bundle,
        output / "bundle",
        symlinks=False,
        ignore=shutil.ignore_patterns(
            "records",
            "__pycache__",
            "*.pyc",
            "*.log",
            "*.onnx",
            "*.pt",
            "*.pth",
            "*.safetensors",
        ),
    )
    if state_defaults:
        for name in (
            "viewer_settings.json",
            "viewer_object_regions.json",
            "robot/operator_drop_pose.json",
        ):
            source = state_defaults / name
            if source.is_file():
                copy_file(source, output / "defaults" / name)
        for source in sorted((state_defaults / "zed").glob("*.conf")):
            copy_file(source, output / "defaults/zed" / source.name)
    profile = json.loads(controller_profile.read_text()) if controller_profile else {}
    from curobo_launcher.core import MUTABLE_RELEASE_FILES, validate_controller_profile

    validate_controller_profile(profile)
    for path in (output / "bundle").rglob("*.cubin"):
        architecture = re.search(r"sm_?(\d+)", path.name)
        if architecture and int(architecture[1]) != manifest["gpu_arch"]:
            raise ValueError(
                f"GPU kernel architecture differs from deployment bundle: {path.name}"
            )
    for path in (output / "bundle").rglob("*.so*"):
        if elf_machine(path) != machine:
            raise ValueError(
                f"Bundle plugin CPU architecture differs from application: {path.name}"
            )
    files = {
        str(path.relative_to(output)): path.stat().st_size
        for path in sorted(output.rglob("*"))
        if path.is_file()
        and path.relative_to(output).as_posix() not in MUTABLE_RELEASE_FILES
    }
    metadata = dict(
        schema="curobo-deploy.application/1",
        id=release_id,
        machine=machine,
        python=versions.pop(),
        gpu_arch=manifest["gpu_arch"],
        tensorrt_version=manifest["tensorrt_version"],
        target_device=target,
        controller_profile=profile,
        installed_bytes=sum(files.values()),
        files=files,
    )
    (output / "release.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def build_installer(
    install: Path,
    bundle: Path,
    output: Path,
    release_id: str,
    target_device: Path | None = None,
    **options,
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".application-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        payload = root / "payload"
        metadata = build_payload(
            install, bundle, payload, release_id, target_device, **options
        )
        archive = root / "payload.tar.gz"
        with tarfile.open(archive, "w:gz", dereference=True, compresslevel=6) as stream:
            for path in sorted(payload.iterdir()):
                stream.add(path, arcname=path.name)
        header = """#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
exec /usr/bin/python3 -I - "$0" "$@" <<'CUROBO_BOOTSTRAP'
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "curobo-deploy/installers"
cache.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="payload.", dir=cache) as temporary:
    root = Path(temporary)
    with open(sys.argv[1], "rb") as archive:
        marker = b"CUROBO_PAYLOAD" + b"\\n"
        while archive.readline() != marker:
            if archive.tell() == os.fstat(archive.fileno()).st_size:
                raise ValueError("Missing installer payload")
        with tarfile.open(fileobj=archive, mode="r|gz") as stream:
            for member in stream:
                target = root / member.name
                if not target.resolve().is_relative_to(root) or not (member.isdir() or member.isfile()):
                    raise ValueError("Unsafe installer archive member: " + member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with stream.extractfile(member) as source, target.open("wb") as destination:
                        shutil.copyfileobj(source, destination)
                    target.chmod(member.mode & 0o777)
    result = subprocess.run(["/usr/bin/python3", "-I", str(root / "runtime/bin/robot-launcher"),
                             "--install", str(root), *sys.argv[2:]])
raise SystemExit(result.returncode)
CUROBO_BOOTSTRAP
CUROBO_PAYLOAD
"""
        result = root / "installer.run"
        with result.open("wb") as stream, archive.open("rb") as data:
            stream.write(header.encode())
            shutil.copyfileobj(data, stream)
        result.chmod(0o755)
        result.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install-root",
        type=Path,
        required=True,
        help="CMake-installed target runtime",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Prepared target-GPU live-camera bundle",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New .run installer file"
    )
    parser.add_argument(
        "--release", required=True, help="Unique release ID, e.g. 0.1.0-thor-jp7"
    )
    parser.add_argument(
        "--target-device",
        type=Path,
        help="cuRobo export_device.py JSON for the intended GPU",
    )
    parser.add_argument(
        "--runtime-library-dir",
        action="append",
        type=Path,
        default=[],
        help="Bundle TensorRT inference libraries from this directory",
    )
    parser.add_argument(
        "--python-package",
        action="append",
        type=Path,
        default=[],
        help="Bundle a runtime Python package directory, e.g. numpy or numpy.libs",
    )
    parser.add_argument(
        "--state-defaults",
        type=Path,
        help="Initial operator settings and factory camera calibration; existing settings are preserved",
    )
    parser.add_argument(
        "--controller-profile",
        type=Path,
        help="Target CPU affinity and real-time policy JSON",
    )
    parser.add_argument(
        "--calibration-kernels",
        type=Path,
        help="Target-exported native calibration kernel directory",
    )
    parser.add_argument(
        "--warp-library",
        type=Path,
        help="Matching target-native Warp mesh/BVH shared library",
    )
    args = parser.parse_args()
    metadata = build_installer(
        args.install_root.resolve(),
        args.bundle.resolve(),
        args.output.resolve(),
        args.release,
        args.target_device,
        runtime_library_dirs=args.runtime_library_dir,
        python_packages=args.python_package,
        state_defaults=args.state_defaults,
        controller_profile=args.controller_profile,
        calibration_kernels=args.calibration_kernels,
        warp_library=args.warp_library,
    )
    print(
        f"Installer: {args.output.resolve()}\nTarget: {metadata['machine']}, sm_{metadata['gpu_arch']}, Python {metadata['python']}\n"
        f"Runtime and assets: {metadata['installed_bytes'] / (1 << 20):.1f} MiB"
    )


if __name__ == "__main__":
    main()
