# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install releases and inspect hardware without importing the robot pipeline."""

from __future__ import annotations

import fcntl
import json
import math
import os
import platform
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

from .can_netlink import CanLink
from .hardware import can_lock, controller_pids, system_binary, validate_interface


# The launcher rewrites these files when hardware or saved calibration changes.
MUTABLE_RELEASE_FILES = frozenset({"bundle/deployment.json"})


def config_path() -> Path:
    return (
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "curobo-deploy/installation.json"
    )


def data_path() -> Path:
    return (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        / "curobo-deploy"
    )


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_release(root: Path) -> dict:
    metadata = json.loads((root / "release.json").read_text())
    if metadata.get("schema") != "curobo-deploy.application/1":
        raise ValueError("Unsupported application installer")
    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", metadata.get("id", "")):
        raise ValueError("Invalid release ID")
    if metadata.get("machine") not in ("aarch64", "x86_64"):
        raise ValueError("Unsupported target CPU")
    for name, size in metadata["files"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Invalid release file: {name}")
        if name not in MUTABLE_RELEASE_FILES and path.stat().st_size != size:
            raise ValueError(f"Incomplete release file: {name}")
    for name in (
        "runtime/bin/robot-pipeline",
        "runtime/bin/yam_controller",
        "runtime/bin/robot-launcher",
        "bundle/deployment.json",
    ):
        if not (root / name).is_file():
            raise ValueError(f"Missing application component: {name}")
    return metadata


def compatibility(root: Path) -> list[str]:
    metadata = load_release(root)
    errors = []
    if platform.machine() != metadata["machine"]:
        errors.append(
            f"Requires {metadata['machine']}; this machine is {platform.machine()}"
        )
    abi = f"{sys.version_info.major}.{sys.version_info.minor}"
    if abi != metadata["python"]:
        errors.append(f"Requires Python {metadata['python']}; system Python is {abi}")
    if shutil.disk_usage(root.parent).free < metadata["installed_bytes"] + (64 << 20):
        errors.append("Insufficient free space for installation")
    return errors


def runtime_dependencies(root: Path) -> list[str]:
    errors = []
    probe = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            "-c",
            'import sys, ctypes; sys.path.insert(0, sys.argv[1]); import numpy; import PIL; import scipy.optimize; import scipy.spatial; import robot_pipeline._calibration; ctypes.CDLL(sys.argv[1] + "/lib/warp.so")',
            str(root / "runtime"),
        ],
        env=runtime_env(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if probe.returncode:
        detail = (
            probe.stderr.strip().splitlines()[-1]
            if probe.stderr.strip()
            else "missing NumPy, Pillow, or SciPy"
        )
        errors.append(f"Runtime Python dependencies unavailable: {detail}")
    encoder = subprocess.run(
        [
            "/usr/bin/python3",
            "-I",
            "-c",
            'import ctypes; ctypes.CDLL("libnvidia-encode.so.1")',
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if encoder.returncode:
        errors.append(
            "The current viewer/recorder requires libnvidia-encode.so.1; this platform needs a compatible encoding backend"
        )
    for name in ("sudo",):
        try:
            system_binary(name)
        except RuntimeError as error:
            errors.append(str(error))
    try:
        camera_tool(root)
    except RuntimeError as error:
        errors.append(str(error))
    # Import each extension in an isolated process: the dynamic loader reports
    # missing libraries without requiring ldd or opening a camera/controller.
    native = subprocess.run(
        ["/usr/bin/python3", "-I", "-c",
         'import sys; sys.path.insert(0, sys.argv[1]); import robot_viz._viz; import robot_viz._video; import robot_pipeline._deployment; import robot_pipeline._execution',
         str(root / "runtime")], env=runtime_env(root), capture_output=True,
        text=True, timeout=20)
    if native.returncode:
        errors.append("Native runtime unavailable: " + native.stderr.strip())
    return list(dict.fromkeys(errors))


def runtime_env(root: Path, state: Path | None = None) -> dict:
    env = dict(os.environ)
    runtime = root / "runtime"
    env["PYTHONPATH"] = str(runtime)
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = ":".join(
        str(runtime / name)
        for name in ("lib", "tensorrt_libs", "robot_pipeline", "robot_viz")
    )
    if (runtime / "lib/warp.so").is_file():
        env["CUROBO_WARP_LIBRARY"] = str(runtime / "lib/warp.so")
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    if state is not None:
        env["ROBOT_PIPELINE_STATE_DIR"] = str(state)
    return env


def can_interfaces(sys_net: Path = Path("/sys/class/net")) -> list[dict]:
    result = []
    for path in sorted(sys_net.iterdir()):
        try:
            validate_interface(path.name, sys_net)
            device = (path / "device").resolve()
            label = "CAN adapter"
            for parent in (device, *device.parents):
                if (parent / "product").is_file():
                    label = (parent / "product").read_text().strip()
                    break
            result.append(dict(name=path.name, device=str(device), label=label))
        except (OSError, ValueError):
            continue
    return result


def cameras(
    dev: Path = Path("/dev"), sys_video: Path = Path("/sys/class/video4linux")
) -> list[dict]:
    paths = []
    for folder in ("v4l/by-id", "v4l/by-path"):
        paths.extend(sorted((dev / folder).glob("*")))
    paths.extend(sorted(dev.glob("video[0-9]*")))
    result, seen = [], set()
    for path in paths:
        try:
            real = path.resolve(strict=True)
            if real in seen or not stat.S_ISCHR(real.stat().st_mode):
                continue
            seen.add(real)
            usb = (sys_video / real.name / "device").resolve(strict=True)
            topology = usb.parent.name
            serial = ""
            for parent in (usb, *usb.parents):
                if (parent / "idVendor").is_file():
                    serial_file = parent / "serial"
                    serial = (
                        serial_file.read_text().strip() if serial_file.is_file() else ""
                    )
                    break
            label_file = sys_video / real.name / "name"
            result.append(
                dict(
                    path=str(path),
                    serial=serial,
                    usb_topology=topology,
                    name=label_file.read_text().strip(),
                )
            )
        except OSError:
            continue
    return result


def same_device_path(first: str | None, second: str | None) -> bool:
    if not first or not second:
        return first == second
    try:
        return Path(first).resolve() == Path(second).resolve()
    except OSError:
        return False


def check_can(settings: dict) -> str:
    name = settings.get("can_interface", "")
    validate_interface(name)
    identity = str((Path("/sys/class/net") / name / "device").resolve())
    if settings.get("can_device") != identity:
        raise ValueError("CAN adapter changed; select it again in Hardware Setup")
    link = CanLink(name).details()
    info = link.get("linkinfo", {}).get("info_data", {})
    if "UP" not in link.get("flags", []) or info.get("state") in ("BUS-OFF", "STOPPED"):
        raise ValueError("CAN interface is down or bus-off; use Reset CAN")
    if info.get("bittiming", {}).get("bitrate") != settings["bitrate"]:
        raise ValueError("CAN bitrate differs from setup; use Reset CAN")
    return f"{name}: UP, {settings['bitrate']} bit/s, {info.get('state', 'unknown')}"


def camera_tool(root: Path | None = None) -> str:
    runtime = root / "runtime" if root is not None else Path(__file__).resolve().parents[1]
    path = runtime / "bin/robot-camera-probe"
    if not path.is_file():
        raise RuntimeError("Missing native robot-camera-probe; rebuild/install the launcher")
    return str(path)


def check_camera(camera: dict, approved: dict, *, root: Path | None = None) -> str:
    if not camera["path"].startswith("/dev/v4l/by-"):
        raise ValueError("Select a stable /dev/v4l/by-id or by-path camera port")
    if camera["serial"] and camera["serial"] != approved["identity"]:
        raise ValueError("Camera serial differs from the camera used for calibration")
    result = subprocess.run(
        [camera_tool(root), "check", camera["path"]],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.stdout.strip() != "2560x720 YUYV":
        raise ValueError(
            "Camera does not advertise the required 2560x720 YUYV stereo mode"
        )
    return (
        f"{camera['name']}: stereo capture supported; use Preview to verify live frames"
    )


def capture_camera(camera: dict, *, root: Path | None = None) -> bytes:
    """Capture one frame and return a 640x360 left-eye RGB preview."""
    import numpy as np

    result = subprocess.run([camera_tool(root), "capture", camera["path"]],
                            check=True, capture_output=True, timeout=15)
    data = result.stdout
    if len(data) != 2560 * 720 * 2:
        raise ValueError("Camera returned an incomplete stereo frame")
    pairs = np.frombuffer(data, np.uint8).reshape(720, 1280, 4)[::2, :640]
    y, u, v = (
        pairs[..., 0].astype(np.int32) - 16,
        pairs[..., 1].astype(np.int32) - 128,
        pairs[..., 3].astype(np.int32) - 128,
    )
    rgb = np.stack(
        (
            (298 * y + 409 * v + 128) >> 8,
            (298 * y - 100 * u - 208 * v + 128) >> 8,
            (298 * y + 516 * u + 128) >> 8,
        ),
        axis=-1,
    )
    return np.clip(rgb, 0, 255).astype(np.uint8).tobytes()


def listen_motors(name: str, duration: float = 2.0) -> list[int]:
    """Listen only. Disabled motors may be silent; no commands are transmitted."""
    ids = set()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as client:
        filters = b"".join(struct.pack("=II", i + 16, 0xC00007FF) for i in range(1, 8))
        client.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        client.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 0)
        client.bind((name,))
        end = time.monotonic() + duration
        while len(ids) < 7 and time.monotonic() < end:
            client.settimeout(max(0.001, end - time.monotonic()))
            try:
                frame = client.recv(16)
            except socket.timeout:
                break
            if len(frame) == 16:
                identifier, length, data = struct.unpack("=IB3x8s", frame)
                if 17 <= identifier <= 23 and length == 8:
                    ids.add(identifier - 16)
    return sorted(ids)


STATE_HEADER = struct.Struct("<IIII")
STATE_PAYLOAD = struct.Struct("<IIQQQQ42dIIIIQ")


def workspace_lock():
    """Share the existing desktop launcher's lock as well as locking new releases."""
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime / "curobo-desktop-app.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise RuntimeError(
            "Another workspace owns the controller connection"
        ) from error
    return lock


def controller_ready(settings: dict, *, workspace_owned=False) -> bool:
    """Read feedback only while holding the single-client workspace lock."""
    try:
        guard = nullcontext() if workspace_owned else workspace_lock()
        with guard, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(0.1)
            client.connect(settings["controller_socket"])
            packet = client.recv(STATE_HEADER.size + STATE_PAYLOAD.size + 1)
        if len(packet) != STATE_HEADER.size + STATE_PAYLOAD.size:
            return False
        if STATE_HEADER.unpack_from(packet) != (0x314D4159, 2, 2, STATE_PAYLOAD.size):
            return False
        state = STATE_PAYLOAD.unpack_from(packet, STATE_HEADER.size)
        age_ns = time.monotonic_ns() - state[3]
        return (
            state[:2] == (2, 7)
            and 0 <= age_ns < 500_000_000
            and state[48] == 1
            and state[50] == 0
            and state[51] == 0
            and all(math.isfinite(value) for value in state[6:48])
        )
    except (OSError, RuntimeError, KeyError, struct.error):
        return False


def desktop_path() -> Path | None:
    """Respect the user's Desktop location without invoking a shell."""
    home = Path.home()
    config = (
        Path(os.environ.get("XDG_CONFIG_HOME", home / ".config")) / "user-dirs.dirs"
    )
    if config.is_file():
        for line in config.read_text().splitlines():
            if not line.strip().startswith("XDG_DESKTOP_DIR="):
                continue
            try:
                values = shlex.split(line.split("=", 1)[1], comments=True)
            except ValueError:
                continue
            if len(values) != 1:
                continue
            value = values[0]
            for prefix in ("$HOME", "${HOME}"):
                if value == prefix or value.startswith(prefix + "/"):
                    value = str(home) + value[len(prefix) :]
                    break
            directory = Path(value)
            if directory.is_absolute():
                return None if directory == home else directory
    return home / "Desktop"


def install_release(
    source: Path,
    *,
    config: Path | None = None,
    data: Path | None = None,
    applications: Path | None = None,
) -> dict:
    source = source.resolve()
    metadata = load_release(source)
    errors = compatibility(source)
    if errors:
        raise ValueError("\n".join(errors))
    if controller_pids():
        raise RuntimeError(
            "Stop the controller before installing or switching releases"
        )
    config, data = config or config_path(), data or data_path()
    data.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(data).free < metadata["installed_bytes"] + (64 << 20):
        raise ValueError("Insufficient free space at the installation destination")
    with (data / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        releases = data / "releases"
        releases.mkdir(exist_ok=True)
        destination = releases / metadata["id"]
        if destination.exists():
            raise FileExistsError(
                f"Release {metadata['id']} is already installed; choose it in the launcher"
            )
        settings = json.loads(config.read_text()) if config.exists() else {}
        settings.update(
            schema="curobo-deploy.installation/1", state=str(data / "state")
        )
        settings.setdefault("bitrate", 1000000)
        with ExitStack() as rollback:
            with tempfile.TemporaryDirectory(prefix=".staging-", dir=releases) as temporary:
                staged = Path(temporary) / metadata["id"]
                shutil.copytree(source, staged, symlinks=True)
                load_release(staged)
                settings["release"] = str(staged)
                # Validate saved camera identity before promoting or changing the active release.
                apply_settings(settings)
                defaults = staged / "defaults"
                if defaults.is_dir():
                    for source_file in defaults.rglob("*"):
                        if not source_file.is_file():
                            continue
                        target = Path(settings["state"]) / source_file.relative_to(defaults)
                        if target.exists():
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                            default_temporary = Path(stream.name)
                        try:
                            shutil.copy2(source_file, default_temporary)
                            default_temporary.replace(target)
                            rollback.callback(target.unlink, missing_ok=True)
                        finally:
                            default_temporary.unlink(missing_ok=True)
                staged.rename(destination)
                rollback.callback(shutil.rmtree, destination)
            settings["release"] = str(destination)
            write_json(config, settings)
            # Configuration publication commits the release and newly created defaults.
            rollback.pop_all()
        applications = (
            applications
            or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
            / "applications"
        )
        applications.mkdir(parents=True, exist_ok=True)

        def quote(value):
            escaped = (
                str(value).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
            )
            return '"' + escaped.replace("$", "\\$").replace("`", "\\`") + '"'

        shutil.copy2(Path(__file__).with_name("active.py"), data / "launch.py")
        command = f"/usr/bin/python3 -I {quote(data / 'launch.py')} {quote(config)}"
        entry = (
            "[Desktop Entry]\nType=Application\nName=cuRobo Robot Launcher\n"
            f"Exec={command}\nIcon=input-gaming\nTerminal=false\nCategories=Science;Robotics;\n"
        )
        (applications / "curobo-deploy.desktop").write_text(entry)
        desktop = desktop_path()
        if desktop is not None:
            desktop.mkdir(parents=True, exist_ok=True)
            target = desktop / "curobo-robot-launcher.desktop"
            with tempfile.NamedTemporaryFile(
                mode="w", dir=desktop, delete=False
            ) as stream:
                stream.write(entry)
                temporary = Path(stream.name)
            temporary.chmod(0o755)
            temporary.replace(target)
            # Some desktops require the user to select "Allow Launching" once.
        return settings


def configured_manifest(root: Path, settings: dict) -> dict:
    manifest_path = root / "bundle/deployment.json"
    manifest = json.loads(manifest_path.read_text())
    runtime = (
        Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        / "curobo-deploy"
    )
    settings["controller_socket"] = str(runtime / "control.sock")
    manifest["controller_socket"] = settings["controller_socket"]
    if settings.get("camera"):
        camera = settings["camera"]
        approved = manifest["cameras"][0]
        if camera["serial"] and camera["serial"] != approved["identity"]:
            raise ValueError(
                "Saved camera serial does not match this release calibration"
            )
        approved["device"] = camera["path"]
        approved["usb_topology"] = camera["usb_topology"]
    saved_calibration = (
        Path(settings.get("state", data_path() / "state"))
        / "calibration/camera_from_robot.json"
    )
    if saved_calibration.is_file():
        record = json.loads(saved_calibration.read_text())
        if (
            record.get("camera_serial") != manifest["cameras"][0]["identity"]
            or record.get("validation") != "operator_visually_confirmed"
        ):
            raise ValueError(
                "Saved camera calibration is unconfirmed or belongs to another camera"
            )
        from robot_pipeline.transforms import validate_transform

        transform = validate_transform(
            record["robot_from_camera"], "saved camera calibration"
        )
        manifest["cameras"][0]["robot_from_camera"] = transform.reshape(-1).tolist()
    # CPU pinning from a build workstation must not carry over to another machine.
    manifest["source"].pop("gpu_owner_cpu", None)
    manifest["source"].pop("gpu_owner_rt_priority", None)
    return manifest


def apply_settings(settings: dict):
    root = Path(settings["release"])
    manifest = configured_manifest(root, settings)
    Path(settings["controller_socket"]).parent.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "bundle/deployment.json"
    write_json(manifest_path, manifest)
    Path(settings["state"]).mkdir(parents=True, exist_ok=True)


def validate_bundle(root: Path, settings: dict) -> str:
    manifest = configured_manifest(root, dict(settings))
    # Keep the temporary manifest beside its assets so path containment checks remain effective.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", dir=root / "bundle"
    ) as stream:
        json.dump(manifest, stream)
        stream.flush()
        result = subprocess.run(
            [
                str(root / "runtime/bin/robot-pipeline"),
                "--bundle",
                stream.name,
                "--validate-only",
            ],
            env=runtime_env(root),
            capture_output=True,
            text=True,
            timeout=60,
        )
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout.strip()


def privileged(root: Path, action: str, *arguments: str) -> str:
    runtime = root / "runtime"
    env = dict(os.environ, SUDO_ASKPASS=str(runtime / "bin/curobo-askpass"))
    result = subprocess.run(
        [
            system_binary("sudo"),
            "-A",
            "-k",
            "--",
            "/usr/bin/python3",
            "-I",
            str(runtime / "curobo_launcher/hardware.py"),
            action,
            *arguments,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=660,
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip() or "Administrator operation was cancelled or failed"
        )
    return result.stdout.strip()


def validate_controller_profile(profile: dict):
    allowed = {"cpu", "rt_priority", "strict_rt", "housekeeping_cpus"}
    if not isinstance(profile, dict) or set(profile) - allowed:
        raise ValueError("Unsupported controller profile fields")
    for key, maximum in (("cpu", 1023), ("rt_priority", 99)):
        if key in profile and (
            type(profile[key]) is not int or not 0 <= profile[key] <= maximum
        ):
            raise ValueError(f"Invalid controller {key}")
    if "strict_rt" in profile and type(profile["strict_rt"]) is not bool:
        raise ValueError("strict_rt must be boolean")
    if "housekeeping_cpus" in profile:
        cpus = profile["housekeeping_cpus"]
        if (
            not isinstance(cpus, list)
            or not cpus
            or any(type(cpu) is not int or not 0 <= cpu <= 1023 for cpu in cpus)
            or len(set(cpus)) != len(cpus)
            or profile.get("cpu") in cpus
        ):
            raise ValueError(
                "Housekeeping CPUs must be unique and exclude the controller CPU"
            )


class Processes:
    def __init__(self):
        self.children = {}
        self.locks = {}
        self.logs = {}

    def refresh(self):
        finished = []
        for name, child in list(self.children.items()):
            code = child.poll()
            if code is not None:
                finished.append((name, code))
                del self.children[name]
                self.logs.pop(name).close()
                lock = self.locks.pop(name, None)
                if lock is not None:
                    lock.close()
        return finished

    def start(self, name: str, settings: dict):
        self.refresh()
        if name in self.children or any(
            mode in self.children for mode in ("preview", "operate", "calibration")
        ):
            raise RuntimeError(
                "Close the current workspace before starting another action"
            )
        root, state = Path(settings["release"]), Path(settings["state"])
        profile = load_release(root).get("controller_profile", {})
        validate_controller_profile(profile)
        if name == "controller":
            if controller_pids():
                raise RuntimeError("A robot controller is already running")
            check_can(settings)
            lock = can_lock(settings["can_interface"])
            command = [
                str(root / "runtime/bin/yam_controller"),
                "--can",
                settings["can_interface"],
                "--arm",
                "--socket",
                settings["controller_socket"],
            ]
            for key, flag in (("cpu", "--cpu"), ("rt_priority", "--rt-priority")):
                if key in profile:
                    command += [flag, str(profile[key])]
            if profile.get("strict_rt"):
                command.append("--strict-rt")
        else:
            lock = workspace_lock()
            command = [
                "/usr/bin/python3",
                str(root / "runtime/bin/robot-pipeline-ui"),
                "--bundle",
                str(root / "bundle"),
            ]
            if name in ("operate", "calibration"):
                if not controller_ready(settings, workspace_owned=True):
                    lock.close()
                    raise RuntimeError(
                        "Wait for fresh, fault-free controller feedback before opening the workspace"
                    )
                if name == "calibration":
                    command = [
                        "/usr/bin/python3",
                        "-I",
                        str(root / "runtime/bin/robot-camera-calibration"),
                        "--root",
                        str(root),
                        "--state",
                        settings["state"],
                        "--controller-socket",
                        settings["controller_socket"],
                    ]
                else:
                    command.append("--execute")
        if profile.get("housekeeping_cpus"):
            cpus = profile["housekeeping_cpus"]
            if not set(cpus).issubset(os.sched_getaffinity(0)):
                if lock:
                    lock.close()
                raise RuntimeError(
                    "Target CPU affinity differs from this release profile"
                )
            command = [
                "/usr/bin/python3", "-I",
                str(root / "runtime/curobo_launcher/affinity.py"),
                ",".join(map(str, cpus)),
                *command,
            ]
        log_dir = state / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = (log_dir / f"{name}.log").open("a")
        try:
            child = subprocess.Popen(
                command,
                env=runtime_env(root, state),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),) if lock else (),
            )
        except BaseException:
            log.close()
            if lock:
                lock.close()
            raise
        self.children[name], self.logs[name] = child, log
        if lock:
            self.locks[name] = lock

    def stop_controller(self):
        if any(mode in self.children for mode in ("preview", "operate", "calibration")):
            raise RuntimeError("Close the workspace before stopping the controller")
        child = self.children.get("controller")
        if child is None:
            raise RuntimeError("This launcher does not own the running controller")
        child.send_signal(signal.SIGINT)
