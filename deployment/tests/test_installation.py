# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installer transactions and hardware interlocks; no physical devices or sudo."""

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curobo_launcher import core, hardware
from package_application import (
    PIPELINE_MODULES,
    REQUIRED_BINDINGS,
    build_installer,
    build_payload,
)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    (tmp_path / "xdg-config").mkdir()
    (tmp_path / "xdg-config/user-dirs.dirs").write_text(
        f'XDG_DESKTOP_DIR="{tmp_path / "Desktop"}"\n'
    )
    install, bundle = tmp_path / "prefix", tmp_path / "bundle"
    (install / "bin").mkdir(parents=True)
    for name in ("robot-pipeline", "yam_controller", "robot-camera-probe"):
        shutil.copy2("/bin/true", install / "bin" / name)
    (install / "bin/robot-pipeline-ui").write_text("# runtime launcher\n")
    for name in PIPELINE_MODULES:
        path = install / "robot_pipeline" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.suffix == ".json" else "# runtime module\n")
    abi = f"{sys.version_info.major}{sys.version_info.minor}"
    for module in REQUIRED_BINDINGS:
        shutil.copy2(
            "/bin/true",
            install
            / "robot_pipeline"
            / f"{module}.cpython-{abi}-{platform.machine()}-linux-gnu.so",
        )
    kernels = install / "share/calibration-kernels"
    kernels.mkdir(parents=True)
    (kernels / "pose_calibration.meta").write_text(
        "curobo-pose-calibration 1\n1.18.0\n120\nquery 0\nreduce 32\n"
    )
    (kernels / "pose_calibration.sm_120.cubin").write_bytes(b"kernel fixture")
    cluster = install / "share/cluster-sphere-fit"
    cluster.mkdir(parents=True)
    (cluster / "cluster_sphere_fit.meta").write_text(
        "curobo-cluster-sphere-fit 1\n1.17.0\n120\n128\ncluster_sphere_fit.sm_120.cubin\n"
        + "kernel 0\n" * 5
    )
    (cluster / "cluster_sphere_fit.sm_120.cubin").write_bytes(b"cluster kernel fixture")
    (install / "lib").mkdir()
    shutil.copy2("/bin/true", install / "lib/warp.so")
    (install / "robot_viz").mkdir()
    for name in ("__init__.py", "web.py"):
        (install / "robot_viz" / name).write_text("# viewer\n")
    shutil.copy2(
        "/bin/true",
        install / "robot_viz" / f"_viz.cpython-{abi}-{platform.machine()}-linux-gnu.so",
    )
    shutil.copy2("/bin/true", install / "robot_viz" / f"_video.cpython-{abi}-{platform.machine()}-linux-gnu.so")
    bundle.mkdir()
    (bundle / "engine.plan").write_bytes(b"engine fixture")
    (bundle / "deployment.json").write_text(
        json.dumps(
            dict(
                schema="robot_deploy.deployment/4",
                identity="fixture",
                gpu_arch=120,
                tensorrt_version=101601,
                source=dict(kind="camera", gpu_owner_cpu=99, gpu_owner_rt_priority=80),
                cameras=[
                    dict(
                        identity="camera-serial",
                        device="/dev/v4l/by-id/old",
                        usb_topology="old",
                    )
                ],
                controller_socket="/old-user/control.sock",
            )
        )
    )
    return install, bundle


def payload(prepared, tmp_path, name="0.1-test"):
    install, bundle = prepared
    root = tmp_path / name
    build_payload(install, bundle, root, name)
    return root


def test_self_extracting_installer_can_be_inspected_without_gui_or_hardware(
    prepared, tmp_path
):
    install, bundle = prepared
    output = tmp_path / "operator installer.run"
    metadata = build_installer(install, bundle, output, "0.1-test")
    for name in ("LICENSE", "LICENSE_ASSETS", "THIRD_PARTY_NOTICES.md"):
        assert name in metadata["files"]
    result = subprocess.run(
        [str(output), "--inspect"],
        capture_output=True,
        text=True,
        timeout=20,
        env=dict(os.environ, XDG_CACHE_HOME=str(tmp_path / "cache")),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == metadata
    assert not list((tmp_path / "cache/curobo-deploy/installers").iterdir())
    assert (
        "import torch"
        not in (Path(__file__).parents[1] / "curobo_launcher/core.py").read_text()
    )


def test_install_upgrade_preserves_settings_and_previous_release(
    prepared, tmp_path, monkeypatch
):
    first = payload(prepared, tmp_path)
    config, data, desktop = (
        tmp_path / "config.json",
        tmp_path / "data",
        tmp_path / "desktop",
    )
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    shortcut = core.desktop_path() / "curobo-robot-launcher.desktop"
    shortcut.parent.mkdir()
    shortcut.write_text("[Desktop Entry]\nExec=/old/robot-launcher\n")
    settings = core.install_release(
        first, config=config, data=data, applications=desktop
    )
    assert shortcut.read_bytes() == (desktop / "curobo-deploy.desktop").read_bytes()
    assert "/old/robot-launcher" not in shortcut.read_text()
    assert os.access(shortcut, os.X_OK)
    state = Path(settings["state"])
    (state / "calibration.json").write_text('{"pose": 123}')
    settings.update(
        can_interface="can0",
        can_device="/sys/devices/adapter",
        bitrate=1000000,
        camera=dict(
            path="/dev/v4l/by-id/camera", serial="camera-serial", usb_topology="port"
        ),
    )
    core.write_json(config, settings)
    old = Path(settings["release"])
    second = payload(prepared, tmp_path, name="0.2-test")
    upgraded = core.install_release(
        second, config=config, data=data, applications=desktop
    )
    assert old.is_dir() and Path(upgraded["release"]).is_dir()
    assert upgraded["camera"] == settings["camera"]
    assert (state / "calibration.json").read_text() == '{"pose": 123}'
    manifest = json.loads(
        (Path(upgraded["release"]) / "bundle/deployment.json").read_text()
    )
    assert manifest["cameras"][0]["device"] == "/dev/v4l/by-id/camera"
    assert manifest["controller_socket"].startswith(str(tmp_path / "run"))
    assert "gpu_owner_cpu" not in manifest["source"]
    assert (desktop / "curobo-deploy.desktop").is_file()
    assert shortcut.read_bytes() == (desktop / "curobo-deploy.desktop").read_bytes()
    # Mutable hardware configuration is separate from the immutable file inventory.
    core.load_release(Path(upgraded["release"]))
    with pytest.raises(FileExistsError):
        core.install_release(second, config=config, data=data, applications=desktop)


def test_desktop_directory_respects_localized_xdg_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    path = tmp_path / "config/user-dirs.dirs"
    path.write_text('XDG_DESKTOP_DIR="$HOME/Robot Desktop"\n')
    assert core.desktop_path() == tmp_path / "home/Robot Desktop"
    path.write_text('XDG_DESKTOP_DIR="$HOME"\n')
    assert core.desktop_path() is None


def test_wrong_cpu_and_truncated_payload_are_rejected(prepared, tmp_path, monkeypatch):
    root = payload(prepared, tmp_path)
    monkeypatch.setattr(core.platform, "machine", lambda: "unsupported")
    assert "Requires" in core.compatibility(root)[0]
    with pytest.raises(ValueError, match="Requires"):
        core.install_release(root, config=tmp_path / "config", data=tmp_path / "data")
    (root / "bundle/engine.plan").write_bytes(b"x")
    with pytest.raises(ValueError, match="Incomplete release"):
        core.load_release(root)


def test_installer_refuses_path_escape(prepared, tmp_path):
    root = payload(prepared, tmp_path)
    metadata = json.loads((root / "release.json").read_text())
    outside = tmp_path / "outside"
    outside.write_bytes(b"x")
    metadata["files"]["../outside"] = 1
    core.write_json(root / "release.json", metadata)
    with pytest.raises(ValueError, match="Invalid release file"):
        core.load_release(root)


def test_packager_rejects_mismatched_gpu_kernels_and_python_abis(prepared, tmp_path):
    install, bundle = prepared
    (bundle / "kernel.sm_89.cubin").write_bytes(b"kernel")
    with pytest.raises(ValueError, match="GPU kernel architecture"):
        build_payload(install, bundle, tmp_path / "wrong-gpu", "wrong-gpu")
    (bundle / "kernel.sm_89.cubin").unlink()
    binding = next((install / "robot_viz").glob("*.so"))
    binding.rename(binding.with_name("_viz.cpython-39-x86_64-linux-gnu.so"))
    with pytest.raises(ValueError, match="Python ABI"):
        build_payload(install, bundle, tmp_path / "wrong-abi", "wrong-abi")


def test_install_does_not_run_native_programs_or_sudo(prepared, tmp_path, monkeypatch):
    root = payload(prepared, tmp_path)
    monkeypatch.setattr(core, "controller_pids", lambda: [])

    def forbidden(*args, **kwargs):
        pytest.fail("Installation attempted to execute a process")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    core.install_release(
        root,
        config=tmp_path / "config",
        data=tmp_path / "data",
        applications=tmp_path / "desktop",
    )


def can_tree(tmp_path):
    net, proc = tmp_path / "net", tmp_path / "proc"
    (net / "can0").mkdir(parents=True)
    (net / "can0/type").write_text("280")
    proc.mkdir()
    return net, proc


def can_details(rate=1000000):
    return dict(
        flags=["UP"],
        linkinfo=dict(
            info_kind="can",
            info_data=dict(state="ERROR-ACTIVE", bittiming=dict(bitrate=rate)),
        ),
    )


class FakeLink:
    def __init__(self, name, *, details=None):
        self.state = details or can_details()
        self.calls = []

    def details(self):
        return self.state

    def set_up(self, up):
        self.calls.append(("up", up))

    def set_bitrate(self, rate):
        self.calls.append(("bitrate", rate))


def test_can_reset_brings_up_adapter_without_bus_off_restart_support(tmp_path):
    net, proc = can_tree(tmp_path)
    link = FakeLink("can0")
    device = str((net / "can0/device").resolve())
    hardware.reset_can("can0", 1000000, device, link_factory=lambda _: link, sys_net=net, proc=proc)
    assert link.calls == [("up", False), ("bitrate", 1000000), ("up", True)]


@pytest.mark.parametrize(
    "reason", ["controller", "locked", "wrong-device", "bad-name", "bad-rate"]
)
def test_can_reset_refuses_unsafe_or_invalid_requests(tmp_path, reason):
    net, proc = can_tree(tmp_path)
    if reason == "controller":
        (proc / "123").mkdir()
        (proc / "123/comm").write_text("yam_controller\n")
    lock = hardware.can_lock("can0") if reason == "locked" else None
    try:
        with pytest.raises((ValueError, RuntimeError)):
            hardware.reset_can(
                "can0;reboot" if reason == "bad-name" else "can0",
                0 if reason == "bad-rate" else 1000000,
                "/wrong"
                if reason == "wrong-device"
                else str((net / "can0/device").resolve()),
                sys_net=net,
                proc=proc,
                link_factory=lambda *a: pytest.fail("Unsafe reset accessed netlink"),
            )
    finally:
        if lock:
            lock.close()


def test_can_reset_detects_wrong_bitrate_after_commands(tmp_path):
    net, proc = can_tree(tmp_path)
    with pytest.raises(RuntimeError, match="bitrate verification"):
        hardware.reset_can(
            "can0",
            1000000,
            str((net / "can0/device").resolve()),
            sys_net=net,
            proc=proc,
            link_factory=lambda name: FakeLink(name, details=can_details(500000)),
        )


def test_sudo_cancellation_does_not_retry_or_log_password(tmp_path, monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["env"]["SUDO_ASKPASS"].endswith("/runtime/bin/curobo-askpass")
        return SimpleNamespace(
            returncode=1, stderr="Authentication cancelled", stdout=""
        )

    monkeypatch.setattr(core.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="Authentication cancelled"):
        core.privileged(
            tmp_path, "reset-can", "can0", "1000000", "--device", "/sys/devices/adapter"
        )
    assert len(calls) == 1
    assert calls[0][1:6] == ["-A", "-k", "--", "/usr/bin/python3", "-I"]


def test_camera_mismatch_is_rejected_before_capture(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Mismatched camera was opened")

    monkeypatch.setattr(core.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="serial differs"):
        core.check_camera(
            dict(path="/dev/v4l/by-id/camera", serial="wrong"),
            dict(identity="approved"),
        )


def test_motor_probe_never_sends_frames(monkeypatch):
    class PassiveSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def setsockopt(self, *args):
            pass

        def bind(self, *args):
            pass

        def settimeout(self, *args):
            pass

        def recv(self, *args):
            raise socket.timeout()

    monkeypatch.setattr(core.socket, "socket", lambda *args: PassiveSocket())
    assert core.listen_motors("can0", duration=0.01) == []


def test_failed_upgrade_keeps_active_release_and_removes_staging(
    prepared, tmp_path, monkeypatch
):
    first = payload(prepared, tmp_path)
    config, data, desktop = tmp_path / "config", tmp_path / "data", tmp_path / "desktop"
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    settings = core.install_release(
        first, config=config, data=data, applications=desktop
    )
    settings["camera"] = dict(
        path="/dev/v4l/by-id/camera", serial="another-camera", usb_topology="port"
    )
    core.write_json(config, settings)
    before = config.read_bytes()
    second = payload(prepared, tmp_path, name="wrong-camera")
    with pytest.raises(ValueError, match="camera serial"):
        core.install_release(second, config=config, data=data, applications=desktop)
    assert config.read_bytes() == before
    assert not (data / "releases/wrong-camera").exists()
    assert not list((data / "releases").glob(".staging-*"))


@pytest.mark.parametrize("failure", ["default_copy", "config_write"])
def test_failed_upgrade_can_be_retried_without_partial_state(prepared, tmp_path, monkeypatch, failure):
    first = payload(prepared, tmp_path)
    config, data, desktop = tmp_path / "config", tmp_path / "data", tmp_path / "desktop"
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    settings = core.install_release(first, config=config, data=data, applications=desktop)
    state = Path(settings["state"])
    (state / "viewer_settings.json").write_text('{"existing": true}')
    previous = config.read_bytes()
    defaults = tmp_path / "defaults"
    defaults.mkdir()
    for name in ("viewer_settings.json", "viewer_object_regions.json"):
        (defaults / name).write_text('{"new": true}')
    second = tmp_path / "upgrade"
    build_payload(*prepared, second, "upgrade", state_defaults=defaults)
    original_copy, original_json = core.shutil.copy2, core.write_json

    def copy(source, destination, *args, **kwargs):
        if Path(source).name == "viewer_object_regions.json" and Path(destination).parent == state:
            Path(destination).write_bytes(b"partial")
            raise OSError("controlled default copy failure")
        return original_copy(source, destination, *args, **kwargs)

    def write(path, value):
        if path == config:
            raise OSError("controlled configuration write failure")
        return original_json(path, value)

    with monkeypatch.context() as patch:
        if failure == "default_copy":
            patch.setattr(core.shutil, "copy2", copy)
        else:
            patch.setattr(core, "write_json", write)
        with pytest.raises(OSError, match="controlled"):
            core.install_release(second, config=config, data=data, applications=desktop)
    assert config.read_bytes() == previous
    assert Path(settings["release"]).is_dir()
    assert not (data / "releases/upgrade").exists()
    assert not list((data / "releases").glob(".staging-*"))
    assert (state / "viewer_settings.json").read_text() == '{"existing": true}'
    assert not (state / "viewer_object_regions.json").exists()
    upgraded = core.install_release(second, config=config, data=data, applications=desktop)
    assert Path(upgraded["release"]).name == "upgrade"
    assert json.loads((state / "viewer_object_regions.json").read_text()) == {"new": True}


@pytest.mark.parametrize(
    "failure", ["none", "fault", "startup", "stale", "nan", "short"]
)
def test_controller_readiness_requires_fresh_fault_free_feedback(monkeypatch, failure):
    import time

    values = [2, 7, 0, time.monotonic_ns(), 0, 0] + [0.0] * 42 + [1, 0, 0, 0, 0]
    if failure == "fault":
        values[50] = 1
    if failure == "startup":
        values[48] = 0
    if failure == "stale":
        values[3] -= 1_000_000_000
    if failure == "nan":
        values[6] = float("nan")
    packet = core.STATE_HEADER.pack(
        0x314D4159, 2, 2, core.STATE_PAYLOAD.size
    ) + core.STATE_PAYLOAD.pack(*values)
    if failure == "short":
        packet = packet[:20]

    class StateSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, *args):
            pass

        def connect(self, *args):
            pass

        def recv(self, *args):
            return packet

    monkeypatch.setattr(core.socket, "socket", lambda *args: StateSocket())
    assert core.controller_ready(
        dict(controller_socket="/unused"), workspace_owned=True
    ) == (failure == "none")


def test_controller_readiness_does_not_replace_an_active_workspace_client(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with core.workspace_lock():
        # A connected workspace owns the lock, so no socket connection may be made.
        assert not core.controller_ready(dict(controller_socket="/must-not-connect"))


@pytest.mark.parametrize("complete", [True, False])
def test_camera_verification_requires_a_complete_live_frame(monkeypatch, complete):
    pytest.importorskip("numpy")

    def capture(argv, **kwargs):
        assert argv[1:] == ["capture", "/unused-camera"] and kwargs["timeout"] == 15
        return SimpleNamespace(stdout=bytes([235, 128, 235, 128]) * (1280 * 720 if complete else 1))

    monkeypatch.setattr(core, "camera_tool", lambda root=None: "/test/robot-camera-probe")
    monkeypatch.setattr(core.subprocess, "run", capture)
    if complete:
        image = core.capture_camera(dict(path="/unused-camera"))
        assert len(image) == 640 * 360 * 3
        assert set(image) == {255}
    else:
        with pytest.raises(ValueError, match="incomplete stereo frame"):
            core.capture_camera(dict(path="/unused-camera"))


def test_virtual_can_is_rejected_before_interface_changes(tmp_path):
    net, proc = can_tree(tmp_path)

    with pytest.raises(ValueError, match="physical CAN"):
        hardware.reset_can(
            "can0",
            1000000,
            str((net / "can0/device").resolve()),
            sys_net=net,
            proc=proc,
            link_factory=lambda name: FakeLink(name, details=dict(linkinfo=dict(info_kind="vcan"))),
        )


def test_desktop_entry_dispatches_the_selected_rollback_version(tmp_path, monkeypatch):
    from curobo_launcher import active

    config = tmp_path / "installation.json"
    old = tmp_path / "releases/old"
    core.write_json(
        config, dict(schema="curobo-deploy.installation/1", release=str(old))
    )
    calls = []
    monkeypatch.setattr(sys, "argv", ["launch.py", str(config)])
    monkeypatch.setattr(active.os, "execv", lambda *args: calls.append(args))
    active.main()
    assert calls[0][1][2] == str(old / "runtime/bin/robot-launcher")


def test_release_bundles_only_requested_runtime_dependencies_and_preserves_defaults(
    prepared, tmp_path, monkeypatch
):
    install, bundle = prepared
    libraries = tmp_path / "trt"
    libraries.mkdir()
    shutil.copy2("/bin/true", libraries / "libnvinfer.so.10")
    (libraries / "libnvinfer_builder_resource_sm89.so.10").write_bytes(
        b"not a runtime dependency"
    )
    vendor = tmp_path / "vendor/av"
    vendor.mkdir(parents=True)
    (vendor / "__init__.py").write_text('__version__="fixture"\n')
    defaults = tmp_path / "defaults"
    (defaults / "zed").mkdir(parents=True)
    (defaults / "viewer_settings.json").write_text('{"operator": 1}')
    (defaults / "zed/SN123.conf").write_text("factory calibration")
    profile = tmp_path / "controller.json"
    core.write_json(
        profile, dict(cpu=1, rt_priority=80, strict_rt=True, housekeeping_cpus=[0, 2])
    )
    root = tmp_path / "release-with-dependencies"
    metadata = build_payload(
        install,
        bundle,
        root,
        "release-with-dependencies",
        runtime_library_dirs=[libraries],
        python_packages=[vendor],
        state_defaults=defaults,
        controller_profile=profile,
    )
    assert (root / "runtime/lib/libnvinfer.so.10").is_file()
    assert not list(root.rglob("*builder_resource*"))
    assert (root / "runtime/av/__init__.py").is_file()
    assert metadata["controller_profile"]["strict_rt"]
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    settings = core.install_release(
        root,
        config=tmp_path / "config",
        data=tmp_path / "data",
        applications=tmp_path / "desktop",
    )
    state = Path(settings["state"])
    assert json.loads((state / "viewer_settings.json").read_text()) == {"operator": 1}
    assert (state / "zed/SN123.conf").read_text() == "factory calibration"


def test_controller_launch_keeps_target_affinity_and_realtime_policy(
    tmp_path, monkeypatch
):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        pytest.skip("Requires two available CPU IDs for affinity policy")
    profile = dict(
        cpu=cpus[0], rt_priority=80, strict_rt=True, housekeeping_cpus=cpus[1:2]
    )
    monkeypatch.setattr(
        core, "load_release", lambda root: dict(controller_profile=profile)
    )
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    monkeypatch.setattr(core, "check_can", lambda settings: "ready")
    calls = []
    monkeypatch.setattr(
        core.subprocess,
        "Popen",
        lambda command, **kw: (
            calls.append((command, kw)) or SimpleNamespace(poll=lambda: None)
        ),
    )
    processes = core.Processes()
    try:
        processes.start(
            "controller",
            dict(
                release=str(tmp_path),
                state=str(tmp_path / "state"),
                can_interface="test-can",
                controller_socket="/unused",
            ),
        )
        command = calls[0][0]
        assert command[:2] == ["/usr/bin/python3", "-I"]
        assert command[2].endswith("curobo_launcher/affinity.py")
        assert command[3] == str(cpus[1])
        assert command[-5:] == [
            "--cpu",
            str(cpus[0]),
            "--rt-priority",
            "80",
            "--strict-rt",
        ]
        assert "--arm" in command
        assert calls[0][1]["pass_fds"]
    finally:
        for value in processes.locks.values():
            value.close()
        for value in processes.logs.values():
            value.close()


def test_stable_camera_aliases_identify_the_same_device(tmp_path):
    device = tmp_path / "video0"
    device.touch()
    by_id, by_path = tmp_path / "by-id-camera", tmp_path / "by-path-camera"
    by_id.symlink_to(device)
    by_path.symlink_to(device)
    assert core.same_device_path(str(by_id), str(by_path))
    other = tmp_path / "video1"
    other.touch()
    assert not core.same_device_path(str(by_id), str(other))
    assert not core.same_device_path(str(by_id), None)


def test_camera_calibration_survives_upgrade_and_checks_camera_identity(
    prepared, tmp_path, monkeypatch
):
    monkeypatch.setattr(core, "controller_pids", lambda: [])
    data = tmp_path / "data"
    config = tmp_path / "config.json"
    applications = tmp_path / "applications"
    transform = [[1, 0, 0, 0.2], [0, 1, 0, -0.3], [0, 0, 1, 0.4], [0, 0, 0, 1]]
    saved = data / "state/calibration/camera_from_robot.json"
    core.write_json(
        saved,
        dict(
            camera_serial="camera-serial",
            validation="operator_visually_confirmed",
            robot_from_camera=transform,
        ),
    )
    first = payload(prepared, tmp_path, "calibration-first")
    settings = core.install_release(
        first, config=config, data=data, applications=applications
    )
    second = payload(prepared, tmp_path, "calibration-next")
    settings = core.install_release(
        second, config=config, data=data, applications=applications
    )
    manifest = json.loads(
        (Path(settings["release"]) / "bundle/deployment.json").read_text()
    )
    assert manifest["cameras"][0]["robot_from_camera"] == pytest.approx(
        [v for row in transform for v in row]
    )
    record = json.loads(saved.read_text())
    record["camera_serial"] = "wrong-camera"
    core.write_json(saved, record)
    with pytest.raises(ValueError, match="another camera"):
        core.configured_manifest(Path(settings["release"]), settings)


@pytest.mark.parametrize("manifest_in_inventory", [False, True])
def test_saved_calibration_does_not_invalidate_release(
    prepared, tmp_path, manifest_in_inventory
):
    root = payload(prepared, tmp_path)
    manifest = root / "bundle/deployment.json"
    original_size = manifest.stat().st_size
    metadata = core.load_release(root)
    assert "bundle/deployment.json" not in metadata["files"]
    if manifest_in_inventory:
        # Older or custom packagers may have inventoried this mutable file.
        metadata["files"]["bundle/deployment.json"] = original_size
        core.write_json(root / "release.json", metadata)
    state = tmp_path / "state"
    core.write_json(
        state / "calibration/camera_from_robot.json",
        dict(
            camera_serial="camera-serial",
            validation="operator_visually_confirmed",
            robot_from_camera=[
                [1, 0, 0, 0.2],
                [0, 1, 0, -0.3],
                [0, 0, 1, 0.4],
                [0, 0, 0, 1],
            ],
        ),
    )
    core.apply_settings(dict(release=str(root), state=str(state)))
    assert manifest.stat().st_size != original_size
    core.load_release(root)
    # Model assets must still pass the immutable inventory checks.
    (root / "bundle/engine.plan").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Incomplete release file: bundle/engine.plan"):
        core.load_release(root)


def test_calibration_uses_shared_workspace_and_never_starts_controller(
    prepared, tmp_path, monkeypatch
):
    root = payload(prepared, tmp_path)
    calls = []

    class Child:
        def poll(self):
            return None

    monkeypatch.setattr(core, "controller_ready", lambda *a, **kw: True)
    monkeypatch.setattr(
        core, "workspace_lock", lambda: (tmp_path / "workspace.lock").open("a")
    )
    monkeypatch.setattr(
        core.subprocess, "Popen", lambda argv, **kw: calls.append(argv) or Child()
    )
    processes = core.Processes()
    settings = dict(
        release=str(root),
        state=str(tmp_path / "state"),
        controller_socket="/private/test.sock",
    )
    processes.start("calibration", settings)
    assert calls[0][:2] == ["/usr/bin/python3", "-I"]
    assert calls[0][2].endswith("/runtime/bin/robot-camera-calibration")
    assert "--controller-socket" in calls[0] and "--arm" not in calls[0]
    with pytest.raises(RuntimeError, match="workspace"):
        processes.start("preview", settings)
    with pytest.raises(RuntimeError, match="workspace"):
        processes.stop_controller()
    processes.logs["calibration"].close()
    processes.locks["calibration"].close()


def test_numpy_public_namespaces_needed_by_scipy_survive_runtime_pruning(
    prepared, tmp_path
):
    install, bundle = prepared
    vendor = tmp_path / "numpy"
    for name in [
        "__init__.py",
        "_core/tests/_natype.py",
        "_core/tests/test_unused.py",
        "f2py/__init__.py",
        "f2py/src/fortranobject.c",
    ]:
        p = vendor / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# fixture\n")
    output = tmp_path / "numpy-runtime"
    build_payload(install, bundle, output, "numpy-runtime", python_packages=[vendor])
    assert (output / "runtime/numpy/_core/tests/_natype.py").is_file()
    assert (output / "runtime/numpy/f2py/__init__.py").is_file()
    assert not (output / "runtime/numpy/_core/tests/test_unused.py").exists()
    assert not (output / "runtime/numpy/f2py/src").exists()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires a test display")
@pytest.mark.parametrize("install_mode", [False, True])
def test_launcher_gui_preserves_activation_and_close_interlocks(prepared, tmp_path, monkeypatch, install_mode):
    import tkinter as tk
    from tkinter import messagebox

    from curobo_launcher import gui

    root = payload(prepared, tmp_path)
    camera = dict(path="/dev/v4l/by-id/test-camera", name="Test camera", serial="123")
    config = tmp_path / "installation.json"
    core.write_json(config, dict(release=str(root), state=str(tmp_path / "state"),
        can_interface="can-test", can_device="/test/adapter", camera=camera, bitrate=1000000))
    monkeypatch.setattr(core, "can_interfaces", lambda: [dict(name="can-test", device="/test/adapter")])
    monkeypatch.setattr(core, "cameras", lambda: [camera])
    monkeypatch.setattr(gui, "controller_pids", lambda: [])
    monkeypatch.setattr(core, "controller_ready", lambda settings: False)
    prompts = []
    monkeypatch.setattr(messagebox, "askokcancel", lambda title, *a, **kw: prompts.append(title) or False)
    monkeypatch.setattr(core, "privileged", lambda *a: pytest.fail("Cancelled action requested sudo"))
    monkeypatch.setattr(core.Processes, "start", lambda *a: pytest.fail("Cancelled action enabled a controller"))

    def review(window):
        window.update_idletasks()
        assert window.can.value() == "can-test"
        assert window.camera.value() == camera["path"]
        assert not window.pending_changes() if not install_mode else True
        window.reset()
        assert prompts == ["Reset CAN?"]
        if not install_mode:
            window.toggle_robot()
            assert prompts[-1] == "Activate robot?"
            assert window.buttons["calibration"].instate(["disabled"])
            assert window.buttons["operate"].instate(["disabled"])
        window.busy = True
        window.close()
        assert not window._closed
        window.busy = False
        window.close()
        assert window._closed

    monkeypatch.setattr(tk.Tk, "mainloop", review)
    arguments = ["--config", str(config)]
    if install_mode:
        arguments += ["--install", str(root)]
    assert gui.main(arguments) == 0


@pytest.mark.parametrize("password", [None, "test-only-password"])
def test_askpass_writes_only_confirmed_password_to_sudo(monkeypatch, capsys, password):
    import tkinter as tk
    from tkinter import simpledialog

    from curobo_launcher import askpass

    destroyed = []
    monkeypatch.setattr(tk, "Tk", lambda: SimpleNamespace(withdraw=lambda: None, destroy=lambda: destroyed.append(True)))
    monkeypatch.setattr(simpledialog, "askstring", lambda *a, **kw: password)
    assert askpass.main() == (1 if password is None else 0)
    captured = capsys.readouterr()
    assert captured.out == ("" if password is None else password + "\n")
    assert captured.err == "" and destroyed == [True]



def test_packaged_askpass_dispatches_with_no_external_utilities(prepared, tmp_path):
    root = payload(prepared, tmp_path)
    helper = root / "runtime/bin/curobo-askpass"
    code = """import runpy, sys, types
stub = types.ModuleType("curobo_launcher.askpass")
def main():
    print("askpass-dispatched")
    return 0
stub.main = main
sys.modules[stub.__name__] = stub
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    result = subprocess.run(["/usr/bin/python3", "-I", "-c", code, str(helper)],
                            env=dict(os.environ, PATH=""), capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "askpass-dispatched\n"
    assert helper.read_text().startswith("#!/usr/bin/python3 -I\n")
