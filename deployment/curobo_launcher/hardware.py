# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded privileged operations, also runnable with isolated system Python.

No configuration files or executable paths are accepted from callers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
from pathlib import Path

if __package__:
    from .can_netlink import CanLink
else:
    # -I excludes the script directory from sys.path.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from can_netlink import CanLink


def controller_pids(proc: Path = Path("/proc")) -> list[int]:
    result = []
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            name = (entry / "comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError(
                "Cannot verify whether a controller is running"
            ) from error
        if name == "yam_controller":
            result.append(int(entry.name))
    return result


def validate_interface(name: str, sys_net: Path = Path("/sys/class/net")) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}", name):
        raise ValueError("Invalid CAN interface name")
    interface = sys_net / name
    if (interface / "type").read_text().strip() != "280":
        raise ValueError(f"{name} is not a CAN interface")
    return interface


def can_lock(name: str) -> socket.socket:
    """Shared by the packaged controller launcher and root reset helper."""
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        lock.bind("\0curobo-deploy-can-" + name)
    except OSError as error:
        lock.close()
        raise RuntimeError("CAN is in use by a controller or another reset") from error
    return lock


def system_binary(name: str) -> str:
    for directory in ("/usr/sbin", "/usr/bin", "/sbin", "/bin"):
        path = Path(directory) / name
        if path.is_file():
            return str(path)
    raise RuntimeError(f"Missing system command: {name}")


def reset_can(
    name: str,
    bitrate: int,
    expected_device: str,
    *,
    link_factory=CanLink,
    sys_net: Path = Path("/sys/class/net"),
    proc: Path = Path("/proc"),
) -> dict:
    interface = validate_interface(name, sys_net)
    if str((interface / "device").resolve()) != expected_device:
        raise ValueError("CAN adapter changed; refresh ports before resetting")
    if type(bitrate) is not int or bitrate not in (125000, 250000, 500000, 1000000):
        raise ValueError("Unsupported CAN bitrate")
    with can_lock(name):
        if controller_pids(proc):
            raise RuntimeError("Stop the robot controller before resetting CAN")
        link = link_factory(name)
        if link.details().get("linkinfo", {}).get("info_kind") != "can":
            raise ValueError("Reset CAN requires a physical CAN interface")
        link.set_up(False)
        # Adapters such as gs_usb may not support automatic bus-off restart.
        link.set_bitrate(bitrate)
        link.set_up(True)
        details = link.details()
        data = details.get("linkinfo", {}).get("info_data", {})
        if "UP" not in details.get("flags", []) or data.get("state") in (
            "BUS-OFF",
            "STOPPED",
        ):
            raise RuntimeError("CAN reset completed, but the interface is not ready")
        if data.get("bittiming", {}).get("bitrate") != bitrate:
            raise RuntimeError("CAN bitrate verification failed")
        return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    reset = actions.add_parser("reset-can")
    reset.add_argument("interface")
    reset.add_argument("bitrate", type=int)
    reset.add_argument("--device", required=True, help="Expected sysfs adapter path")
    args = parser.parse_args(argv)
    if os.geteuid() != 0:
        parser.error("This operation requires sudo authentication")
    # Never use a caller-supplied PATH when privileged.
    os.environ["PATH"] = "/usr/sbin:/usr/bin:/sbin:/bin"
    try:
        result = reset_can(args.interface, args.bitrate, args.device)
        print(json.dumps(result))
    except (OSError, ValueError, RuntimeError) as error:
        detail = getattr(error, "stderr", "") or str(error)
        note = (
            "CAN setup failures may leave the interface down; retry after correcting the error.\n"
            if args.action == "reset-can"
            else ""
        )
        parser.exit(1, f"{detail}\n{note}")


if __name__ == "__main__":
    main()
