# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tcl/Tk installer and operator launcher; hardware actions require explicit clicks."""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import threading
from pathlib import Path

from . import core
from .hardware import controller_pids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, help="Prepared application payload")
    parser.add_argument("--config", type=Path, default=core.config_path())
    parser.add_argument("--inspect", action="store_true", help="Print metadata without opening hardware or a UI")
    args = parser.parse_args(argv)
    if args.inspect:
        root = args.install or Path(json.loads(args.config.read_text())["release"])
        print(json.dumps(core.load_release(root), indent=2))
        return 0

    import tkinter as tk
    from tkinter import messagebox, ttk

    class Choice(ttk.Combobox):
        """Read-only port selection with stable device identities."""
        def __init__(self, parent):
            super().__init__(parent, state="readonly", width=55)
            self.keys, self.labels = [], []

        def clear(self):
            self.keys.clear()
            self.labels.clear()
            self.configure(values=[])
            self.set("")

        def add(self, key, label):
            self.keys.append(key)
            self.labels.append(label)
            self.configure(values=self.labels)

        def value(self):
            index = self.current()
            return self.keys[index] if index >= 0 else None

        def select(self, key):
            if key in self.keys:
                self.current(self.keys.index(key))
            else:
                self.set("")

    class Window(tk.Tk):
        def __init__(self):
            super().__init__()
            self._closed = False
            self.withdraw()
            self.title("cuRobo — Install Application" if args.install else "cuRobo Robot Launcher")
            self.protocol("WM_DELETE_WINDOW", self.close)
            self.processes = core.Processes()
            self.busy = self.verified = False
            self.completions = queue.Queue()
            self.settings = json.loads(args.config.read_text()) if args.config.exists() else {}
            self.root = args.install.resolve() if args.install else Path(self.settings["release"])
            metadata = core.load_release(self.root)
            self.manifest = json.loads((self.root / "bundle/deployment.json").read_text())
            panel = ttk.Frame(self, padding=20)
            panel.pack(fill="both", expand=True)
            ttk.Label(panel, text="Install Robot Application" if args.install else "Robot Launcher",
                      font=("TkDefaultFont", 20, "bold")).pack(anchor="w", pady=(0, 12))
            self.status = ttk.Label(panel)
            self.status.pack(anchor="w")
            self.buttons = {}
            if not args.install:
                actions = ttk.Frame(panel)
                actions.pack(fill="x", pady=12)
                for index, (key, title, action) in enumerate([
                    ("controller", "Activate Robot", self.toggle_robot),
                    ("reset", "Reset CAN", self.reset),
                    ("calibration", "Camera Calibration", lambda: self.launch("calibration")),
                    ("operate", "Pick and Place", lambda: self.launch("operate")),
                ]):
                    button = ttk.Button(actions, text=title, command=action, padding=15)
                    button.grid(row=index//2, column=index%2, sticky="ew", padx=4, pady=4)
                    self.buttons[key] = button
                actions.columnconfigure((0, 1), weight=1)
            else:
                ttk.Label(panel, text="Confirm the robot adapter and camera, then install. Motors stay disabled.",
                          wraplength=630).pack(anchor="w", pady=10)
            hardware = ttk.LabelFrame(panel, text="Hardware Setup", padding=12)
            hardware.pack(fill="x")
            self.can, self.camera, self.rate = Choice(hardware), Choice(hardware), Choice(hardware)
            for rate in (125000, 250000, 500000, 1000000):
                self.rate.add(str(rate), str(rate))
            self.rate.select(str(self.settings.get("bitrate", 1000000)))
            for label, widget in [("Robot adapter", self.can), ("Camera", self.camera), ("CAN bitrate (bit/s)", self.rate)]:
                row = ttk.Frame(hardware)
                row.pack(fill="x", pady=3)
                ttk.Label(row, text=label, width=19).pack(side="left")
                widget.pack(side="left", fill="x", expand=True)
                widget.bind("<<ComboboxSelected>>", self.changed)
            self.camera_confirm_value = tk.BooleanVar(value=bool(self.settings.get("camera")))
            self.camera_confirm = ttk.Checkbutton(hardware, text="Use the supplied calibration for this camera.",
                                                  variable=self.camera_confirm_value, command=self.changed)
            self.camera_confirm.pack(anchor="w", pady=6)
            row = ttk.Frame(hardware)
            row.pack(fill="x", pady=4)
            for key, title, action in [("scan", "Refresh Ports", self.scan),
                                       ("verify", "Check Connections", self.verify)]:
                self.add_button(row, key, title, action)
            if args.install:
                self.add_button(row, "reset", "Reset CAN", self.reset)
            else:
                self.add_button(row, "preview", "Preview Cameras", lambda: self.launch("preview"))
            row = ttk.Frame(hardware)
            row.pack(fill="x", pady=4)
            self.add_button(row, "save", "Install & Launch" if args.install else "Save Hardware Setup", self.save)
            if not args.install:
                self.releases = Choice(hardware)
                for release in sorted(self.root.parent.iterdir()):
                    if (release / "release.json").is_file():
                        self.releases.add(str(release), release.name)
                self.releases.select(str(self.root))
                versions = ttk.Frame(hardware)
                versions.pack(fill="x", pady=4)
                self.releases.pack(in_=versions, side="left", fill="x", expand=True)
                self.add_button(versions, "switch", "Use This Version", self.switch)
            ttk.Label(hardware, text=f"Version {metadata['id']} · {metadata['machine']}").pack(anchor="w", pady=4)
            ttk.Label(hardware, text="Provision system Python with NumPy, SciPy, Pillow and Tcl/Tk, plus the GPU runtime, before installation.",
                      wraplength=630).pack(anchor="w")
            self.notice = ttk.Label(panel, wraplength=650)
            self.notice.pack(anchor="w", pady=10)
            self.output = tk.Text(panel, height=7, width=80, wrap="word", state="disabled")
            self.output.pack(fill="both", expand=True)
            self.scan()
            self.note("Setup never enables motors. Robot activation requires confirmation.")
            self.after(100, self.poll)
            self.deiconify()

        def destroy(self):
            self._closed = True
            super().destroy()

        def add_button(self, row, key, label, callback):
            button = ttk.Button(row, text=label, command=callback)
            button.pack(side="left", fill="x", expand=True, padx=3)
            self.buttons[key] = button

        def note(self, message):
            self.output.configure(state="normal")
            self.output.insert("end", str(message) + "\n")
            self.output.see("end")
            self.output.configure(state="disabled")
            self.notice.configure(text=str(message).splitlines()[0][:250] if str(message) else "")

        def changed(self, *_):
            self.verified = False

        def work(self, action, done=None):
            if self.busy:
                return
            self.busy = True
            self.refresh()
            def execute():
                try:
                    value, error = action(), None
                except Exception as caught:
                    value, error = None, getattr(caught, "stderr", None) or str(caught)
                self.completions.put((done, value, error))
            threading.Thread(target=execute, daemon=True).start()

        def poll(self):
            while not self.completions.empty():
                done, value, error = self.completions.get_nowait()
                self.busy = False
                try:
                    if error:
                        self.note(error)
                    elif done:
                        done(value)
                    elif value:
                        self.note(value)
                except Exception as caught:
                    self.note(caught)
                if self._closed:
                    return
            self.refresh()
            self.after(750, self.poll)

        def confirm(self, title, detail):
            return messagebox.askokcancel(title, detail, parent=self)

        def scan(self, *_):
            try:
                selected_can = self.can.value() or self.settings.get(
                    "can_interface"
                )
                selected_camera = self.camera.value() or self.settings.get(
                    "camera", {}
                ).get("path")
                self.can_ports, self.camera_ports = (
                    core.can_interfaces(),
                    core.cameras(),
                )
                if not selected_can and len(self.can_ports) == 1:
                    selected_can = self.can_ports[0]["name"]
                if not selected_camera:
                    selected_camera = self.manifest["cameras"][0].get("device")
                for camera in self.camera_ports:
                    if core.same_device_path(camera["path"], selected_camera):
                        selected_camera = camera["path"]
                        break
                self.can.clear()
                self.camera.clear()
                for port in self.can_ports:
                    self.can.add(
                        port["name"],
                        f"{port['name']} — {port.get('label', 'CAN adapter')}",
                    )
                for camera in self.camera_ports:
                    self.camera.add(
                        camera["path"], f"{camera['name']} — {camera['path']}"
                    )
                self.can.select(selected_can or "")
                self.camera.select(selected_camera or "")
                self.note(
                    f"Found {len(self.can_ports)} CAN ports and {len(self.camera_ports)} camera nodes."
                )
            except Exception as error:
                self.note(error)
            self.refresh()

        def draft(self):
            name, camera_path = self.can.value(), self.camera.value()
            interface = next((p for p in self.can_ports if p["name"] == name), None)
            camera = next(
                (p for p in self.camera_ports if p["path"] == camera_path), None
            )
            if interface is None or camera is None:
                raise ValueError("Select both the CAN port and camera port")
            if not self.camera_confirm_value.get():
                raise ValueError(
                    "Confirm that the selected camera matches the supplied calibration"
                )
            return dict(
                self.settings,
                can_interface=name,
                can_device=interface["device"],
                bitrate=int(self.rate.value()),
                camera=camera,
            )

        def verify(self, *_, install_after=False):
            try:
                settings = self.draft()
            except Exception as error:
                self.note(error)
                return
            if install_after:
                try:
                    core.check_can(settings)
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as error:
                    if "use Reset CAN" not in str(error):
                        self.note(error)
                        return
                    if not self.confirm(
                        "Set up the robot connection?",
                        "The CAN adapter needs to be configured. Reset it now? Sudo authentication is required; motors stay disabled.",
                    ):
                        return

                    def reset_then_check():
                        core.privileged(
                            self.root,
                            "reset-can",
                            settings["can_interface"],
                            str(settings["bitrate"]),
                            "--device",
                            settings["can_device"],
                        )

                    self.work(
                        reset_then_check, lambda _: self.verify(install_after=True)
                    )
                    return

            def check():
                errors = core.compatibility(self.root) + core.runtime_dependencies(
                    self.root
                )
                if errors:
                    raise ValueError("\n".join(errors))
                messages = [
                    core.check_can(settings),
                    core.check_camera(settings["camera"], self.manifest["cameras"][0], root=self.root),
                ]
                messages.append(core.validate_bundle(self.root, settings))
                preview = core.capture_camera(settings["camera"], root=self.root)
                ids = core.listen_motors(settings["can_interface"], duration=0.2)
                messages.append(
                    "CAN connection ready. Motor feedback is checked during explicit robot activation."
                )
                if ids != list(range(1, 8)):
                    messages.append(
                        "No complete passive feedback stream; disabled motors may be silent. This does not block installation."
                    )
                return "\n".join(messages), preview

            def done(value):
                self.verified = True
                message, preview = value
                self.note(message)
                if install_after:
                    self.save()
                    return
                from PIL import Image, ImageTk
                dialog = tk.Toplevel(self)
                dialog.title("Camera connection verified — left eye")
                dialog.transient(self)
                image = ImageTk.PhotoImage(Image.frombytes("RGB", (640, 360), preview), master=dialog)
                label = ttk.Label(dialog, image=image)
                label.image = image
                label.pack()
                ttk.Button(dialog, text="Close", command=dialog.destroy).pack(pady=10)
                dialog.grab_set()

            self.work(check, done)

        def reset(self, *_):
            name = self.can.value()
            rate = self.rate.value()
            if not name:
                self.note("Select the CAN interface first")
                return
            if not self.confirm(
                "Reset CAN?",
                f"Bring {name} down, configure {rate} bit/s and bring it up. Sudo authentication is required.",
            ):
                return

            def reset():
                if controller_pids() or self.processes.children:
                    raise RuntimeError(
                        "Stop the controller and close the workspace before resetting CAN"
                    )
                device = next(
                    port["device"] for port in self.can_ports if port["name"] == name
                )
                core.privileged(self.root, "reset-can", name, rate, "--device", device)
                return f"{name} reset and bitrate verified. Run Verify Connections again to check the robot and camera."

            self.changed()
            self.work(reset)

        def save(self, *_):
            if not self.verified:
                self.verify(install_after=True)
                return
            try:
                settings = self.draft()
            except Exception as error:
                self.note(error)
                return

            def save():
                if controller_pids() or self.processes.children:
                    raise RuntimeError(
                        "Close workspaces and stop the controller before saving hardware setup"
                    )
                if args.install:
                    installed = core.install_release(self.root, config=args.config)
                    installed.update(
                        {
                            key: settings[key]
                            for key in (
                                "can_interface",
                                "can_device",
                                "bitrate",
                                "camera",
                            )
                        }
                    )
                    settings.update(installed)
                core.apply_settings(settings)
                core.write_json(args.config, settings)
                return settings

            def done(settings):
                self.settings = settings
                self.note(
                    "Installed. Desktop launcher created. Configuration saved."
                    if args.install
                    else "Hardware configuration saved."
                )
                if args.install:
                    subprocess.Popen(
                        [
                            "/usr/bin/python3",
                            "-I",
                            str(
                                Path(settings["release"]) / "runtime/bin/robot-launcher"
                            ),
                            "--config",
                            str(args.config),
                        ],
                        start_new_session=True,
                    )
                    self.destroy()

            self.work(save, done)

        def toggle_robot(self, *_):
            if "controller" in self.processes.children:
                self.stop()
            else:
                self.launch("controller")

        def launch(self, mode):
            if self.pending_changes():
                self.note("Save Hardware Setup before using the newly selected ports")
                return
            if not self.settings.get("camera") or not self.settings.get(
                "can_interface"
            ):
                self.note("Save Hardware Setup before starting the application")
                return
            if mode == "controller" and not self.confirm(
                "Activate robot?",
                "This enables motors, calibrates and opens the gripper, then moves each arm joint +0.2 rad during startup. Confirm the robot and workspace are ready.",
            ):
                return
            settings = dict(self.settings)

            def launch():
                core.check_can(settings)
                core.check_camera(settings["camera"], self.manifest["cameras"][0], root=self.root)
                core.apply_settings(settings)
                core.validate_bundle(self.root, settings)
                self.processes.start(mode, settings)
                return f"{mode} started. Logs: {settings['state']}/logs/{mode}.log"

            self.work(launch)

        def pending_changes(self):
            return (
                self.can.value() != self.settings.get("can_interface")
                or not core.same_device_path(
                    self.camera.value(),
                    self.settings.get("camera", {}).get("path"),
                )
                or self.rate.value()
                != str(self.settings.get("bitrate", 1000000))
            )

        def stop(self, *_):
            try:
                self.processes.stop_controller()
                self.note(
                    "Controller shutdown requested; wait for it to exit before resetting CAN."
                )
            except Exception as error:
                self.note(error)
            self.refresh()

        def switch(self, *_):
            release = self.releases.value()
            if not release or release == str(self.root):
                return

            def switch():
                if controller_pids() or self.processes.children:
                    raise RuntimeError(
                        "Stop the controller and close workspaces before switching versions"
                    )
                root = Path(release)
                errors = core.compatibility(root)
                if errors:
                    raise ValueError("\n".join(errors))
                settings = dict(self.settings, release=release)
                core.apply_settings(settings)
                core.write_json(args.config, settings)
                return settings

            def done(settings):
                subprocess.Popen(
                    [
                        "/usr/bin/python3",
                        "-I",
                        str(Path(settings["release"]) / "runtime/bin/robot-launcher"),
                        "--config",
                        str(args.config),
                    ],
                    start_new_session=True,
                )
                self.destroy()

            self.work(switch, done)

        def refresh(self):
            for mode, code in self.processes.refresh():
                self.note(
                    f"{mode} exited with status {code}; see {self.settings.get('state', '')}/logs/{mode}.log"
                )
            try:
                active = bool(controller_pids())
                problem = ""
            except Exception as error:
                active, problem = True, str(error)
            workspace = any(
                mode in self.processes.children
                for mode in ("preview", "operate", "calibration")
            )
            ready = (
                active
                and not workspace
                and not self.busy
                and core.controller_ready(self.settings)
            )
            self.status.configure(text=
                problem
                or (
                    "Working…"
                    if self.busy
                    else "Workspace open"
                    if workspace
                    else "Robot ready"
                    if ready
                    else "Controller starting or not ready"
                    if active
                    else "Controller stopped"
                )
            )
            for key, button in self.buttons.items():
                enabled = not self.busy
                if key in ("reset", "save", "switch"):
                    enabled = enabled and not active and not self.processes.children
                if key == "preview":
                    enabled = enabled and not workspace and not self.pending_changes()
                if key == "controller":
                    enabled = (
                        enabled
                        and not workspace
                        and not self.pending_changes()
                        and (not active or "controller" in self.processes.children)
                    )
                    button.configure(text=(
                        "Stop Robot" if "controller" in self.processes.children
                        else "Robot Active" if active else "Activate Robot"))
                if key in ("operate", "calibration"):
                    enabled = (
                        enabled
                        and ready
                        and not workspace
                        and not self.pending_changes()
                    )
                if key == "stop":
                    enabled = (
                        enabled
                        and not workspace
                        and "controller" in self.processes.children
                    )
                button.state(["!disabled"] if enabled else ["disabled"])
            for widget in (self.can, self.camera, self.rate):
                widget.configure(state="readonly" if not self.busy and not active and not workspace else "disabled")
            self.camera_confirm.state(["!disabled"] if not self.busy and not active and not workspace else ["disabled"])
            return True

        def close(self, *_):
            if self.busy or self.processes.children:
                self.note(
                    "Wait for the current action, close the workspace and stop the controller before closing the launcher."
                )
                return
            self.destroy()

    try:
        window = Window()
        window.mainloop()
    except (OSError, ValueError, KeyError, tk.TclError) as error:
        import sys
        print(f"Cannot open cuRobo installer / launcher: {error}", file=sys.stderr)
        return 1
    return 0
