# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/camera operator qualification through a private, Stop-only fake controller."""
import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

from planning_retry_qualification import DriftingController


class ScriptedViewer:
    """Inject button intent; every other operation uses the real native viewer."""
    def __init__(self, viewer):
        self.viewer, self.clicked = viewer, set()

    def __getattr__(self, name):
        return getattr(self.viewer, name)

    def consume_ui_button(self, key):
        if key in self.clicked:
            self.clicked.remove(key)
            return True
        return self.viewer.consume_ui_button(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["ROBOT_PIPELINE_STATE_DIR"] = str(args.output / "state")
    from PIL import Image
    from robot_pipeline._deployment import Deployment, ExecutionMode
    from robot_pipeline.cli.deploy import DetectionRegionControl
    from robot_pipeline.native_ui import (
        NativeOperatorControls,
        NativeRenderer,
        NativeViewControls,
    )
    from robot_pipeline.operator_ui import OperatorWorkspace

    import robot_viz

    fixture = args.output / "bundle"
    shutil.copytree(args.bundle, fixture, copy_function=os.link,
                    ignore=lambda path, names: [n for n in names if n in ("records", "deployment.json")])
    manifest = json.loads((args.bundle / "deployment.json").read_text())
    fake = DriftingController(Path("/tmp") / f"operator-ui-{os.getpid()}.sock", [0., 0., .2, 0., 0., 0., -.045])
    assert fake.path != Path("/run/user/1001/yam-calibration.sock")
    manifest["controller_socket"] = str(fake.path)
    (fixture / "deployment.json").write_text(json.dumps(manifest, indent=2))
    d = viewer = None
    report = {"physical_motion_commands": 0, "controller_socket": str(fake.path)}
    try:
        d = Deployment(fixture, ExecutionMode.Execute)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            initial = d.status()
            if initial.ready and initial.frame >= 15:
                break
            if initial.error:
                raise RuntimeError(initial.error)
            time.sleep(.01)
        assert initial.ready
        viewer = robot_viz.Viewer(1280, 900, "Operator UI qualification — simulated controller")
        viewer.set_camera(0., 0., .2, 1.8, -.07, .63)
        v = ScriptedViewer(viewer)
        controls = NativeViewControls(v, initial, manifest["assets"])
        regions = DetectionRegionControl(v, manifest["cameras"], initial.detection_regions)
        op = NativeOperatorControls(v, d, controls, regions, initial)
        op.restore_stage = None
        w = OperatorWorkspace(v, d, op, regions)
        renderer = NativeRenderer(v, manifest["cameras"], fixture, manifest["assets"], initial.camera_intrinsics)

        def frame():
            s = d.status()
            rows = regions.tick(0)
            action = op.tick(s, rows)
            w.tick(s, action)
            op.acknowledge(s)
            controls.update_view(d)
            lease = d.acquire_view()
            if lease:
                renderer.render(lease, 0, s, controls, op)
                w.render(s)
            viewer.render()
            return s

        def wait(predicate, timeout=45, allow_error=False):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                s = frame()
                if predicate(s):
                    return s
                if s.error and not allow_error:
                    raise RuntimeError(s.error)
                time.sleep(.01)
            raise TimeoutError((d.status().phase, w.message))

        def press(key):
            v.clicked.add(key)
            return frame()

        def screenshot(name):
            frame()
            Image.fromarray(viewer.capture_rgba()).save(args.output / name)

        wait(lambda s: s.frame >= 30)
        screenshot("operator.png")
        before = d.status().frame
        v.set_ui_checkbox("debug_view", True)
        screenshot("debugger.png")
        v.set_ui_checkbox("debug_view", False)
        frame()
        assert not fake.commands
        press("op_region")
        screenshot("region-editor.png")
        original_regions = [list(row) for row in d.status().detection_regions]
        polygon = v.image_region("objects_region")
        polygon[0] = (.92, .08)
        v.set_image_region("objects_region", polygon)
        for _ in range(5):
            frame()
        assert [list(row) for row in d.status().detection_regions] == original_regions
        press("op_region_cancel")
        assert regions.rows == original_regions
        press("op_drop")
        wait(lambda s: s.pose_preview_token == w.ik_token and bool(w.ik_token) and w.idle(s))
        current = press("op_current")
        assert tuple(op.drop) == tuple(current.tool_pose), "Use Current Pose did not apply"
        s = wait(lambda s: s.pose_preview_token == w.ik_token and s.pose_preview_valid and w.ik_pose == tuple(op.drop))
        report["ik_joints"] = list(s.pose_preview_joints)
        screenshot("drop-editor.png")
        validation_attempts = 0
        for _ in range(4):
            validation_attempts += 1
            press("op_drop_save")
            wait(lambda s: w.editor is None or (w.saving is None and s.phase == "error"), timeout=60, allow_error=True)
            if w.editor is None:
                break
            assert "Scene changed" in d.status().error, d.status().error
            wait(lambda s: s.ready and not s.busy, allow_error=True)
            d.clear_plan()
            wait(lambda s: s.phase == "observing", allow_error=True)
        assert w.editor is None, w.message
        report["validation_attempts"] = validation_attempts
        saved = json.loads((args.output / "state/robot/operator_drop_pose.json").read_text())
        report["saved_pose"] = saved["robot_from_tool"]
        assert not fake.commands, fake.commands

        invalid = list(d.status().tool_pose)
        invalid[3] = 5.
        for _ in range(4):
            token = d.preview_pose(invalid)
            s = wait(lambda s: s.pose_preview_token == token)
            assert not s.pose_preview_valid and s.pending_plan == 0
            if "Scene changed" not in s.pose_preview_error:
                break
        assert "Scene changed" not in s.pose_preview_error
        for _ in range(4):
            d.prepare_pose(invalid, True)
            s = wait(lambda s: s.phase == "error" and not s.planning_active, timeout=60, allow_error=True)
            if "Scene changed" not in s.error:
                break
            wait(lambda s: s.ready and not s.busy, allow_error=True)
            d.clear_plan()
            wait(lambda s: s.phase == "observing", allow_error=True)
        assert "Scene changed" not in s.error and s.error
        assert not s.pending_plan
        assert saved == json.loads((args.output / "state/robot/operator_drop_pose.json").read_text())
        assert not fake.commands
        report.update(invalid_pose_error=s.error, perception_calls=s.perception_calls,
                      mapping_calls=s.mapping_calls, esdf_calls=s.esdf_calls,
                      planning_calls=s.planning_calls, ik_calls=s.ik_calls,
                      live_frames=int(s.frame - before), passed=True)
        assert s.perception_calls >= s.mapping_calls > 0 and s.esdf_calls >= s.mapping_calls
        assert s.ik_calls >= 3 and s.planning_calls >= 2 and report["live_frames"] > 5
        (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        if d is not None:
            d.stop()
        d = None
        gc.collect()
        fake.close()
        fake.path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
