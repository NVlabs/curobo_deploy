# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the physical YAM linear gripper with custom fingers."""

import math
import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


def rotate(rpy, point):
    x, y, z = point
    r, p, w = rpy
    y, z = math.cos(r)*y-math.sin(r)*z, math.sin(r)*y+math.cos(r)*z
    x, z = math.cos(p)*x+math.sin(p)*z, -math.sin(p)*x+math.cos(p)*z
    return (math.cos(w)*x-math.sin(w)*y, math.sin(w)*x+math.cos(w)*y, z)


URDF = Path(os.environ.get("YAM_URDF_PATH",
    Path(os.environ.get("ROBOT_ASSETS_ROOT", Path(__file__).resolve().parents[4] / "robot_assets"))
    / "robots/yam/yam_single.urdf")).expanduser().resolve()
ASSET_ROOT = URDF.parent


@unittest.skipUnless(URDF.is_file(), "Prepare the external YAM model with tools/download_assets.py")
class RobotAssetTest(unittest.TestCase):
    def test_prepared_meshes_match_current_urdf(self):
        asset_root = ASSET_ROOT
        robot = ET.parse(URDF)
        referenced = {mesh.get("filename") for mesh in robot.iter("mesh")}
        bundled = {path.relative_to(asset_root).as_posix()
                   for path in (asset_root / "assets").rglob("*.stl")}
        self.assertEqual(bundled, referenced)

    def test_corrected_arm_pivots_and_centers_of_mass(self):
        robot = ET.parse(URDF)
        # CAD pivot correction promoted on 2026-10-15. The compensating COM
        # shifts are required along with the joint origins for correct dynamics.
        expected = {
            "joint2": (-0.0328999686815, 0.0200262054737, 0.037),
            "joint5": (-0.0488003351553, 0.0704070128256, -0.0323887),
        }
        for name, xyz in expected.items():
            origin = robot.find(f"joint[@name='{name}']/origin")
            for actual, value in zip(map(float, origin.get("xyz").split()), xyz):
                self.assertAlmostEqual(actual, value, delta=1e-10)
        for name, xyz in {
            "link2": (0.129191205474, 0.00863449500006, -0.0321253),
            "link3": (0.0641048426876, -0.135107377915, -0.0340514),
            "link4": (-0.0628529351553, 0.0570899128256, -0.0332231),
        }.items():
            origin = robot.find(f"link[@name='{name}']/inertial/origin")
            for actual, value in zip(map(float, origin.get("xyz").split()), xyz):
                self.assertAlmostEqual(actual, value, delta=1e-10)

    def test_whole_finger_sets_have_5mm_inset_with_no_extra_flex_offset(self):
        robot = ET.parse(URDF)
        for side in ("left", "right"):
            joint = robot.find(f"joint[@name='{side}_finger_flexible']")
            self.assertEqual(joint.get("type"), "fixed")
            self.assertEqual(joint.find("parent").get("link"), f"{side}_finger_set")
            self.assertEqual(joint.find("child").get("link"), f"{side}_finger_flex")
            self.assertEqual(joint.find("origin").get("xyz"), "0 0 0")
            self.assertEqual(joint.find("origin").get("rpy"), "0 0 0")
            finger = robot.find(f"link[@name='{side}_finger_flex']")
            self.assertEqual(finger.find("visual/origin").attrib,
                             finger.find("collision/origin").attrib)
            original = ((-.04, .021, -.04) if side == "left"
                        else (-.027, -.04, -.04))
            attachment = robot.find(f"joint[@name='{side}_finger_tip']")
            self.assertEqual(attachment.find("parent").get("link"), f"tip_{side}")
            self.assertEqual(attachment.find("child").get("link"), f"{side}_finger_set")
            position = tuple(map(float, attachment.find("origin").get("xyz").split()))
            carriage = robot.find(f"joint[@name='joint{7 if side == 'left' else 8}']/origin")
            delta = rotate(tuple(map(float, carriage.get("rpy").split())),
                           tuple(a-b for a, b in zip(position, original)))
            for actual, expected in zip(delta, (0., 0., .005)):
                self.assertAlmostEqual(actual, expected, delta=1e-6)

    def test_wrist_visual_matches_linear_gripper_assembly(self):
        robot = ET.parse(URDF)
        wrist = robot.find("link[@name='link5']")
        visuals = wrist.findall("visual")
        self.assertEqual(len(visuals), 1)
        visual = visuals[0]
        collision = wrist.find("collision")
        self.assertEqual(visual.find("geometry/mesh").get("filename"), "assets/link5.stl")
        self.assertEqual(visual.find("geometry/mesh").attrib,
                         collision.find("geometry/mesh").attrib)
        self.assertEqual(visual.find("origin").attrib, collision.find("origin").attrib)

    def test_linear_housing_matches_collision_frame(self):
        robot = ET.parse(URDF)
        gripper = robot.find("link[@name='gripper']")
        visuals = gripper.findall("visual")
        self.assertEqual(len(visuals), 2)
        visual = gripper.find("visual[@name='linear_4310_gripper']")
        collision = gripper.find("collision")
        self.assertEqual(visual.find("geometry/mesh").get("filename"),
                         "assets/i2rt_official_5b72c47/gripper.stl")
        self.assertEqual(visual.find("geometry/mesh").attrib,
                         collision.find("geometry/mesh").attrib)
        self.assertEqual(visual.find("origin").attrib, collision.find("origin").attrib)
        for side in ("left", "right"):
            finger = robot.find(f"link[@name='{side}_finger_flex']")
            self.assertIn("assets/robot_cad_flat_toe_20261110/meshes/visual/tpu_finger.stl",
                          [v.find("geometry/mesh").get("filename")
                           for v in finger.findall("visual")])

    def test_all_referenced_meshes_are_prepared(self):
        asset_root = ASSET_ROOT
        robot = ET.parse(URDF)
        for mesh in robot.iter("mesh"):
            relative = Path(mesh.get("filename"))
            self.assertFalse(relative.is_absolute())
            path = asset_root / relative
            self.assertTrue(path.resolve().is_relative_to(asset_root.resolve()))
            self.assertTrue(path.is_file(), str(path))
            self.assertGreater(path.stat().st_size, 84)
            self.assertFalse(path.read_bytes().startswith(b"version https://git-lfs"))

    def test_black_contact_tape_is_visual_only(self):
        robot = ET.parse(URDF)
        for side in ("left", "right"):
            finger = robot.find(f"link[@name='{side}_finger_flex']")
            for part in ("tpu_finger", "toe_shoe"):
                visual = finger.find(f"visual[@name='{side}_{part}_contact_tape']")
                self.assertEqual(visual.find("geometry/mesh").get("filename"),
                                 f"assets/robot_cad_flat_toe_20261110/meshes/visual/{part}_contact_tape.stl")
                shell = finger.find(f"visual[@name='{side}_{part}']")
                self.assertEqual(visual.find("origin").attrib, shell.find("origin").attrib)
                self.assertEqual(visual.find("material/color").get("rgba"),
                                 "0.012 0.012 0.012 1")
            for collision in finger.findall("collision"):
                self.assertNotIn("tape", collision.find("geometry/mesh").get("filename"))

    def test_official_carriage_geometry_in_our_tip_frames(self):
        robot = ET.parse(URDF)

        official = {
            "left": ((-.0239931, .0445119, -.0566829), (.00999321, -.0914614, .129783), 1),
            "right": ((.0239931, -.0445119, -.0566829), (-.0379932, -.00133753, .129783), -1),
        }
        for side, (joint_xyz, mesh_xyz, direction) in official.items():
            joint = robot.find(f"joint[@name='joint{7 if side == 'left' else 8}']")
            origin = joint.find("origin")
            self.assertEqual(tuple(map(float, origin.get("xyz").split())), joint_xyz)
            joint_rpy = tuple(map(float, origin.get("rpy").split()))
            tip = robot.find(f"link[@name='tip_{side}']")
            for tag in ("visual", "collision"):
                geometry = tip.find(tag)
                self.assertEqual(geometry.find("geometry/mesh").get("filename"),
                                 f"assets/i2rt_official_5b72c47/tip_{side}_mount.stl")
                mesh_origin = geometry.find("origin")
                translation = tuple(map(float, mesh_origin.get("xyz").split()))
                rpy = tuple(map(float, mesh_origin.get("rpy").split()))
                # Compare physical CAD points, not Euler angles: the official
                # URDF and our retained custom tip frames have different axes.
                for q in (0., -.02, -.045):
                    for point in ((0., 0., 0.), (.048, .05, -.15)):
                        mesh_point = rotate(rpy, point)
                        local = [a+b for a, b in zip(mesh_point, translation)]
                        local[2] += q
                        actual = [a+b for a, b in zip(rotate(joint_rpy, local), joint_xyz)]
                        expected = [a+b+c for a, b, c in zip(point, mesh_xyz, joint_xyz)]
                        expected[1] += direction*q
                        for a, b in zip(actual, expected):
                            self.assertAlmostEqual(a, b, delta=3e-6)


if __name__ == "__main__":
    unittest.main()
