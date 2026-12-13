# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import robot_viz


def test_public_api_imports():
    assert robot_viz.__version__ == "0.1.0"
    assert robot_viz.SelectionType.POINT.name == "POINT"
    assert robot_viz.SelectionType.ROBOT_LINK.name == "ROBOT_LINK"
    assert robot_viz.SelectionType.ESDF_VOXEL.name == "ESDF_VOXEL"
    assert hasattr(robot_viz.Viewer, "set_point_cloud")
    assert hasattr(robot_viz.Viewer, "set_sparse_voxels")
    assert hasattr(robot_viz.Viewer, "set_esdf_slice")
    assert hasattr(robot_viz.Viewer, "set_axis_marker")
    assert hasattr(robot_viz.Viewer, "poll_axis_marker")
    assert hasattr(robot_viz.Viewer, "set_pose_marker")
    assert hasattr(robot_viz.Viewer, "clear_pose_marker")
    assert hasattr(robot_viz.Viewer, "poll_pose_marker")
    assert hasattr(robot_viz.Viewer, "set_image")
    assert hasattr(robot_viz.Viewer, "add_image_region")
    assert hasattr(robot_viz.Viewer, "begin_image_region")
    assert hasattr(robot_viz.Viewer, "reset_image_region")
    assert hasattr(robot_viz.Viewer, "image_region")
    assert hasattr(robot_viz.Viewer, "set_image_regions_visible")
    assert hasattr(robot_viz.Viewer, "set_ui_checkbox")
    assert hasattr(robot_viz.Viewer, "set_mask")
    assert hasattr(robot_viz.Viewer, "set_boxes_2d")
    assert hasattr(robot_viz.Viewer, "set_boxes_3d")
    assert hasattr(robot_viz.Viewer, "update_detection_scene")
    assert hasattr(robot_viz.Viewer, "resolve_detection_selection")
    assert hasattr(robot_viz.Viewer, "resolve_detection_pixel")
    assert hasattr(robot_viz.Viewer, "resolve_detection_track")
    assert hasattr(robot_viz.Viewer, "detection_points_camera")
    assert hasattr(robot_viz.Viewer, "set_mesh_geometry")
    assert hasattr(robot_viz.Viewer, "set_mesh_instances")
    assert hasattr(robot_viz.Viewer, "set_scored_mesh_instances")
    assert hasattr(robot_viz.Viewer, "load_robot")
    assert hasattr(robot_viz.Viewer, "set_robot_joint_state")
    assert hasattr(robot_viz.Viewer, "set_robot_joint_trajectory")
    assert hasattr(robot_viz.Viewer, "set_robot_spheres_visible")
    assert hasattr(robot_viz.Viewer, "set_robot_pose")
    assert hasattr(robot_viz.Viewer, "clear_robot")
    assert hasattr(robot_viz.Viewer, "set_semantic_view")
    assert hasattr(robot_viz.Viewer, "add_ui_slider_float")
    assert hasattr(robot_viz.Viewer, "add_ui_combo")
    assert hasattr(robot_viz.Viewer, "configure_ui_section")
    assert hasattr(robot_viz.Viewer, "add_ui_checkbox")
    assert hasattr(robot_viz.Viewer, "add_ui_button")
    assert hasattr(robot_viz.Viewer, "ui_combo")
    assert hasattr(robot_viz.Viewer, "set_ui_combo")
    assert hasattr(robot_viz.Viewer, "set_world_labels")
    assert hasattr(robot_viz.Viewer, "set_selected")
    assert hasattr(robot_viz.Viewer, "clear_selected")
    assert hasattr(robot_viz.Viewer, "capture_rgba")
    assert hasattr(robot_viz.Viewer, "capture_h264")
    assert hasattr(robot_viz.Viewer, "inject_mouse_move")
    assert hasattr(robot_viz.Viewer, "inject_mouse_button")
    assert hasattr(robot_viz.Viewer, "inject_mouse_wheel")
    assert hasattr(robot_viz.Viewer, "inject_key")
    assert robot_viz.BrowserViewer.__name__ == "BrowserViewer"
