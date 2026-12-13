# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utility imports do not require SceneFields, cuRobo Python, or the native renderer."""

import subprocess
import sys
from pathlib import Path


def test_utility_import_without_perception_dependencies():
    root = Path(__file__).resolve().parents[1]
    code = f'''
import sys
sys.path.insert(0, {str(root / 'python')!r})
import robot_viz
from robot_viz import BrowserViewer
assert BrowserViewer.__name__ == 'BrowserViewer'
for module in ('scenefields', 'curobo', 'torch', 'robot_viz._viz'):
    assert module not in sys.modules, module
'''
    subprocess.run([sys.executable, '-I', '-S', '-c', code], check=True)
