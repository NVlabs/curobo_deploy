# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Operator installation and launch tools; standard-library backend.

The launcher manages release installation, a shared controller process, and the
calibration and pick-and-place workspaces. Robot activation is explicit; opening
a workspace does not activate motors. Closing a workspace leaves the controller
running.

See [installation, updates, and packaging](../README.md) for the operator workflow
and release layout. The backend lives in `core.py`; the launcher UI is in `gui.py`.
"""
