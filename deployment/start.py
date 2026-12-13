#!/usr/bin/python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch from either the source directory or an installed runtime prefix."""

import sys
from pathlib import Path

location = Path(__file__).resolve().parent
sys.path[:0] = [str(location), str(location.parent)]
from curobo_launcher.gui import main

raise SystemExit(main())
