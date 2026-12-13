# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable desktop entry: execute the launcher from the selected release."""

import json
import os
import sys
from pathlib import Path


def main():
    config = Path(sys.argv[1]).resolve()
    settings = json.loads(config.read_text())
    if settings.get("schema") != "curobo-deploy.installation/1":
        raise ValueError("Unsupported installation configuration")
    launcher = Path(settings["release"]) / "runtime/bin/robot-launcher"
    os.execv(
        "/usr/bin/python3",
        ["/usr/bin/python3", "-I", str(launcher), "--config", str(config)],
    )


if __name__ == "__main__":
    main()
