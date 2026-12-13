# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


def test_single_mapper_config_uses_per_voxel_attributes():
    import json
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    for name in ("mapper_single.json",):
        config = json.loads((project_root / "tools/mapping" / name).read_text())
        assert config["instance_grid_size"] == config["color_grid_size"] == config["feature_block_grid_size"] == config["block_size"]
        assert config["esdf_voxel_size"] == .02
        assert config["esdf_grid_shape"] == [100, 100, 75]
