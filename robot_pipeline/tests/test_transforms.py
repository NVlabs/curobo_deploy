# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest
from robot_pipeline.transforms import validate_transform


def test_validate_transform_accepts_identity() -> None:
    output = validate_transform(np.eye(4))
    assert output.shape == (4, 4)
    assert output.dtype == np.float32


@pytest.mark.parametrize(
    "value",
    (
        np.zeros((3, 3)),
        np.full((4, 4), np.nan),
        np.diag((1.0, 1.0, -1.0, 1.0)),
    ),
)
def test_validate_transform_rejects_invalid_values(value: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_transform(value)
