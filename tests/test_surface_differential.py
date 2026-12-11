"""Pure-Core tests for first-order surface differential data."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from surface_differential import SurfaceFirstOrderSample


def test_surface_first_order_sample_is_immutable_and_rhino_independent() -> None:
    sample = SurfaceFirstOrderSample(
        normalized_uv=(0.25, 0.75),
        native_uv=(3.5, 10.0),
        point=(3.5, 10.0, 13.5),
        du_normalized=(6.0, 0.0, 6.0),
        dv_normalized=(0.0, 20.0, 20.0),
        parametric_normal=(-0.577350269, -0.577350269, 0.577350269),
    )

    with pytest.raises(FrozenInstanceError):
        sample.point = (0.0, 0.0, 0.0)  # type: ignore[misc]

    assert "Rhino" not in sys.modules
