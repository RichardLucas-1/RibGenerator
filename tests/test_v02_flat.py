"""Contract tests for the frozen RibGenerator public inputs and Core seams.

The tests intentionally use no RhinoCommon geometry. They verify public
interfaces and validation rules that remain stable across later stages.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from geometry import extrude, inspect_geometry, make_polyline, translate
from main import generate_ribs
from rib import build_centerlines
from surface import sample_surface


SURFACE_PLACEHOLDER = object()


def test_required_interfaces_exist_with_expected_parameters() -> None:
    """Freeze the public function names and parameter order for V0.2."""

    expected_signatures = {
        sample_surface: ["surface", "u_count", "v_count"],
        build_centerlines: ["point_grid"],
        make_polyline: ["points"],
        extrude: ["geometry", "direction"],
        translate: ["geometry", "vector"],
        inspect_geometry: ["geometry"],
        generate_ribs: [
            "surface",
            "u_count",
            "v_count",
            "rib_width",
            "rib_height",
        ],
    }

    for function, expected_parameters in expected_signatures.items():
        assert callable(function)
        assert list(inspect.signature(function).parameters) == expected_parameters


@pytest.mark.parametrize("invalid_u_count", [0, -1, 1.5, True, None])
def test_u_count_must_be_an_integer_at_least_one(invalid_u_count: object) -> None:
    with pytest.raises(ValueError, match=r"u_count must be an integer >= 1"):
        generate_ribs(SURFACE_PLACEHOLDER, invalid_u_count, 1, 1.0, 1.0)


@pytest.mark.parametrize("invalid_v_count", [0, -1, 1.5, True, None])
def test_v_count_must_be_an_integer_at_least_one(invalid_v_count: object) -> None:
    with pytest.raises(ValueError, match=r"v_count must be an integer >= 1"):
        generate_ribs(SURFACE_PLACEHOLDER, 1, invalid_v_count, 1.0, 1.0)


@pytest.mark.parametrize(
    "invalid_width", [0, -0.1, float("nan"), float("inf"), True, None]
)
def test_rib_width_must_be_finite_and_positive(invalid_width: object) -> None:
    with pytest.raises(ValueError, match=r"rib_width must be a finite number > 0"):
        generate_ribs(SURFACE_PLACEHOLDER, 1, 1, invalid_width, 1.0)


@pytest.mark.parametrize(
    "invalid_height", [0, -0.1, float("nan"), float("inf"), True, None]
)
def test_rib_height_must_be_finite_and_positive(invalid_height: object) -> None:
    with pytest.raises(ValueError, match=r"rib_height must be a finite number > 0"):
        generate_ribs(SURFACE_PLACEHOLDER, 1, 1, 1.0, invalid_height)


def test_surface_is_required() -> None:
    with pytest.raises(ValueError, match=r"surface must not be None"):
        generate_ribs(None, 1, 1, 1.0, 1.0)


@pytest.mark.parametrize(
    ("u_count", "v_count", "invalid_name"),
    [(0, 1, "u_count"), (1, 0, "v_count")],
)
def test_sample_surface_enforces_count_rules(
    u_count: int, v_count: int, invalid_name: str
) -> None:
    with pytest.raises(ValueError, match=invalid_name):
        sample_surface(SURFACE_PLACEHOLDER, u_count, v_count)


def test_centerline_interface_rejects_missing_point_grid() -> None:
    with pytest.raises(ValueError, match=r"point_grid must not be None"):
        build_centerlines(None)
