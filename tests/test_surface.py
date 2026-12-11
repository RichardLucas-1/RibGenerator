"""Tests for the Rhino-independent V0.2-B surface sampling layer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import get_type_hints

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from surface import Point3D, sample_surface


class MockSurface:
    """Minimal test double for the V0.2-B surface evaluation contract."""

    def evaluate(self, u: float, v: float) -> Point3D:
        """Return a point on the plane S(u, v) = (u, v, 0)."""

        return (u, v, 0.0)


def test_surface_sampling_type_contract_is_frozen() -> None:
    assert Point3D == tuple[float, float, float]
    assert get_type_hints(sample_surface)["return"] == list[list[Point3D]]


@pytest.mark.parametrize(
    ("u_count", "v_count", "expected_point_count"),
    [(2, 2, 9), (3, 5, 24), (1, 1, 4)],
)
def test_sample_surface_returns_expected_number_of_points(
    u_count: int, v_count: int, expected_point_count: int
) -> None:
    point_grid = sample_surface(MockSurface(), u_count, v_count)

    assert len(point_grid) == u_count + 1
    assert all(len(v_points) == v_count + 1 for v_points in point_grid)
    assert sum(len(v_points) for v_points in point_grid) == expected_point_count


@pytest.mark.parametrize(("u_count", "v_count"), [(2, 2), (3, 5), (1, 1)])
def test_sample_surface_includes_correct_boundary_points(
    u_count: int, v_count: int
) -> None:
    point_grid = sample_surface(MockSurface(), u_count, v_count)

    assert point_grid[0][0] == (0.0, 0.0, 0.0)
    assert point_grid[0][v_count] == (0.0, 1.0, 0.0)
    assert point_grid[u_count][0] == (1.0, 0.0, 0.0)
    assert point_grid[u_count][v_count] == (1.0, 1.0, 0.0)


def test_point_grid_uses_u_as_outer_index_and_v_as_inner_index() -> None:
    point_grid = sample_surface(MockSurface(), 3, 5)

    assert point_grid[1][0] == pytest.approx((1 / 3, 0.0, 0.0))
    assert point_grid[0][1] == pytest.approx((0.0, 1 / 5, 0.0))
    assert point_grid[2][4] == pytest.approx((2 / 3, 4 / 5, 0.0))


def test_sample_surface_rejects_surface_without_evaluate() -> None:
    with pytest.raises(ValueError, match=r"callable evaluate\(u, v\)"):
        sample_surface(object(), 1, 1)
