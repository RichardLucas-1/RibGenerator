"""Tests for the pure-Python V0.2-C centerline network."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import get_type_hints

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from rib import Centerline, CenterlineNetwork, Point3D, PointGrid, build_centerlines


def make_point_grid(u_count: int, v_count: int) -> PointGrid:
    return [
        [(float(i), float(j), 0.0) for j in range(v_count + 1)]
        for i in range(u_count + 1)
    ]


def test_centerline_type_contract_is_frozen() -> None:
    assert Point3D == tuple[float, float, float]
    assert PointGrid == list[list[Point3D]]
    assert Centerline == list[Point3D]
    assert CenterlineNetwork == tuple[list[Centerline], list[Centerline]]
    hints = get_type_hints(build_centerlines)
    assert hints["point_grid"] == PointGrid
    assert hints["return"] == CenterlineNetwork


@pytest.mark.parametrize(("u_count", "v_count"), [(2, 2), (3, 5), (1, 1)])
def test_centerline_counts_and_point_counts(u_count: int, v_count: int) -> None:
    u_lines, v_lines = build_centerlines(make_point_grid(u_count, v_count))

    assert len(u_lines) == v_count + 1
    assert all(len(line) == u_count + 1 for line in u_lines)
    assert len(v_lines) == u_count + 1
    assert all(len(line) == v_count + 1 for line in v_lines)


def test_two_by_two_centerline_network_is_exact() -> None:
    point_grid = make_point_grid(2, 2)

    u_lines, v_lines = build_centerlines(point_grid)

    assert u_lines == [
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
        [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (2.0, 1.0, 0.0)],
        [(0.0, 2.0, 0.0), (1.0, 2.0, 0.0), (2.0, 2.0, 0.0)],
    ]
    assert v_lines == point_grid
    assert all(line is not row for line, row in zip(v_lines, point_grid))


def test_three_by_five_direction_order_is_not_swapped() -> None:
    point_grid = make_point_grid(3, 5)

    u_lines, v_lines = build_centerlines(point_grid)

    assert u_lines[4] == [
        (0.0, 4.0, 0.0),
        (1.0, 4.0, 0.0),
        (2.0, 4.0, 0.0),
        (3.0, 4.0, 0.0),
    ]
    assert v_lines[2] == [
        (2.0, 0.0, 0.0),
        (2.0, 1.0, 0.0),
        (2.0, 2.0, 0.0),
        (2.0, 3.0, 0.0),
        (2.0, 4.0, 0.0),
        (2.0, 5.0, 0.0),
    ]


@pytest.mark.parametrize("empty_grid", [[], [[]]])
def test_empty_point_grid_is_rejected(empty_grid: PointGrid) -> None:
    with pytest.raises(ValueError, match=r"at least two"):
        build_centerlines(empty_grid)


def test_irregular_point_grid_is_rejected() -> None:
    point_grid = [
        [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [(1.0, 0.0, 0.0)],
    ]

    with pytest.raises(ValueError, match=r"rectangular"):
        build_centerlines(point_grid)
