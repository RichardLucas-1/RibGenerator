"""Tests for the pure-Python V0.2-D1 Rib Definition Core."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import sys
from pathlib import Path
from typing import get_type_hints

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from rib import (
    Centerline,
    DefinitionCenterline,
    RibDefinition,
    RibDefinitionNetwork,
    build_rib_definitions,
)


def make_line(x: float, point_count: int = 3) -> Centerline:
    return [(x, float(j), 0.0) for j in range(point_count)]


def test_rib_definition_type_contract_is_frozen() -> None:
    hints = get_type_hints(RibDefinition)
    assert hints["centerline"] == DefinitionCenterline
    assert get_type_hints(build_rib_definitions)["return"] == RibDefinitionNetwork


def test_build_rib_definitions_preserves_counts_and_family_indices() -> None:
    u_lines = [make_line(0.0), make_line(1.0), make_line(2.0)]
    v_lines = [make_line(10.0), make_line(11.0)]

    u_definitions, v_definitions = build_rib_definitions(
        u_lines, v_lines, 4.0, 10.0
    )

    assert len(u_definitions) == 3
    assert len(v_definitions) == 2
    assert [(item.family, item.index) for item in u_definitions] == [
        ("U", 0),
        ("U", 1),
        ("U", 2),
    ]
    assert [(item.family, item.index) for item in v_definitions] == [
        ("V", 0),
        ("V", 1),
    ]


def test_build_rib_definitions_saves_parameters_and_flat_directions() -> None:
    u_definitions, v_definitions = build_rib_definitions(
        [make_line(0.0)], [make_line(1.0)], rib_width=4, rib_height=10
    )

    u_definition = u_definitions[0]
    v_definition = v_definitions[0]
    assert (u_definition.width, u_definition.height) == (4.0, 10.0)
    assert (v_definition.width, v_definition.height) == (4.0, 10.0)
    assert u_definition.width_direction == (0.0, 1.0, 0.0)
    assert v_definition.width_direction == (1.0, 0.0, 0.0)
    assert u_definition.height_direction == (0.0, 0.0, 1.0)
    assert v_definition.height_direction == (0.0, 0.0, 1.0)


def test_centerline_is_frozen_without_modifying_or_aliasing_input() -> None:
    u_lines = [make_line(0.0)]
    v_lines = [make_line(1.0)]
    original_u_lines = [line.copy() for line in u_lines]
    original_v_lines = [line.copy() for line in v_lines]

    u_definitions, v_definitions = build_rib_definitions(
        u_lines, v_lines, 2.0, 5.0
    )

    assert u_lines == original_u_lines
    assert v_lines == original_v_lines
    assert isinstance(u_definitions[0].centerline, tuple)
    assert isinstance(v_definitions[0].centerline, tuple)

    u_lines[0].append((99.0, 99.0, 99.0))
    assert u_definitions[0].centerline == tuple(original_u_lines[0])

    with pytest.raises(FrozenInstanceError):
        u_definitions[0].width = 3.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("rib_width", "rib_height", "invalid_name"),
    [(0, 1.0, "rib_width"), (1.0, 0, "rib_height")],
)
def test_rib_dimensions_must_be_positive(
    rib_width: float, rib_height: float, invalid_name: str
) -> None:
    with pytest.raises(ValueError, match=invalid_name):
        build_rib_definitions(
            [make_line(0.0)], [make_line(1.0)], rib_width, rib_height
        )


def test_each_centerline_requires_at_least_two_points() -> None:
    with pytest.raises(ValueError, match=r"u_lines\[0\].*at least two points"):
        build_rib_definitions(
            [[(0.0, 0.0, 0.0)]], [make_line(1.0)], 1.0, 1.0
        )
