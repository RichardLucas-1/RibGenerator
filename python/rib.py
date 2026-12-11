"""Pure-Python rib-domain definitions for RibGenerator V0.2-C/D1."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

from surface import Point3D


PointGrid = list[list[Point3D]]
Centerline = list[Point3D]
CenterlineNetwork = tuple[list[Centerline], list[Centerline]]
Vector3D = tuple[float, float, float]
RibFamily = Literal["U", "V"]
DefinitionCenterline = tuple[Point3D, ...]


@dataclass(frozen=True)
class RibDefinition:
    """Backend-independent parameters for one flat rib."""

    family: RibFamily
    index: int
    centerline: DefinitionCenterline
    width: float
    height: float
    width_direction: Vector3D
    height_direction: Vector3D


RibDefinitionNetwork = tuple[list[RibDefinition], list[RibDefinition]]


def _require_positive_dimension(name: str, value: float) -> float:
    """Return a validated finite, positive dimension as a float."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number > 0; got {value!r}.")

    return float(value)


def _freeze_rib_group(
    lines: list[Centerline],
    family: RibFamily,
    width: float,
    height: float,
    width_direction: Vector3D,
) -> list[RibDefinition]:
    """Create one indexed family of immutable-centerline rib definitions."""

    if not isinstance(lines, list) or not lines:
        raise ValueError(f"{family.lower()}_lines must contain at least one centerline.")

    definitions: list[RibDefinition] = []
    for index, centerline in enumerate(lines):
        if not isinstance(centerline, list) or len(centerline) < 2:
            raise ValueError(
                f"{family.lower()}_lines[{index}] must contain at least two points."
            )

        definitions.append(
            RibDefinition(
                family=family,
                index=index,
                centerline=tuple(centerline),
                width=width,
                height=height,
                width_direction=width_direction,
                height_direction=(0.0, 0.0, 1.0),
            )
        )

    return definitions


def build_rib_definitions(
    u_lines: list[Centerline],
    v_lines: list[Centerline],
    rib_width: float,
    rib_height: float,
) -> RibDefinitionNetwork:
    """Build backend-independent flat-rib definitions for both line families."""

    width = _require_positive_dimension("rib_width", rib_width)
    height = _require_positive_dimension("rib_height", rib_height)

    u_rib_definitions = _freeze_rib_group(
        u_lines,
        family="U",
        width=width,
        height=height,
        width_direction=(0.0, 1.0, 0.0),
    )
    v_rib_definitions = _freeze_rib_group(
        v_lines,
        family="V",
        width=width,
        height=height,
        width_direction=(1.0, 0.0, 0.0),
    )

    return u_rib_definitions, v_rib_definitions


def build_centerlines(point_grid: PointGrid) -> CenterlineNetwork:
    """Return ``(u_lines, v_lines)`` extracted from a rectangular point grid.

    U-direction lines fix the V index and traverse increasing U indices.
    V-direction lines fix the U index and traverse increasing V indices.
    New line lists are returned; the input grid is not modified or reused as
    an output line.

    Raises
    ------
    ValueError
        If the grid is missing, smaller than 2 x 2, or not rectangular.
    """

    if point_grid is None:
        raise ValueError("point_grid must not be None.")

    if not isinstance(point_grid, list) or len(point_grid) < 2:
        raise ValueError("point_grid must contain at least two U rows.")

    if not isinstance(point_grid[0], list) or len(point_grid[0]) < 2:
        raise ValueError("point_grid must contain at least two V points per row.")

    v_size = len(point_grid[0])
    if any(not isinstance(row, list) or len(row) != v_size for row in point_grid):
        raise ValueError("point_grid must be rectangular.")

    u_size = len(point_grid)
    u_lines = [
        [point_grid[i][j] for i in range(u_size)] for j in range(v_size)
    ]
    v_lines = [
        [point_grid[i][j] for j in range(v_size)] for i in range(u_size)
    ]

    return u_lines, v_lines
