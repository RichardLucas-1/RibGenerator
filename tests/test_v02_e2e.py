"""Cross-module pure-Python regression tests for the frozen V0.2 core."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from geometry import realize_rib_network
from rib import RibDefinition, RibDefinitionNetwork, Vector3D, build_centerlines, build_rib_definitions
from surface import Point3D, sample_surface


class MockSurface:
    """Plane test surface S(u, v) = (u, v, 0)."""

    def evaluate(self, u: float, v: float) -> Point3D:
        return u, v, 0.0


@dataclass(frozen=True)
class FakeGeometry:
    """Opaque symbolic geometry returned by the test-only backend."""

    identifier: int


class FakeBackend:
    """Backend test double that records every requested geometry operation."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def _geometry(self) -> FakeGeometry:
        return FakeGeometry(len(self.calls))

    def make_polyline(self, points: Sequence[Point3D]) -> FakeGeometry:
        result = self._geometry()
        self.calls.append(("make_polyline", tuple(points), result))
        return result

    def extrude(self, geometry: FakeGeometry, direction: Vector3D) -> FakeGeometry:
        result = self._geometry()
        self.calls.append(("extrude", geometry, direction, result))
        return result

    def translate(self, geometry: FakeGeometry, vector: Vector3D) -> FakeGeometry:
        result = self._geometry()
        self.calls.append(("translate", geometry, vector, result))
        return result

    def inspect(self, geometry: FakeGeometry) -> Mapping[str, object]:
        return {"geometry": geometry}


def _freeze_lines(lines: list[list[Point3D]]) -> tuple[tuple[Point3D, ...], ...]:
    return tuple(tuple(line) for line in lines)


def _assert_definition_metadata(
    definitions: RibDefinitionNetwork, width: float, height: float
) -> None:
    u_definitions, v_definitions = definitions
    assert [(item.family, item.index) for item in u_definitions] == [
        ("U", index) for index in range(len(u_definitions))
    ]
    assert [(item.family, item.index) for item in v_definitions] == [
        ("V", index) for index in range(len(v_definitions))
    ]
    assert all(item.width == width and item.height == height for item in u_definitions)
    assert all(item.width == width and item.height == height for item in v_definitions)


def _assert_geometry_execution(
    definitions: RibDefinitionNetwork, backend: FakeBackend
) -> None:
    all_definitions: list[RibDefinition] = [
        *definitions[0],
        *definitions[1],
    ]
    assert [call[0] for call in backend.calls] == [
        operation
        for _ in all_definitions
        for operation in ("make_polyline", "extrude", "translate", "extrude")
    ]

    for offset, definition in enumerate(all_definitions):
        start = offset * 4
        path_call, height_call, translate_call, width_call = backend.calls[start : start + 4]
        assert path_call[1] == definition.centerline
        assert height_call[2] == tuple(
            component * definition.height for component in definition.height_direction
        )
        assert translate_call[2] == tuple(
            component * (-definition.width / 2.0)
            for component in definition.width_direction
        )
        assert width_call[2] == tuple(
            component * definition.width for component in definition.width_direction
        )


def test_v02_e2e_two_by_two_grid() -> None:
    point_grid = sample_surface(MockSurface(), 2, 2)
    point_grid_before = _freeze_lines(point_grid)

    u_lines, v_lines = build_centerlines(point_grid)
    u_lines_before = _freeze_lines(u_lines)
    v_lines_before = _freeze_lines(v_lines)
    definitions = build_rib_definitions(u_lines, v_lines, 4.0, 10.0)
    definitions_before = (definitions[0].copy(), definitions[1].copy())
    backend = FakeBackend()

    u_geometries, v_geometries = realize_rib_network(definitions, backend)

    assert len(point_grid) == 3
    assert all(len(row) == 3 for row in point_grid)
    assert len(u_geometries) == 3
    assert len(v_geometries) == 3
    assert definitions[0][1].centerline == (
        (0.0, 0.5, 0.0),
        (0.5, 0.5, 0.0),
        (1.0, 0.5, 0.0),
    )
    assert definitions[1][1].centerline == (
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.5, 1.0, 0.0),
    )
    _assert_definition_metadata(definitions, 4.0, 10.0)
    _assert_geometry_execution(definitions, backend)
    assert _freeze_lines(point_grid) == point_grid_before
    assert _freeze_lines(u_lines) == u_lines_before
    assert _freeze_lines(v_lines) == v_lines_before
    assert definitions == definitions_before


def test_v02_e2e_three_by_five_grid() -> None:
    point_grid = sample_surface(MockSurface(), 3, 5)
    point_grid_before = _freeze_lines(point_grid)

    u_lines, v_lines = build_centerlines(point_grid)
    u_lines_before = _freeze_lines(u_lines)
    v_lines_before = _freeze_lines(v_lines)
    definitions = build_rib_definitions(u_lines, v_lines, 3.5, 7.25)
    definitions_before = (definitions[0].copy(), definitions[1].copy())
    backend = FakeBackend()

    u_geometries, v_geometries = realize_rib_network(definitions, backend)

    assert len(point_grid) == 4
    assert all(len(row) == 6 for row in point_grid)
    assert len(u_geometries) == 6
    assert all(len(definition.centerline) == 4 for definition in definitions[0])
    assert len(v_geometries) == 4
    assert all(len(definition.centerline) == 6 for definition in definitions[1])
    assert definitions[0][4].centerline == (
        (0.0, 0.8, 0.0),
        (1 / 3, 0.8, 0.0),
        (2 / 3, 0.8, 0.0),
        (1.0, 0.8, 0.0),
    )
    assert definitions[1][2].centerline == (
        (2 / 3, 0.0, 0.0),
        (2 / 3, 0.2, 0.0),
        (2 / 3, 0.4, 0.0),
        (2 / 3, 0.6, 0.0),
        (2 / 3, 0.8, 0.0),
        (2 / 3, 1.0, 0.0),
    )
    _assert_definition_metadata(definitions, 3.5, 7.25)
    _assert_geometry_execution(definitions, backend)
    assert _freeze_lines(point_grid) == point_grid_before
    assert _freeze_lines(u_lines) == u_lines_before
    assert _freeze_lines(v_lines) == v_lines_before
    assert definitions == definitions_before
