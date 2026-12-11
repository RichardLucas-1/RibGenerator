"""Contract tests for the backend-neutral V0.2-D2 geometry protocol."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
sys.path.insert(0, str(PYTHON_SOURCE))

from geometry import (
    GeometryBackend,
    GeometryT,
    RibGeometryNetwork,
    extrude,
    inspect_geometry,
    make_polyline,
    realize_rib,
    realize_rib_network,
    translate,
)
from rib import RibDefinition, Vector3D, build_rib_definitions
from surface import Point3D


class FakeBackend:
    """Symbolic backend that records calls and creates no CAD geometry."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def make_polyline(self, points: Sequence[Point3D]) -> str:
        result = f"fake-polyline-{len(self.calls)}"
        self.calls.append(("make_polyline", tuple(points), result))
        return result

    def translate(self, geometry: str, vector: Vector3D) -> str:
        result = f"fake-translation-{len(self.calls)}"
        self.calls.append(("translate", geometry, vector, result))
        return result

    def extrude(self, geometry: str, direction: Vector3D) -> str:
        result = f"fake-extrusion-{len(self.calls)}"
        self.calls.append(("extrude", geometry, direction, result))
        return result

    def inspect(self, geometry: str) -> Mapping[str, object]:
        result: Mapping[str, object] = {"valid": True, "geometry": geometry}
        self.calls.append(("inspect", geometry, result))
        return result


def test_geometry_backend_protocol_accepts_fake_backend() -> None:
    backend: GeometryBackend[str] = FakeBackend()

    assert isinstance(backend, GeometryBackend)
    assert GeometryT.__name__ == "GeometryT"
    assert {
        "make_polyline",
        "translate",
        "extrude",
        "inspect",
    }.issubset(GeometryBackend.__protocol_attrs__)


def test_fake_backend_records_symbolic_operations() -> None:
    backend = FakeBackend()
    points: tuple[Point3D, ...] = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    )

    path = backend.make_polyline(points)
    moved = backend.translate(path, (0.0, -2.0, 0.0))
    result = backend.extrude(moved, (0.0, 4.0, 0.0))
    diagnostics = backend.inspect(result)

    assert path == "fake-polyline-0"
    assert moved == "fake-translation-1"
    assert result == "fake-extrusion-2"
    assert diagnostics == {"valid": True, "geometry": "fake-extrusion-2"}
    assert backend.calls == [
        ("make_polyline", points, "fake-polyline-0"),
        (
            "translate",
            "fake-polyline-0",
            (0.0, -2.0, 0.0),
            "fake-translation-1",
        ),
        (
            "extrude",
            "fake-translation-1",
            (0.0, 4.0, 0.0),
            "fake-extrusion-2",
        ),
        (
            "inspect",
            "fake-extrusion-2",
            {"valid": True, "geometry": "fake-extrusion-2"},
        ),
    ]


def test_realize_rib_uses_frozen_operation_order_and_vectors() -> None:
    backend = FakeBackend()
    definition = RibDefinition(
        family="U",
        index=0,
        centerline=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        width=4.0,
        height=10.0,
        width_direction=(0.0, 1.0, 0.0),
        height_direction=(0.0, 0.0, 1.0),
    )

    result = realize_rib(definition, backend)

    assert result == "fake-extrusion-3"
    assert backend.calls == [
        ("make_polyline", definition.centerline, "fake-polyline-0"),
        (
            "extrude",
            "fake-polyline-0",
            (0.0, 0.0, 10.0),
            "fake-extrusion-1",
        ),
        (
            "translate",
            "fake-extrusion-1",
            (0.0, -2.0, 0.0),
            "fake-translation-2",
        ),
        (
            "extrude",
            "fake-translation-2",
            (0.0, 4.0, 0.0),
            "fake-extrusion-3",
        ),
    ]


def test_realize_rib_network_preserves_u_v_counts_and_order() -> None:
    u_lines = [
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
    ]
    v_lines = [
        [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
        [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
        [(2.0, 0.0, 0.0), (2.0, 1.0, 0.0)],
    ]
    definitions = build_rib_definitions(u_lines, v_lines, 4.0, 10.0)
    original_definitions = definitions
    backend = FakeBackend()

    u_geometries, v_geometries = realize_rib_network(definitions, backend)

    assert u_geometries == ["fake-extrusion-3", "fake-extrusion-7"]
    assert v_geometries == [
        "fake-extrusion-11",
        "fake-extrusion-15",
        "fake-extrusion-19",
    ]
    assert [backend.calls[offset][1] for offset in range(0, 20, 4)] == [
        definition.centerline
        for definition in (*definitions[0], *definitions[1])
    ]
    assert definitions == original_definitions


def test_rib_geometry_network_type_is_generic() -> None:
    assert RibGeometryNetwork[str] == tuple[list[str], list[str]]


def test_existing_module_level_interfaces_remain_compatible() -> None:
    expected_signatures = {
        make_polyline: ["points"],
        translate: ["geometry", "vector"],
        extrude: ["geometry", "direction"],
        inspect_geometry: ["geometry"],
    }

    for function, expected_parameters in expected_signatures.items():
        assert list(inspect.signature(function).parameters) == expected_parameters
