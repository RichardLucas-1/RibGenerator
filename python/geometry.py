"""Backend-neutral geometry-operation interfaces for RibGenerator.

These placeholders isolate future RhinoCommon operations from the sampling and
rib-domain modules.  No Polyline, transform, extrusion, or inspection operation
is executed in V0.2-A.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, TypeVar, runtime_checkable

from rib import RibDefinition, RibDefinitionNetwork, Vector3D
from surface import Point3D


GeometryT = TypeVar("GeometryT")
RibGeometryNetwork = tuple[list[GeometryT], list[GeometryT]]


@runtime_checkable
class GeometryBackend(Protocol[GeometryT]):
    """Minimal backend contract implemented by CAD adapters and test doubles."""

    def make_polyline(self, points: Sequence[Point3D]) -> GeometryT:
        """Create an open path while preserving the supplied point order."""

        ...

    def translate(self, geometry: GeometryT, vector: Vector3D) -> GeometryT:
        """Return a translated geometry without mutating the input geometry."""

        ...

    def extrude(self, geometry: GeometryT, direction: Vector3D) -> GeometryT:
        """Return a geometry extruded along the supplied direction vector."""

        ...

    def inspect(self, geometry: GeometryT) -> Mapping[str, object]:
        """Return backend-specific diagnostics through a plain mapping."""

        ...


def _scale_vector(vector: Vector3D, scale: float) -> Vector3D:
    """Scale a pure-Python three-dimensional vector."""

    x, y, z = vector
    return x * scale, y * scale, z * scale


def realize_rib(
    definition: RibDefinition,
    backend: GeometryBackend[GeometryT],
) -> GeometryT:
    """Realize one rib definition through backend-neutral geometry operations."""

    height_vector = _scale_vector(
        definition.height_direction, definition.height
    )
    half_width_offset = _scale_vector(
        definition.width_direction, -definition.width / 2.0
    )
    width_vector = _scale_vector(definition.width_direction, definition.width)

    centerline_geometry = backend.make_polyline(definition.centerline)
    height_geometry = backend.extrude(centerline_geometry, height_vector)
    centered_geometry = backend.translate(height_geometry, half_width_offset)
    return backend.extrude(centered_geometry, width_vector)


def realize_rib_network(
    definitions: RibDefinitionNetwork,
    backend: GeometryBackend[GeometryT],
) -> RibGeometryNetwork[GeometryT]:
    """Realize U/V definition groups without changing their count or order."""

    u_definitions, v_definitions = definitions
    u_geometries = [realize_rib(definition, backend) for definition in u_definitions]
    v_geometries = [realize_rib(definition, backend) for definition in v_definitions]
    return u_geometries, v_geometries


def make_polyline(points: Any) -> Any:
    """Create a future polyline from an ordered point collection."""

    raise NotImplementedError(
        "Polyline creation is intentionally not implemented in V0.2-A."
    )


def extrude(geometry: Any, direction: Any) -> Any:
    """Extrude future geometry along a supplied direction vector."""

    raise NotImplementedError(
        "Extrusion is intentionally not implemented in V0.2-A."
    )


def translate(geometry: Any, vector: Any) -> Any:
    """Return a future translated copy without mutating the input geometry."""

    raise NotImplementedError(
        "Translation is intentionally not implemented in V0.2-A."
    )


def inspect_geometry(geometry: Any) -> Any:
    """Return future validity, closure, edge, and bounding-box diagnostics."""

    raise NotImplementedError(
        "Geometry inspection is intentionally not implemented in V0.2-A."
    )
