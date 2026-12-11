"""Rhino-independent first-order surface differential data."""

from __future__ import annotations

from dataclasses import dataclass

from surface import Point3D


Vector3D = tuple[float, float, float]
Parameter2D = tuple[float, float]


@dataclass(frozen=True)
class SurfaceFirstOrderSample:
    """Immutable first-order sample expressed in normalized parameters."""

    normalized_uv: Parameter2D
    native_uv: Parameter2D
    point: Point3D
    du_normalized: Vector3D
    dv_normalized: Vector3D
    parametric_normal: Vector3D
