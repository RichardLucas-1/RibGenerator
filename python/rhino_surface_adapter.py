"""Rhino-style surface adapter for the normalized Core sampling contract."""

from __future__ import annotations

import math

from surface import Point3D
from surface_differential import SurfaceFirstOrderSample, Vector3D


# The derivative threshold is in model units per normalized parameter. The
# parametric-sine threshold is dimensionless and detects near-collinearity.
_MIN_NORMALIZED_DERIVATIVE_LENGTH = 1e-12
_MIN_PARAMETRIC_SINE = 1e-12


def _finite_number(value: object, name: str) -> float:
    """Return a finite float while rejecting non-numeric scalar inputs."""

    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number; got {value!r}.") from exc

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _finite_xyz(value: object, name: str) -> tuple[float, float, float]:
    """Return finite XYZ coordinates from a Rhino-style point or vector."""

    try:
        coordinates = (
            float(getattr(value, "X")),
            float(getattr(value, "Y")),
            float(getattr(value, "Z")),
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must provide finite X/Y/Z coordinates.") from exc

    if not all(math.isfinite(coordinate) for coordinate in coordinates):
        raise RuntimeError(f"{name} must provide finite X/Y/Z coordinates.")
    return coordinates


def _scale(vector: Vector3D, factor: float) -> Vector3D:
    return (
        vector[0] * factor,
        vector[1] * factor,
        vector[2] * factor,
    )


def _length(vector: Vector3D) -> float:
    return math.hypot(*vector)


def _cross(left: Vector3D, right: Vector3D) -> Vector3D:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _require_regular(vector: Vector3D, name: str) -> float:
    length = _length(vector)
    if (
        not all(math.isfinite(coordinate) for coordinate in vector)
        or not math.isfinite(length)
        or length <= _MIN_NORMALIZED_DERIVATIVE_LENGTH
    ):
        raise RuntimeError(
            f"{name} is non-finite or degenerate at length tolerance "
            f"{_MIN_NORMALIZED_DERIVATIVE_LENGTH}."
        )
    return length


class RhinoSurfaceAdapter:
    """Adapt a Rhino-style ``Surface`` to normalized ``evaluate(u, v)`` calls."""

    def __init__(self, rhino_surface: object) -> None:
        domain = getattr(rhino_surface, "Domain", None)
        point_at = getattr(rhino_surface, "PointAt", None)
        if not callable(domain) or not callable(point_at):
            raise ValueError(
                "rhino_surface must provide callable Domain(index) and PointAt(u, v)."
            )

        u_domain = domain(0)
        v_domain = domain(1)
        self._u0 = _finite_number(getattr(u_domain, "T0", None), "U Domain T0")
        self._u1 = _finite_number(getattr(u_domain, "T1", None), "U Domain T1")
        self._v0 = _finite_number(getattr(v_domain, "T0", None), "V Domain T0")
        self._v1 = _finite_number(getattr(v_domain, "T1", None), "V Domain T1")

        if self._u0 == self._u1:
            raise ValueError("U Domain must have non-zero length.")
        if self._v0 == self._v1:
            raise ValueError("V Domain must have non-zero length.")

        self._rhino_surface = rhino_surface
        self._point_at = point_at

    def _map_normalized_uv(
        self, u: float, v: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Validate and map normalized U/V through the captured domains."""

        normalized_u = _finite_number(u, "u")
        normalized_v = _finite_number(v, "v")
        if not 0.0 <= normalized_u <= 1.0:
            raise ValueError(f"u must be within [0, 1]; got {u!r}.")
        if not 0.0 <= normalized_v <= 1.0:
            raise ValueError(f"v must be within [0, 1]; got {v!r}.")

        u_span = self._u1 - self._u0
        v_span = self._v1 - self._v0
        native_u = self._u0 + normalized_u * u_span
        native_v = self._v0 + normalized_v * v_span
        return (normalized_u, normalized_v), (native_u, native_v)

    def evaluate(self, u: float, v: float) -> Point3D:
        """Evaluate normalized U/V coordinates and return a Core ``Point3D``."""

        _, (real_u, real_v) = self._map_normalized_uv(u, v)
        point = self._point_at(real_u, real_v)
        return float(point.X), float(point.Y), float(point.Z)

    def evaluate_first_order(self, u: float, v: float) -> SurfaceFirstOrderSample:
        """Evaluate point, normalized derivatives, and parametric normal."""

        normalized_uv, native_uv = self._map_normalized_uv(u, v)
        evaluate = getattr(self._rhino_surface, "Evaluate", None)
        if not callable(evaluate):
            raise ValueError(
                "rhino_surface must provide callable Evaluate(u, v, 1) "
                "for first-order evaluation."
            )

        try:
            evaluation = evaluate(native_uv[0], native_uv[1], 1)
        except Exception as exc:
            raise RuntimeError("Rhino first-order surface evaluation raised.") from exc

        try:
            success, point_value, derivatives = evaluation
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Rhino first-order evaluation returned malformed result data."
            ) from exc

        if not bool(success):
            raise RuntimeError("Rhino first-order surface evaluation reported failure.")

        try:
            if len(derivatives) < 2:
                raise RuntimeError(
                    "Rhino first-order evaluation returned fewer than two derivatives."
                )
            du_native = _finite_xyz(derivatives[0], "native U derivative")
            dv_native = _finite_xyz(derivatives[1], "native V derivative")
        except (TypeError, AttributeError, IndexError) as exc:
            raise RuntimeError(
                "Rhino first-order evaluation returned malformed derivative data."
            ) from exc

        point = _finite_xyz(point_value, "evaluated point")
        du_normalized = _scale(du_native, self._u1 - self._u0)
        dv_normalized = _scale(dv_native, self._v1 - self._v0)
        du_length = _require_regular(du_normalized, "du_normalized")
        dv_length = _require_regular(dv_normalized, "dv_normalized")

        normal_unnormalized = _cross(du_normalized, dv_normalized)
        normal_length = _length(normal_unnormalized)
        if (
            not math.isfinite(normal_length)
            or normal_length
            <= _MIN_PARAMETRIC_SINE * du_length * dv_length
        ):
            raise RuntimeError(
                "du_normalized x dv_normalized is degenerate at sine tolerance "
                f"{_MIN_PARAMETRIC_SINE}."
            )
        parametric_normal = _scale(normal_unnormalized, 1.0 / normal_length)

        return SurfaceFirstOrderSample(
            normalized_uv=normalized_uv,
            native_uv=native_uv,
            point=point,
            du_normalized=du_normalized,
            dv_normalized=dv_normalized,
            parametric_normal=parametric_normal,
        )
