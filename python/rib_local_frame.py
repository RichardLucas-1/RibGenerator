"""Rhino-independent pointwise U/V-family rib-frame construction."""

from __future__ import annotations

from dataclasses import dataclass
import math

from rib import RibFamily
from surface import Point3D
from surface_differential import Parameter2D, SurfaceFirstOrderSample, Vector3D


# Vector lengths are in model units. Unit and alignment checks are dimensionless.
_MIN_VECTOR_LENGTH = 1e-12
_UNIT_LENGTH_TOLERANCE = 1e-9
_ALIGNMENT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class RibLocalFrameSample:
    """One immutable canonical frame at one U/V-family surface sample."""

    family: RibFamily
    normalized_uv: Parameter2D
    native_uv: Parameter2D
    point: Point3D
    tangent: Vector3D
    width_axis: Vector3D
    parametric_normal: Vector3D


def _finite_vector(value: object, name: str) -> Vector3D:
    """Return three finite coordinates without validating unrelated sample data."""

    try:
        if len(value) != 3:  # type: ignore[arg-type]
            raise ValueError
        coordinates = tuple(float(item) for item in value)  # type: ignore[union-attr]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain exactly three finite numbers.") from exc

    if not all(math.isfinite(coordinate) for coordinate in coordinates):
        raise ValueError(f"{name} must contain exactly three finite numbers.")
    return coordinates  # type: ignore[return-value]


def _length(vector: Vector3D) -> float:
    return math.hypot(*vector)


def _scale(vector: Vector3D, factor: float) -> Vector3D:
    return tuple(coordinate * factor for coordinate in vector)  # type: ignore[return-value]


def _dot(left: Vector3D, right: Vector3D) -> float:
    return sum(a * b for a, b in zip(left, right))


def _cross(left: Vector3D, right: Vector3D) -> Vector3D:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(vector: Vector3D, name: str) -> Vector3D:
    length = _length(vector)
    if not math.isfinite(length) or length <= _MIN_VECTOR_LENGTH:
        raise ValueError(
            f"{name} is non-finite or degenerate at length tolerance "
            f"{_MIN_VECTOR_LENGTH}."
        )
    return _scale(vector, 1.0 / length)


def _require_close(label: str, actual: float, expected: float, tolerance: float) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(
            f"frame {label} invariant failed: expected {expected}, got {actual}, "
            f"tolerance {tolerance}."
        )


def _validate_frame(tangent: Vector3D, width_axis: Vector3D, normal: Vector3D) -> None:
    """Reject any result that does not satisfy the frozen frame invariants."""

    _require_close("tangent unit length", _length(tangent), 1.0, _UNIT_LENGTH_TOLERANCE)
    _require_close("width-axis unit length", _length(width_axis), 1.0, _UNIT_LENGTH_TOLERANCE)
    _require_close("normal unit length", _length(normal), 1.0, _UNIT_LENGTH_TOLERANCE)
    _require_close("tangent-width orthogonality", _dot(tangent, width_axis), 0.0, _ALIGNMENT_TOLERANCE)
    _require_close("tangent-normal orthogonality", _dot(tangent, normal), 0.0, _ALIGNMENT_TOLERANCE)
    _require_close("width-normal orthogonality", _dot(width_axis, normal), 0.0, _ALIGNMENT_TOLERANCE)

    handedness = _cross(tangent, width_axis)
    for index, (actual, expected) in enumerate(zip(handedness, normal)):
        _require_close(
            f"handedness component {index}",
            actual,
            expected,
            _ALIGNMENT_TOLERANCE,
        )


def build_rib_local_frame(
    sample: SurfaceFirstOrderSample, family: RibFamily
) -> RibLocalFrameSample:
    """Build the canonical pointwise frame for increasing U or increasing V."""

    if not isinstance(sample, SurfaceFirstOrderSample):
        raise TypeError(
            "sample must be a SurfaceFirstOrderSample; "
            f"got {type(sample).__name__}."
        )
    if family not in ("U", "V"):
        raise ValueError(f"family must be 'U' or 'V'; got {family!r}.")

    derivative_name = "du_normalized" if family == "U" else "dv_normalized"
    derivative = _finite_vector(getattr(sample, derivative_name), derivative_name)
    normal = _finite_vector(sample.parametric_normal, "parametric_normal")

    tangent = _unit(derivative, derivative_name)
    _require_close(
        "supplied parametric-normal unit length",
        _length(normal),
        1.0,
        _UNIT_LENGTH_TOLERANCE,
    )

    width_axis = _unit(_cross(normal, tangent), "parametric_normal x tangent")
    _require_close(
        "selected tangent-normal orthogonality",
        _dot(tangent, normal),
        0.0,
        _ALIGNMENT_TOLERANCE,
    )
    _validate_frame(tangent, width_axis, normal)

    return RibLocalFrameSample(
        family=family,
        normalized_uv=sample.normalized_uv,
        native_uv=sample.native_uv,
        point=sample.point,
        tangent=tangent,
        width_axis=width_axis,
        parametric_normal=normal,
    )
