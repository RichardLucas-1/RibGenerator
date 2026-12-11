"""Rhino-independent curved-rib physical and section intent."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

from rib_local_frame import RibLocalFrameSample
from surface import Point3D
from surface_differential import Vector3D
from surface_rib_path import SurfaceRibPath


CORE_NUMERICAL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class CurvedRibSectionIntent:
    """One ordered rectangular section derived from one frozen path frame."""

    source_frame: RibLocalFrameSample
    growth_direction: Vector3D
    bottom_minus: Point3D
    bottom_plus: Point3D
    top_minus: Point3D
    top_plus: Point3D

    @property
    def anchor_point(self) -> Point3D:
        """Return the original bottom-center point P without copying it."""

        return self.source_frame.point

    @property
    def ordered_corners(self) -> tuple[Point3D, Point3D, Point3D, Point3D]:
        """Return the canonical oriented semantic adjacency for this section."""

        return (
            self.bottom_minus,
            self.bottom_plus,
            self.top_plus,
            self.top_minus,
        )


@dataclass(frozen=True)
class CurvedRibIntent:
    """Physical intent for one source path and its ordered sections."""

    source_path: SurfaceRibPath
    rib_width: float
    rib_height: float
    reference_side: int
    sections: tuple[CurvedRibSectionIntent, ...]


def _positive_size(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number greater than zero; got {value!r}.")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be a finite number greater than zero; got {value!r}.")
    return normalized


def _reference_side(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or value not in (-1, 1)
    ):
        raise ValueError(f"reference_side must be exactly -1 or +1; got {value!r}.")
    return int(value)


def _coordinates(value: object, name: str) -> tuple[float, float, float]:
    try:
        if len(value) != 3:  # type: ignore[arg-type]
            raise ValueError
        coordinates = tuple(float(item) for item in value)  # type: ignore[union-attr]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain exactly three numeric coordinates.") from exc
    return coordinates  # type: ignore[return-value]


def _add(left: Vector3D, right: Vector3D) -> Vector3D:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def _scale(vector: Vector3D, factor: float) -> Vector3D:
    return tuple(coordinate * factor for coordinate in vector)  # type: ignore[return-value]


def _require_finite(value: Vector3D, name: str) -> Vector3D:
    if not all(math.isfinite(coordinate) for coordinate in value):
        raise ValueError(f"generated {name} coordinates must be finite; got {value!r}.")
    return value


def _build_section(
    frame: RibLocalFrameSample,
    half_width: float,
    rib_height: float,
    reference_side: int,
) -> CurvedRibSectionIntent:
    point = _coordinates(frame.point, "point")
    width_axis = _coordinates(frame.width_axis, "width_axis")
    normal = _coordinates(frame.parametric_normal, "parametric_normal")

    growth_direction = _require_finite(
        _scale(normal, reference_side), "growth_direction"
    )
    minus_offset = _scale(width_axis, -half_width)
    plus_offset = _scale(width_axis, half_width)
    height_offset = _scale(growth_direction, rib_height)

    bottom_minus = _require_finite(_add(point, minus_offset), "bottom_minus")
    bottom_plus = _require_finite(_add(point, plus_offset), "bottom_plus")
    top_minus = _require_finite(_add(bottom_minus, height_offset), "top_minus")
    top_plus = _require_finite(_add(bottom_plus, height_offset), "top_plus")

    return CurvedRibSectionIntent(
        source_frame=frame,
        growth_direction=growth_direction,
        bottom_minus=bottom_minus,
        bottom_plus=bottom_plus,
        top_minus=top_minus,
        top_plus=top_plus,
    )


def build_curved_rib_intent(
    source_path: SurfaceRibPath,
    rib_width: object,
    rib_height: object,
    reference_side: object,
) -> CurvedRibIntent:

    if not isinstance(source_path, SurfaceRibPath):
        raise TypeError(
            "source_path must be a SurfaceRibPath; "
            f"got {type(source_path).__name__}."
        )

    width = _positive_size(rib_width, "rib_width")
    height = _positive_size(rib_height, "rib_height")
    side = _reference_side(reference_side)
    sections = tuple(
        _build_section(frame, width / 2.0, height, side)
        for frame in source_path.samples
    )

    return CurvedRibIntent(
        source_path=source_path,
        rib_width=width,
        rib_height=height,
        reference_side=side,
        sections=sections,
    )
