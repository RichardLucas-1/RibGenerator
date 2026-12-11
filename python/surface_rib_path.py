"""Rhino-independent U/V isoparametric rib paths and ordered frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

from rib import RibFamily
from rib_local_frame import RibLocalFrameSample, build_rib_local_frame


# Normalized parameter comparisons are dimensionless. This tolerance only
# validates membership on a nominal path; it never moves or rewrites samples.
_PARAMETER_ALIGNMENT_TOLERANCE = 1e-12


def _normalized_parameter(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number within [0, 1]; got {value!r}.")
    return float(value)


def _normalized_uv(sample: RibLocalFrameSample, index: int) -> tuple[float, float]:
    value = sample.normalized_uv
    try:
        coordinate_count = len(value)
    except TypeError as exc:
        raise ValueError(
            f"samples[{index}].normalized_uv must contain two normalized parameters."
        ) from exc
    if coordinate_count != 2:
        raise ValueError(
            f"samples[{index}].normalized_uv must contain two normalized parameters."
        )
    try:
        raw_u, raw_v = value[0], value[1]
    except (TypeError, IndexError) as exc:
        raise ValueError(
            f"samples[{index}].normalized_uv must contain two normalized parameters."
        ) from exc
    u = _normalized_parameter(raw_u, f"samples[{index}] normalized U")
    v = _normalized_parameter(raw_v, f"samples[{index}] normalized V")
    return u, v


@dataclass(frozen=True, eq=False)
class SurfaceRibPath:
    """One source-surface-local nominal path with an ordered frame realization.

    Equality and hashing are deliberately not given global semantic meaning:
    source-surface context is external, and sample density is not path identity.
    """

    family: RibFamily
    fixed_normalized_parameter: float
    samples: tuple[RibLocalFrameSample, ...]

    __hash__ = None

    def __post_init__(self) -> None:
        if self.family not in ("U", "V"):
            raise ValueError(f"family must be 'U' or 'V'; got {self.family!r}.")
        fixed = _normalized_parameter(
            self.fixed_normalized_parameter, "fixed_normalized_parameter"
        )
        if not isinstance(self.samples, tuple):
            raise ValueError("samples must be an immutable tuple of RibLocalFrameSample values.")

        previous_varying: float | None = None
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, RibLocalFrameSample):
                raise TypeError(
                    f"samples[{index}] must be a RibLocalFrameSample; "
                    f"got {type(sample).__name__}."
                )
            if sample.family != self.family:
                raise ValueError(
                    f"samples[{index}] family {sample.family!r} does not match "
                    f"path family {self.family!r}."
                )

            u, v = _normalized_uv(sample, index)
            sample_fixed, varying = (v, u) if self.family == "U" else (u, v)
            if abs(sample_fixed - fixed) > _PARAMETER_ALIGNMENT_TOLERANCE:
                fixed_axis = "V" if self.family == "U" else "U"
                raise ValueError(
                    f"samples[{index}] normalized {fixed_axis}={sample_fixed!r} "
                    f"does not lie on fixed parameter {fixed!r}."
                )
            if previous_varying is not None and varying <= previous_varying:
                varying_axis = "U" if self.family == "U" else "V"
                raise ValueError(
                    f"samples must have strictly increasing normalized {varying_axis}; "
                    f"samples[{index}]={varying!r} follows {previous_varying!r}."
                )
            previous_varying = varying


def _require_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}.")
    return value


def _validate_path_collection(
    paths: tuple[SurfaceRibPath, ...], family: RibFamily
) -> None:
    """Validate family ownership and strict fixed-parameter placement order."""

    previous_fixed: float | None = None
    for index, path in enumerate(paths):
        if not isinstance(path, SurfaceRibPath):
            raise TypeError(
                f"{family}_paths[{index}] must be a SurfaceRibPath; "
                f"got {type(path).__name__}."
            )
        if path.family != family:
            raise ValueError(
                f"{family}_paths[{index}] has family {path.family!r}; expected {family!r}."
            )
        fixed = float(path.fixed_normalized_parameter)
        if previous_fixed is not None and fixed <= previous_fixed:
            raise ValueError(
                f"{family}_paths must have strictly increasing fixed normalized "
                f"parameters; index {index}={fixed!r} follows {previous_fixed!r}."
            )
        previous_fixed = fixed


def build_surface_rib_paths(
    surface: Any, u_count: int, v_count: int
) -> tuple[tuple[SurfaceRibPath, ...], tuple[SurfaceRibPath, ...]]:
    """Build V0.3-compatible ordered U/V frame paths on a normalized lattice."""

    if surface is None:
        raise ValueError("surface must not be None.")
    rib_u_count = _require_count("u_count", u_count)
    rib_v_count = _require_count("v_count", v_count)
    evaluate_first_order = getattr(surface, "evaluate_first_order", None)
    if not callable(evaluate_first_order):
        raise ValueError(
            "surface must provide a callable evaluate_first_order(u, v) method."
        )

    u_coordinates = tuple(index / rib_u_count for index in range(rib_u_count + 1))
    v_coordinates = tuple(index / rib_v_count for index in range(rib_v_count + 1))
    u_frames: list[list[RibLocalFrameSample]] = [
        [] for _ in range(rib_v_count + 1)
    ]
    v_frames: list[list[RibLocalFrameSample]] = [
        [] for _ in range(rib_u_count + 1)
    ]

    # Evaluate each UV site once, then create both required family occurrences.
    # Any upstream failure aborts immediately and no partial result is returned.
    for u_index, u in enumerate(u_coordinates):
        for v_index, v in enumerate(v_coordinates):
            sample = evaluate_first_order(u, v)
            u_frames[v_index].append(build_rib_local_frame(sample, "U"))
            v_frames[u_index].append(build_rib_local_frame(sample, "V"))

    u_paths = tuple(
        SurfaceRibPath("U", fixed_v, tuple(u_frames[v_index]))
        for v_index, fixed_v in enumerate(v_coordinates)
    )
    v_paths = tuple(
        SurfaceRibPath("V", fixed_u, tuple(v_frames[u_index]))
        for u_index, fixed_u in enumerate(u_coordinates)
    )
    _validate_path_collection(u_paths, "U")
    _validate_path_collection(v_paths, "V")

    if len(u_paths) != rib_v_count + 1 or any(
        len(path.samples) != rib_u_count + 1 for path in u_paths
    ):
        raise RuntimeError("internal U-path compatibility-lattice invariant failed.")
    if len(v_paths) != rib_u_count + 1 or any(
        len(path.samples) != rib_v_count + 1 for path in v_paths
    ):
        raise RuntimeError("internal V-path compatibility-lattice invariant failed.")
    return u_paths, v_paths
