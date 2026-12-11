"""RhinoCommon realization and sampled validation for V0.4-D curved ribs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import Rhino
import System

from curved_rib_intent import (
    CORE_NUMERICAL_TOLERANCE,
    CurvedRibIntent,
    CurvedRibSectionIntent,
    build_curved_rib_intent,
)
from rhino_surface_adapter import RhinoSurfaceAdapter
from rib_local_frame import build_rib_local_frame
from surface_rib_path import SurfaceRibPath


PATH_REFERENCE_TOLERANCE = 1e-7
FIXED_NATIVE_RELATIVE_TOLERANCE = 1e-12
PATH_FIDELITY_SAMPLE_COUNT = 101
CORRESPONDENCE_PATH_STATION_COUNT = 101
ACTUAL_SECTION_SAMPLE_COUNT = 101
P_SEAM_PLANE_SAMPLE_COUNT = 1001
PROFILE_INCIDENCE_SAMPLE_COUNT = 101
MINIMUM_SECTION_COUNT = 2


class CurvedRibRealizationError(RuntimeError):
    """Explicit D2 failure with a stable category and optional evidence."""

    def __init__(
        self, code: str, message: str, *, evidence: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.evidence = dict(evidence or {})


@dataclass(frozen=True)
class PathFidelityEvidence:
    sample_count_per_curve: int
    realized_to_exact_maximum: float
    exact_to_realized_maximum: float
    sampled_maximum_nearest_distance_deviation: float
    status: str


@dataclass(frozen=True)
class CorrespondenceEvidence:
    status: str
    conclusion: str
    endpoint_profile_residuals: tuple[float, float]
    interior_station_count: int
    interior_records: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class CurvedRibRealization:
    """One accepted Brep plus the evidence required by the D2 gate."""

    brep: object
    exact_path: object
    profiles: tuple[object, ...]
    p_locus: object
    operation_tolerance: float
    path_evidence: Mapping[str, Any]
    profile_maximum_residuals: tuple[float, ...]
    path_fidelity: PathFidelityEvidence
    correspondence: CorrespondenceEvidence
    diagnostics: Mapping[str, Any]


def _fail(code: str, message: str, **evidence: Any) -> None:
    raise CurvedRibRealizationError(code, message, evidence=evidence)


def _xyz(value: object, name: str) -> tuple[float, float, float]:
    try:
        result = (
            float(getattr(value, "X")),
            float(getattr(value, "Y")),
            float(getattr(value, "Z")),
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise CurvedRibRealizationError(
            "INVALID_RHINO_COORDINATE", f"{name} must provide finite X/Y/Z values."
        ) from exc
    if not all(math.isfinite(coordinate) for coordinate in result):
        _fail("INVALID_RHINO_COORDINATE", f"{name} must provide finite X/Y/Z values.")
    return result


def _point3d(point: Sequence[float]) -> object:
    try:
        return Rhino.Geometry.Point3d(*(float(value) for value in point))
    except Exception as exc:
        raise CurvedRibRealizationError(
            "PROFILE_CONSTRUCTION_FAILURE", "Rhino Point3d construction failed."
        ) from exc


def _subtract(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def _scale(vector: Sequence[float], factor: float) -> tuple[float, float, float]:
    return tuple(factor * value for value in vector)  # type: ignore[return-value]


def _length(vector: Sequence[float]) -> float:
    return math.hypot(*vector)


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return _length(_subtract(left, right))


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _unit(vector: Sequence[float], name: str) -> tuple[float, float, float]:
    length = _length(vector)
    if not math.isfinite(length) or length <= CORE_NUMERICAL_TOLERANCE:
        _fail("AMBIGUOUS_ORIENTATION", f"{name} is non-finite or degenerate.")
    return _scale(vector, 1.0 / length)


def _curve_point(curve: object, fraction: float) -> tuple[float, float, float]:
    domain = curve.Domain
    start = float(domain.T0)
    end = float(domain.T1)
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        _fail("INVALID_CURVE_DOMAIN", "Curve domain must be finite and increasing.")
    return _xyz(curve.PointAt(start + fraction * (end - start)), "curve point")


def _sample_curve(curve: object, count: int) -> tuple[tuple[float, float, float], ...]:
    return tuple(_curve_point(curve, index / (count - 1)) for index in range(count))


def _curve_closest(curve: object, point: Sequence[float]) -> tuple[float, float, tuple[float, float, float]]:
    try:
        result = curve.ClosestPoint(_point3d(point))
        success, parameter = result
    except Exception as exc:
        raise CurvedRibRealizationError(
            "CURVE_CLOSEST_POINT_API_BINDING_FAILURE",
            "Curve.ClosestPoint binding failed.",
        ) from exc
    if not bool(success):
        _fail("RHINO_CLOSEST_POINT_FAILURE", "Curve.ClosestPoint reported failure.")
    closest = _xyz(curve.PointAt(parameter), "closest curve point")
    return _distance(point, closest), float(parameter), closest


def _brep_closest_distance(brep: object, point: Sequence[float]) -> float:
    try:
        closest = brep.ClosestPoint(_point3d(point))
    except Exception as exc:
        raise CurvedRibRealizationError(
            "BREP_CLOSEST_POINT_API_BINDING_FAILURE",
            "Brep.ClosestPoint binding failed.",
        ) from exc
    if closest is None or not all(hasattr(closest, axis) for axis in "XYZ"):
        _fail(
            "BREP_CLOSEST_POINT_API_BINDING_FAILURE",
            "Brep.ClosestPoint returned an unexpected value.",
        )
    if not bool(getattr(closest, "IsValid", False)):
        _fail("RHINO_CLOSEST_POINT_FAILURE", "Brep.ClosestPoint returned an invalid point.")
    return _distance(point, _xyz(closest, "closest Brep point"))


def _curve_to_brep_maximum(curve: object, brep: object, count: int) -> float:
    return max(_brep_closest_distance(brep, point) for point in _sample_curve(curve, count))


def _read_operation_tolerance() -> float:
    try:
        document = Rhino.RhinoDoc.ActiveDoc
        value = float(document.ModelAbsoluteTolerance) if document is not None else math.nan
    except Exception as exc:
        raise CurvedRibRealizationError(
            "OPERATION_TOLERANCE_UNAVAILABLE",
            "RhinoDoc.ActiveDoc.ModelAbsoluteTolerance could not be read.",
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        _fail(
            "OPERATION_TOLERANCE_UNAVAILABLE",
            "Rhino operation tolerance must be positive and finite.",
            operation_tolerance=value,
        )
    return value


def _domain_evidence(surface: object) -> tuple[tuple[float, float], tuple[float, float]]:
    domains = []
    for axis in (0, 1):
        try:
            domain = surface.Domain(axis)
            start, end = float(domain.T0), float(domain.T1)
        except Exception as exc:
            raise CurvedRibRealizationError(
                "SOURCE_SURFACE_FAILURE", f"Surface.Domain({axis}) failed."
            ) from exc
        if not math.isfinite(start) or not math.isfinite(end) or start == end:
            _fail("SOURCE_SURFACE_FAILURE", f"Surface domain {axis} is invalid.")
        domains.append((start, end))
    return domains[0], domains[1]


def _fixed_native_provenance(
    surface: object, intent: CurvedRibIntent, adapter: RhinoSurfaceAdapter
) -> tuple[float, Mapping[str, Any]]:
    path = intent.source_path
    fixed_axis = 1 if path.family == "U" else 0
    domains = _domain_evidence(surface)
    fixed_span = abs(domains[fixed_axis][1] - domains[fixed_axis][0])
    fixed_tolerance = FIXED_NATIVE_RELATIVE_TOLERANCE * max(1.0, fixed_span)
    values: list[float] = []
    remap_residuals: list[tuple[float, float]] = []
    for index, frame in enumerate(path.samples):
        try:
            native_uv = tuple(float(value) for value in frame.native_uv)
            normalized_uv = tuple(float(value) for value in frame.normalized_uv)
        except Exception as exc:
            raise CurvedRibRealizationError(
                "INCONSISTENT_NATIVE_PROVENANCE",
                f"Path sample {index} has malformed UV provenance.",
            ) from exc
        if len(native_uv) != 2 or len(normalized_uv) != 2 or not all(
            math.isfinite(value) for value in (*native_uv, *normalized_uv)
        ):
            _fail(
                "INCONSISTENT_NATIVE_PROVENANCE",
                f"Path sample {index} has non-finite or malformed UV provenance.",
            )
        values.append(native_uv[fixed_axis])
        try:
            remapped = adapter.evaluate_first_order(*normalized_uv).native_uv
        except Exception as exc:
            raise CurvedRibRealizationError(
                "SOURCE_SURFACE_FAILURE",
                f"Source-surface remapping check failed at station {index}.",
            ) from exc
        residual = (abs(float(remapped[0]) - native_uv[0]), abs(float(remapped[1]) - native_uv[1]))
        remap_residuals.append(residual)
        for axis in (0, 1):
            span = abs(domains[axis][1] - domains[axis][0])
            tolerance = FIXED_NATIVE_RELATIVE_TOLERANCE * max(1.0, span)
            if residual[axis] > tolerance:
                _fail(
                    "INCONSISTENT_NATIVE_PROVENANCE",
                    f"Adapter remapping disagrees with preserved native_uv at station {index}.",
                    station_index=index,
                    axis=axis,
                    residual=residual[axis],
                    tolerance=tolerance,
                )
    maximum_deviation = max(abs(value - values[0]) for value in values)
    if maximum_deviation > fixed_tolerance:
        _fail(
            "INCONSISTENT_NATIVE_PROVENANCE",
            "Fixed native coordinates are inconsistent across the source path.",
            maximum_deviation=maximum_deviation,
            tolerance=fixed_tolerance,
        )
    return values[0], {
        "fixed_native_axis": fixed_axis,
        "fixed_native_value": values[0],
        "fixed_native_values": tuple(values),
        "native_domain_span": fixed_span,
        "fixed_native_tolerance": fixed_tolerance,
        "fixed_native_maximum_deviation": maximum_deviation,
        "adapter_remap_residuals": tuple(remap_residuals),
    }


def _extract_exact_oriented_path(
    surface: object, intent: CurvedRibIntent, adapter: RhinoSurfaceAdapter
) -> tuple[object, Mapping[str, Any]]:
    path = intent.source_path
    selector = 0 if path.family == "U" else 1
    fixed_native, provenance = _fixed_native_provenance(surface, intent, adapter)
    try:
        raw_curve = surface.IsoCurve(selector, fixed_native)
    except Exception as exc:
        raise CurvedRibRealizationError(
            "ISOCURVE_EXTRACTION_FAILURE", "Surface.IsoCurve raised."
        ) from exc
    if raw_curve is None or not bool(getattr(raw_curve, "IsValid", False)):
        _fail("ISOCURVE_EXTRACTION_FAILURE", "Surface.IsoCurve returned no valid curve.")

    raw_anchor_residuals: list[float] = []
    raw_tangent_alignments: list[float] = []
    for index, frame in enumerate(path.samples):
        residual, parameter, _ = _curve_closest(raw_curve, frame.point)
        raw_anchor_residuals.append(residual)
        if residual > PATH_REFERENCE_TOLERANCE:
            _fail(
                "SOURCE_PATH_MISMATCH",
                f"Station {index} is not on the exact IsoCurve.",
                residual=residual,
                tolerance=PATH_REFERENCE_TOLERANCE,
            )
        tangent = _unit(
            _xyz(raw_curve.TangentAt(parameter), "raw exact path tangent"),
            "raw exact path tangent",
        )
        raw_tangent_alignments.append(_dot(tangent, frame.tangent))
    all_forward = all(
        alignment > CORE_NUMERICAL_TOLERANCE
        for alignment in raw_tangent_alignments
    )
    all_reverse = all(
        alignment < -CORE_NUMERICAL_TOLERANCE
        for alignment in raw_tangent_alignments
    )
    if all_forward == all_reverse:
        _fail(
            "AMBIGUOUS_PATH_ORIENTATION",
            "Raw IsoCurve tangent signs are near-zero or inconsistent across stations.",
            raw_tangent_alignments=tuple(raw_tangent_alignments),
        )

    try:
        exact_path = raw_curve.DuplicateCurve()
    except Exception as exc:
        raise CurvedRibRealizationError(
            "ISOCURVE_EXTRACTION_FAILURE", "IsoCurve duplication failed."
        ) from exc
    if exact_path is None or not bool(getattr(exact_path, "IsValid", False)):
        _fail("ISOCURVE_EXTRACTION_FAILURE", "IsoCurve duplication returned no valid curve.")
    reversed_private_curve = all_reverse
    if reversed_private_curve:
        try:
            reversed_ok = exact_path.Reverse()
        except Exception as exc:
            raise CurvedRibRealizationError(
                "AMBIGUOUS_PATH_ORIENTATION", "Private IsoCurve reversal raised."
            ) from exc
        if not bool(reversed_ok):
            _fail("AMBIGUOUS_PATH_ORIENTATION", "Private IsoCurve reversal failed.")

    anchor_residuals: list[float] = []
    tangent_alignments: list[float] = []
    for index, frame in enumerate(path.samples):
        residual, parameter, _ = _curve_closest(exact_path, frame.point)
        anchor_residuals.append(residual)
        if residual > PATH_REFERENCE_TOLERANCE:
            _fail(
                "SOURCE_PATH_MISMATCH",
                f"Station {index} is not on the exact IsoCurve.",
                residual=residual,
                tolerance=PATH_REFERENCE_TOLERANCE,
            )
        tangent = _unit(_xyz(exact_path.TangentAt(parameter), "exact path tangent"), "exact path tangent")
        alignment = _dot(tangent, frame.tangent)
        tangent_alignments.append(alignment)
        if not math.isfinite(alignment) or alignment <= CORE_NUMERICAL_TOLERANCE:
            _fail(
                "AMBIGUOUS_PATH_ORIENTATION",
                f"Station {index} exact-path tangent does not agree with Core traversal.",
                tangent_alignment=alignment,
            )
    return exact_path, {
        **provenance,
        "family": path.family,
        "fixed_normalized_parameter": path.fixed_normalized_parameter,
        "isocurve_selector": selector,
        "raw_curve_orientation": "REVERSED" if all_reverse else "FORWARD",
        "private_curve_reversed": reversed_private_curve,
        "maximum_anchor_to_exact_path_residual": max(anchor_residuals),
        "raw_tangent_alignments": tuple(raw_tangent_alignments),
        "minimum_oriented_tangent_alignment": min(tangent_alignments),
    }


def _make_profile(section: CurvedRibSectionIntent) -> object:
    # Starting at P makes the seam explicit without relying on automatic seam matching.
    points = (
        section.anchor_point,
        section.bottom_plus,
        section.top_plus,
        section.top_minus,
        section.bottom_minus,
        section.anchor_point,
    )
    try:
        polyline = Rhino.Geometry.Polyline(len(points))
        for point in points:
            polyline.Add(_point3d(point))
        curve = Rhino.Geometry.PolylineCurve(polyline)
    except Exception as exc:
        raise CurvedRibRealizationError(
            "PROFILE_CONSTRUCTION_FAILURE", "Rhino closed profile construction raised."
        ) from exc
    if curve is None or not bool(getattr(curve, "IsValid", False)) or not bool(
        getattr(curve, "IsClosed", False)
    ):
        _fail("PROFILE_CONSTRUCTION_FAILURE", "Rhino profile is missing, invalid, or open.")
    start_residual = _distance(
        _xyz(curve.PointAtStart, "profile start"), tuple(section.anchor_point)
    )
    if start_residual > CORE_NUMERICAL_TOLERANCE:
        _fail(
            "PROFILE_REPRESENTATION_FAILURE",
            "Rhino profile does not start at semantic P.",
            start_residual=start_residual,
        )
    tangent = _unit(_xyz(curve.TangentAtStart, "profile start tangent"), "profile start tangent")
    alignment = _dot(tangent, section.source_frame.width_axis)
    if alignment <= CORE_NUMERICAL_TOLERANCE:
        _fail(
            "PROFILE_REPRESENTATION_FAILURE",
            "Rhino profile start direction does not follow semantic +W.",
            tangent_width_alignment=alignment,
        )
    for label, point in (
        ("P", section.anchor_point),
        ("BottomMinus", section.bottom_minus),
        ("BottomPlus", section.bottom_plus),
        ("TopMinus", section.top_minus),
        ("TopPlus", section.top_plus),
    ):
        residual, _, _ = _curve_closest(curve, point)
        if residual > CORE_NUMERICAL_TOLERANCE:
            _fail(
                "PROFILE_REPRESENTATION_FAILURE",
                f"Rhino profile does not preserve {label}.",
                residual=residual,
            )
    return curve


def _resolve_enum_member(enum_type: object, expected_name: str) -> object:
    try:
        names = tuple(str(name) for name in System.Enum.GetNames(enum_type))
        values = tuple(int(System.Convert.ToInt64(value)) for value in System.Enum.GetValues(enum_type))
        matches = tuple(name for name in names if name.casefold() == expected_name.casefold())
        if len(matches) != 1:
            _fail(
                "SWEEP_ENUM_BINDING_FAILURE",
                f"Expected one {expected_name!r} member; got {matches!r}.",
                enum_names=names,
                enum_values=values,
            )
        selected = System.Enum.Parse(enum_type, matches[0])
        selected_value = int(System.Convert.ToInt64(selected))
        parsed_name = System.Enum.GetName(enum_type, selected)
    except CurvedRibRealizationError:
        raise
    except Exception as exc:
        raise CurvedRibRealizationError(
            "SWEEP_ENUM_BINDING_FAILURE",
            f"Runtime enum resolution failed for {expected_name!r}.",
        ) from exc
    if selected_value not in values or str(parsed_name) != matches[0]:
        _fail(
            "SWEEP_ENUM_BINDING_FAILURE",
            f"Runtime enum verification failed for {expected_name!r}.",
        )
    return selected


def _curve_array(curves: Sequence[object]) -> object:
    try:
        return System.Array[Rhino.Geometry.Curve](list(curves))
    except Exception as exc:
        raise CurvedRibRealizationError(
            "SWEEP_API_BINDING_FAILURE", "Failed to construct IEnumerable[Curve] input."
        ) from exc


def _create_sweep(
    exact_path: object, profiles: Sequence[object], operation_tolerance: float
) -> tuple[object, ...]:
    frame = _resolve_enum_member(Rhino.Geometry.SweepFrame, "Freeform")
    blend = _resolve_enum_member(Rhino.Geometry.SweepBlend, "Local")
    miter = _resolve_enum_member(Rhino.Geometry.SweepMiter, "None")
    rebuild = _resolve_enum_member(Rhino.Geometry.SweepRebuild, "None")
    try:
        raw_result = Rhino.Geometry.Brep.CreateFromSweep(
            exact_path,
            _curve_array(profiles),
            Rhino.Geometry.Point3d.Unset,
            Rhino.Geometry.Point3d.Unset,
            frame,
            Rhino.Geometry.Vector3d.Unset,
            False,
            blend,
            miter,
            operation_tolerance,
            rebuild,
            0,
            0.0,
        )
    except Exception as exc:
        raise CurvedRibRealizationError(
            "SWEEP_API_BINDING_FAILURE", "Rhino Brep.CreateFromSweep raised."
        ) from exc
    if raw_result is None:
        _fail("SWEEP_CAD_FAILURE", "Rhino Brep.CreateFromSweep returned None.")
    try:
        breps = tuple(raw_result)
    except Exception as exc:
        raise CurvedRibRealizationError(
            "SWEEP_API_BINDING_FAILURE", "Rhino Sweep result binding was not iterable."
        ) from exc
    if not breps:
        _fail("SWEEP_CAD_FAILURE", "Rhino Brep.CreateFromSweep returned an empty result.")
    if any(brep is None for brep in breps):
        _fail("SWEEP_CAD_FAILURE", "Rhino Brep.CreateFromSweep returned a null Brep.")
    if len(breps) != 1:
        _fail(
            "BREP_CARDINALITY_FAILURE",
            "V0.4-D requires exactly one returned Brep.",
            brep_count=len(breps),
        )
    if not isinstance(breps[0], Rhino.Geometry.Brep):
        _fail(
            "INVALID_BREP",
            "Rhino Sweep returned an unexpected geometry type.",
            geometry_type=type(breps[0]).__name__,
        )
    if not bool(getattr(breps[0], "IsValid", False)):
        _fail("INVALID_BREP", "Rhino Sweep returned an invalid Brep.")
    return breps


def _edge_endpoint_score(
    edge: object, first: Sequence[float], last: Sequence[float]
) -> tuple[float, bool]:
    start = _xyz(edge.PointAtStart, "Brep edge start")
    end = _xyz(edge.PointAtEnd, "Brep edge end")
    forward = max(_distance(start, first), _distance(end, last))
    reverse = max(_distance(start, last), _distance(end, first))
    return min(forward, reverse), forward <= reverse


def _identify_p_locus(
    brep: object,
    exact_path: object,
    intent: CurvedRibIntent,
    operation_tolerance: float,
) -> tuple[object, Mapping[str, Any]]:
    first = _xyz(exact_path.PointAtStart, "exact path start")
    last = _xyz(exact_path.PointAtEnd, "exact path end")
    candidates: list[tuple[int, object, float, bool]] = []
    try:
        edges = tuple(brep.Edges)
    except Exception as exc:
        raise CurvedRibRealizationError(
            "P_LOCUS_UNAVAILABLE", "Brep edge collection was unavailable."
        ) from exc
    for index, edge in enumerate(edges):
        score, forward = _edge_endpoint_score(edge, first, last)
        if score <= operation_tolerance:
            candidates.append((index, edge, score, forward))
    if len(candidates) != 1:
        _fail(
            "P_LOCUS_UNAVAILABLE",
            "Exactly one full-length P locus could not be identified.",
            candidate_count=len(candidates),
            candidate_edges=tuple(item[0] for item in candidates),
        )
    edge_index, edge, endpoint_residual, forward = candidates[0]
    try:
        locus = edge.DuplicateCurve()
    except Exception as exc:
        raise CurvedRibRealizationError(
            "P_LOCUS_UNAVAILABLE", "P-locus duplication raised."
        ) from exc
    if locus is None or not bool(getattr(locus, "IsValid", False)):
        _fail("P_LOCUS_UNAVAILABLE", "P-locus duplication returned no valid curve.")
    if not forward:
        try:
            reverse_ok = locus.Reverse()
        except Exception as exc:
            raise CurvedRibRealizationError(
                "P_LOCUS_UNAVAILABLE", "P-locus orientation reversal raised."
            ) from exc
        if not bool(reverse_ok):
            _fail("P_LOCUS_UNAVAILABLE", "P-locus orientation reversal failed.")
    station_residuals = tuple(
        _curve_closest(locus, section.anchor_point)[0] for section in intent.sections
    )
    if max(station_residuals) > operation_tolerance:
        _fail(
            "P_LOCUS_UNAVAILABLE",
            "The identified P locus does not contain every explicit station P.",
            maximum_station_residual=max(station_residuals),
        )
    return locus, {
        "edge_index": edge_index,
        "candidate_count": len(candidates),
        "endpoint_residual": endpoint_residual,
        "private_curve_reversed": not forward,
        "maximum_explicit_station_residual": max(station_residuals),
    }


def _sampled_bidirectional_deviation(
    realized: object, exact: object, sample_count: int = PATH_FIDELITY_SAMPLE_COUNT
) -> PathFidelityEvidence:
    realized_to_exact = max(
        _curve_closest(exact, point)[0] for point in _sample_curve(realized, sample_count)
    )
    exact_to_realized = max(
        _curve_closest(realized, point)[0] for point in _sample_curve(exact, sample_count)
    )
    maximum = max(realized_to_exact, exact_to_realized)
    return PathFidelityEvidence(
        sample_count_per_curve=sample_count,
        realized_to_exact_maximum=realized_to_exact,
        exact_to_realized_maximum=exact_to_realized,
        sampled_maximum_nearest_distance_deviation=maximum,
        status="MEASURED",
    )


def _build_validation_intent(surface: object, intent: CurvedRibIntent) -> CurvedRibIntent:
    adapter = RhinoSurfaceAdapter(surface)
    family = intent.source_path.family
    fixed = float(intent.source_path.fixed_normalized_parameter)
    frames = []
    for index in range(CORRESPONDENCE_PATH_STATION_COUNT):
        fraction = index / (CORRESPONDENCE_PATH_STATION_COUNT - 1)
        u, v = (fraction, fixed) if family == "U" else (fixed, fraction)
        frame = build_rib_local_frame(adapter.evaluate_first_order(u, v), family)
        frames.append(frame)
    validation_path = SurfaceRibPath(family, fixed, tuple(frames))
    return build_curved_rib_intent(
        validation_path,
        intent.rib_width,
        intent.rib_height,
        intent.reference_side,
    )


def _signed_plane_offset(
    point: Sequence[float], origin: Sequence[float], normal: Sequence[float]
) -> float:
    return _dot(_subtract(point, origin), normal)


def _count_sampled_plane_crossings(
    curve: object,
    origin: Sequence[float],
    normal: Sequence[float],
    tolerance: float,
) -> tuple[int, float]:
    offsets = tuple(
        _signed_plane_offset(point, origin, normal)
        for point in _sample_curve(curve, P_SEAM_PLANE_SAMPLE_COUNT)
    )
    signs = tuple(0 if abs(value) <= tolerance else (1 if value > 0.0 else -1) for value in offsets)
    event_count = 0
    index = 0
    while index < len(signs):
        if signs[index] == 0:
            event_count += 1
            while index < len(signs) and signs[index] == 0:
                index += 1
            continue
        if index + 1 < len(signs) and signs[index] * signs[index + 1] < 0:
            event_count += 1
        index += 1
    return event_count, min(abs(value) for value in offsets)


def _sample_closed_curve_from_anchor(
    curve: object, anchor_parameter: float, reverse: bool
) -> tuple[tuple[float, float, float], ...]:
    domain = curve.Domain
    start, end = float(domain.T0), float(domain.T1)
    span = end - start
    if not math.isfinite(span) or span <= 0.0:
        _fail("CORRESPONDENCE_INSUFFICIENT", "Realized section has an invalid domain.")
    direction = -1.0 if reverse else 1.0
    points = []
    for index in range(ACTUAL_SECTION_SAMPLE_COUNT):
        if index == ACTUAL_SECTION_SAMPLE_COUNT - 1:
            parameter = float(anchor_parameter)
        else:
            parameter = float(anchor_parameter) + direction * (
                index / (ACTUAL_SECTION_SAMPLE_COUNT - 1)
            ) * span
            while parameter < start:
                parameter += span
            while parameter > end:
                parameter -= span
        points.append(_xyz(curve.PointAt(parameter), "actual section sample"))
    return tuple(points)


def _insufficient_record(index: int, reason: str, **evidence: Any) -> Mapping[str, Any]:
    return {"station_index": index, "status": "INSUFFICIENT", "reason": reason, **evidence}


def _interior_correspondence_record_impl(
    brep: object,
    p_locus: object,
    section: CurvedRibSectionIntent,
    station_index: int,
    operation_tolerance: float,
) -> Mapping[str, Any]:
    origin = tuple(section.anchor_point)
    tangent = tuple(section.source_frame.tangent)
    width_axis = tuple(section.source_frame.width_axis)
    growth_axis = tuple(section.growth_direction)
    try:
        plane = Rhino.Geometry.Plane(_point3d(origin), Rhino.Geometry.Vector3d(*tangent))
    except Exception as exc:
        raise CurvedRibRealizationError(
            "PLANE_CONSTRUCTOR_API_BINDING_FAILURE",
            "Rhino section Plane construction raised.",
        ) from exc
    if not bool(getattr(plane, "IsValid", False)):
        return _insufficient_record(station_index, "INVALID_SECTION_PLANE")
    try:
        raw_result = Rhino.Geometry.Intersect.Intersection.BrepPlane(
            brep, plane, operation_tolerance
        )
        success, raw_curves, raw_points = tuple(raw_result)
        curves = tuple(raw_curves) if raw_curves is not None else ()
        points = tuple(raw_points) if raw_points is not None else ()
    except Exception as exc:
        raise CurvedRibRealizationError(
            "CORRESPONDENCE_API_BINDING_FAILURE",
            "Intersection.BrepPlane binding failed.",
        ) from exc
    extraction = {
        "intersection_success": bool(success),
        "returned_curve_count": len(curves),
        "returned_point_count": len(points),
    }
    if not bool(success):
        return _insufficient_record(station_index, "BREP_PLANE_REPORTED_FAILURE", **extraction)
    if len(curves) != 1:
        return _insufficient_record(station_index, "REALIZED_SECTION_COUNT_NOT_UNIQUE", **extraction)
    if points:
        return _insufficient_record(station_index, "POINT_OR_TANGENCY_EVENTS_PRESENT", **extraction)
    realized_section = curves[0]
    if realized_section is None:
        return _insufficient_record(station_index, "REALIZED_SECTION_IS_NULL", **extraction)
    if not bool(getattr(realized_section, "IsValid", False)):
        return _insufficient_record(station_index, "REALIZED_SECTION_IS_INVALID", **extraction)
    if not bool(getattr(realized_section, "IsClosed", False)):
        return _insufficient_record(station_index, "REALIZED_SECTION_IS_OPEN", **extraction)

    seam_distance, seam_parameter, seam_anchor = _curve_closest(p_locus, origin)
    seam_plane_residual = abs(_signed_plane_offset(seam_anchor, origin, tangent))
    section_anchor_residual, section_parameter, _ = _curve_closest(realized_section, seam_anchor)
    crossing_count, crossing_minimum = _count_sampled_plane_crossings(
        p_locus, origin, tangent, operation_tolerance
    )
    anchor_evidence = {
        "seam_distance_to_nominal_p": seam_distance,
        "seam_anchor_plane_residual": seam_plane_residual,
        "section_curve_to_seam_anchor_residual": section_anchor_residual,
        "sampled_seam_plane_crossing_count": crossing_count,
        "sampled_seam_plane_minimum_absolute_offset": crossing_minimum,
    }
    if (
        seam_distance > operation_tolerance
        or seam_plane_residual > operation_tolerance
        or section_anchor_residual > operation_tolerance
        or crossing_count != 1
    ):
        return _insufficient_record(
            station_index, "P_ANCHOR_NOT_UNIQUE_OR_IDENTIFIABLE", **extraction, **anchor_evidence
        )
    try:
        native_tangent = _unit(
            _xyz(realized_section.TangentAt(section_parameter), "section tangent at P"),
            "section tangent at P",
        )
    except CurvedRibRealizationError:
        return _insufficient_record(
            station_index, "REALIZED_SECTION_TANGENT_AT_P_IS_DEGENERATE", **extraction, **anchor_evidence
        )
    native_width_alignment = _dot(native_tangent, width_axis)
    if abs(native_width_alignment) <= CORE_NUMERICAL_TOLERANCE:
        return _insufficient_record(
            station_index,
            "P_ANCHOR_DIRECTION_IS_AMBIGUOUS",
            **extraction,
            **anchor_evidence,
            native_p_tangent_width_alignment=native_width_alignment,
        )
    reverse = native_width_alignment < 0.0
    semantic_tangent = _scale(native_tangent, -1.0) if reverse else native_tangent
    semantic_width_alignment = _dot(semantic_tangent, width_axis)
    semantic_growth_alignment = _dot(semantic_tangent, growth_axis)
    section_points = _sample_closed_curve_from_anchor(realized_section, section_parameter, reverse)
    projected = tuple(
        (
            _dot(_subtract(point, seam_anchor), width_axis),
            _dot(_subtract(point, seam_anchor), growth_axis),
            abs(_signed_plane_offset(point, origin, tangent)),
        )
        for point in section_points
    )
    width_coordinates = tuple(item[0] for item in projected)
    growth_coordinates = tuple(item[1] for item in projected)
    maximum_plane_residual = max(item[2] for item in projected)
    minimum_width, maximum_width = min(width_coordinates), max(width_coordinates)
    minimum_growth, maximum_growth = min(growth_coordinates), max(growth_coordinates)
    width_span = maximum_width - minimum_width
    growth_span = maximum_growth - minimum_growth
    signed_area_twice = sum(
        left[0] * right[1] - right[0] * left[1]
        for left, right in zip(projected, projected[1:])
    )
    geometry_evidence = {
        "actual_section_sample_count": len(section_points),
        "maximum_section_plane_residual": maximum_plane_residual,
        "minimum_width_coordinate": minimum_width,
        "maximum_width_coordinate": maximum_width,
        "minimum_growth_coordinate": minimum_growth,
        "maximum_growth_coordinate": maximum_growth,
        "realized_width_span": width_span,
        "realized_growth_span": growth_span,
        "signed_projected_area_twice": signed_area_twice,
        "semantic_p_tangent_width_alignment": semantic_width_alignment,
        "semantic_p_tangent_growth_alignment": semantic_growth_alignment,
    }
    if (
        maximum_plane_residual > operation_tolerance
        or width_span <= operation_tolerance
        or growth_span <= operation_tolerance
        or abs(signed_area_twice) <= operation_tolerance * operation_tolerance
    ):
        return _insufficient_record(
            station_index,
            "REALIZED_SECTION_IS_DEGENERATE_OR_NOT_STABLY_PLANAR",
            **extraction,
            **anchor_evidence,
            **geometry_evidence,
        )
    checks = {
        "width_side_orientation_preserved": (
            minimum_width < -operation_tolerance
            and maximum_width > operation_tolerance
            and semantic_width_alignment > abs(semantic_growth_alignment)
        ),
        "growth_side_orientation_preserved": (
            maximum_growth > operation_tolerance and maximum_growth > abs(minimum_growth)
        ),
        "cyclic_orientation_preserved": signed_area_twice > 0.0,
    }
    passed = all(checks.values())
    return {
        "station_index": station_index,
        "normalized_path_fraction": station_index / (CORRESPONDENCE_PATH_STATION_COUNT - 1),
        "status": "PASS" if passed else "FAIL",
        **extraction,
        **anchor_evidence,
        **geometry_evidence,
        "orientation_checks": checks,
    }


def _interior_correspondence_record(
    brep: object,
    p_locus: object,
    section: CurvedRibSectionIntent,
    station_index: int,
    operation_tolerance: float,
) -> Mapping[str, Any]:
    """Convert any interior extraction/analysis ambiguity to INSUFFICIENT."""

    try:
        return _interior_correspondence_record_impl(
            brep, p_locus, section, station_index, operation_tolerance
        )
    except CurvedRibRealizationError as exc:
        if exc.code in {
            "RHINO_CLOSEST_POINT_FAILURE",
            "AMBIGUOUS_ORIENTATION",
            "INVALID_CURVE_DOMAIN",
            "CORRESPONDENCE_INSUFFICIENT",
        }:
            return _insufficient_record(
                station_index,
                "RHINO_INTERIOR_SECTION_ANALYSIS_WAS_AMBIGUOUS",
                failure_code=exc.code,
                failure_message=str(exc),
            )
        raise CurvedRibRealizationError(
            "CORRESPONDENCE_API_BINDING_FAILURE",
            "Rhino interior section analysis could not execute reliably.",
        ) from exc
    except Exception as exc:
        raise CurvedRibRealizationError(
            "CORRESPONDENCE_API_BINDING_FAILURE",
            "Rhino interior section analysis raised unexpectedly.",
        ) from exc


def _classify_correspondence(
    endpoint_profile_residuals: Sequence[float],
    interior_statuses: Sequence[str],
    operation_tolerance: float,
) -> tuple[str, str]:
    if len(endpoint_profile_residuals) != 2 or any(
        residual > operation_tolerance for residual in endpoint_profile_residuals
    ):
        return "FAIL", "ENDPOINT_PROFILE_INCIDENCE_FAILED"
    if len(interior_statuses) != 99 or "INSUFFICIENT" in interior_statuses:
        return "INSUFFICIENT", "INTERIOR_CORRESPONDENCE_WAS_AMBIGUOUS"
    if any(status != "PASS" for status in interior_statuses):
        return "FAIL", "SAMPLED_ACTUAL_OUTPUT_FLIP_OR_INVERSION_OBSERVED"
    return "PASS", "no sampled actual-output flip/inversion observed"


def _sampled_correspondence(
    brep: object,
    p_locus: object,
    profiles: Sequence[object],
    validation_intent: CurvedRibIntent,
    operation_tolerance: float,
) -> CorrespondenceEvidence:
    try:
        endpoint_residuals = (
            _curve_to_brep_maximum(profiles[0], brep, PROFILE_INCIDENCE_SAMPLE_COUNT),
            _curve_to_brep_maximum(profiles[-1], brep, PROFILE_INCIDENCE_SAMPLE_COUNT),
        )
    except Exception as exc:
        raise CurvedRibRealizationError(
            "CORRESPONDENCE_API_BINDING_FAILURE",
            "Endpoint input-profile incidence could not be established.",
        ) from exc
    records = tuple(
        _interior_correspondence_record(
            brep,
            p_locus,
            validation_intent.sections[index],
            index,
            operation_tolerance,
        )
        for index in range(1, CORRESPONDENCE_PATH_STATION_COUNT - 1)
    )
    status, conclusion = _classify_correspondence(
        endpoint_residuals,
        tuple(str(record["status"]) for record in records),
        operation_tolerance,
    )
    return CorrespondenceEvidence(
        status=status,
        conclusion=conclusion,
        endpoint_profile_residuals=endpoint_residuals,
        interior_station_count=len(records),
        interior_records=records,
    )


def _diagnostics(brep: object) -> Mapping[str, Any]:
    try:
        bounding_box = brep.GetBoundingBox(True)
    except Exception as exc:
        raise CurvedRibRealizationError(
            "INVALID_BREP", "Brep bounding-box inspection raised."
        ) from exc
    bounding_box_valid = bool(
        bounding_box is not None and getattr(bounding_box, "IsValid", False)
    )
    return {
        "brep_count": 1,
        "brep_valid": bool(brep.IsValid),
        "is_solid_diagnostic": bool(brep.IsSolid),
        "bounding_box_valid": bounding_box_valid,
        "bounding_box_min": _xyz(bounding_box.Min, "bounding box minimum") if bounding_box_valid else None,
        "bounding_box_max": _xyz(bounding_box.Max, "bounding box maximum") if bounding_box_valid else None,
    }


class RhinoCurvedRibBackend:
    """Realize one frozen D1 intent by the frozen V0.4-D Sweep route."""

    def realize(self, source_surface: object, intent: CurvedRibIntent) -> CurvedRibRealization:
        if not isinstance(intent, CurvedRibIntent):
            raise TypeError(
                "intent must be a CurvedRibIntent; "
                f"got {type(intent).__name__}."
            )
        if len(intent.sections) < MINIMUM_SECTION_COUNT:
            _fail(
                "INSUFFICIENT_SECTION_COUNT",
                f"D2 requires at least {MINIMUM_SECTION_COUNT} explicit sections.",
                section_count=len(intent.sections),
            )
        if len(intent.sections) != len(intent.source_path.samples) or any(
            section.source_frame is not frame
            for section, frame in zip(intent.sections, intent.source_path.samples)
        ):
            _fail(
                "D1_CORRESPONDENCE_FAILURE",
                "D1 sections do not preserve source-path identity and order.",
            )

        operation_tolerance = _read_operation_tolerance()
        try:
            adapter = RhinoSurfaceAdapter(source_surface)
        except Exception as exc:
            raise CurvedRibRealizationError(
                "SOURCE_SURFACE_FAILURE", "Source surface is not a valid Rhino surface boundary."
            ) from exc
        exact_path, path_evidence = _extract_exact_oriented_path(
            source_surface, intent, adapter
        )
        profiles = tuple(_make_profile(section) for section in intent.sections)
        brep = _create_sweep(exact_path, profiles, operation_tolerance)[0]

        profile_residuals = tuple(
            _curve_to_brep_maximum(profile, brep, PROFILE_INCIDENCE_SAMPLE_COUNT)
            for profile in profiles
        )
        if max(profile_residuals) > operation_tolerance:
            _fail(
                "PROFILE_INCIDENCE_FAILURE",
                "At least one explicit input profile is not preserved on the output Brep.",
                maximum_residual=max(profile_residuals),
                operation_tolerance=operation_tolerance,
            )

        p_locus, p_locus_evidence = _identify_p_locus(
            brep, exact_path, intent, operation_tolerance
        )
        fidelity = _sampled_bidirectional_deviation(p_locus, exact_path)
        fidelity = PathFidelityEvidence(
            sample_count_per_curve=fidelity.sample_count_per_curve,
            realized_to_exact_maximum=fidelity.realized_to_exact_maximum,
            exact_to_realized_maximum=fidelity.exact_to_realized_maximum,
            sampled_maximum_nearest_distance_deviation=(
                fidelity.sampled_maximum_nearest_distance_deviation
            ),
            status=(
                "PASS"
                if fidelity.sampled_maximum_nearest_distance_deviation
                <= operation_tolerance
                else "FAIL"
            ),
        )
        if fidelity.status != "PASS":
            _fail(
                "PATH_FIDELITY_FAILURE",
                "The sampled bidirectional P-locus fidelity gate failed.",
                path_fidelity=fidelity,
            )

        try:
            validation_intent = _build_validation_intent(source_surface, intent)
        except Exception as exc:
            raise CurvedRibRealizationError(
                "SOURCE_SURFACE_FAILURE",
                "The 101 deterministic validation stations could not be evaluated.",
            ) from exc
        validation_anchor_residuals = tuple(
            _curve_closest(exact_path, section.anchor_point)[0]
            for section in validation_intent.sections
        )
        if max(validation_anchor_residuals) > PATH_REFERENCE_TOLERANCE:
            _fail(
                "SOURCE_PATH_MISMATCH",
                "A deterministic validation station is not on the exact IsoCurve.",
                maximum_validation_anchor_residual=max(validation_anchor_residuals),
                tolerance=PATH_REFERENCE_TOLERANCE,
            )
        correspondence = _sampled_correspondence(
            brep, p_locus, profiles, validation_intent, operation_tolerance
        )
        if correspondence.status != "PASS":
            _fail(
                f"CORRESPONDENCE_{correspondence.status}",
                "The sampled actual-output correspondence gate did not pass.",
                correspondence=correspondence,
            )

        return CurvedRibRealization(
            brep=brep,
            exact_path=exact_path,
            profiles=profiles,
            p_locus=p_locus,
            operation_tolerance=operation_tolerance,
            path_evidence={**path_evidence, "p_locus": p_locus_evidence},
            profile_maximum_residuals=profile_residuals,
            path_fidelity=fidelity,
            correspondence=correspondence,
            diagnostics=_diagnostics(brep),
        )
