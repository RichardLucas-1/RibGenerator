"""V0.4-F S0 standalone-Rib and monolithic Rib-Host production backend."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Mapping, Sequence

import Rhino

from curved_rib_intent import CORE_NUMERICAL_TOLERANCE, CurvedRibIntent
from rib_semantic_identity import RibSemanticIdentity


INTERFACE_TOLERANCE = 1e-9
MINIMUM_SECTION_COUNT = 2
FOOTPRINT_LONGITUDINAL_DIVISIONS = 20
FOOTPRINT_WIDTH_DIVISIONS = 8
LOCAL_SIDE_PROBE_OFFSET = 10.0 * INTERFACE_TOLERANCE
STANDALONE_REPRESENTATION = "V0.4-F_STANDALONE_CLOSED_RIB"
MONOLITHIC_REPRESENTATION = "V0.4-F_MONOLITHIC_RIB_HOST"

UPSTREAM_CONTRACT_FAILURE = "UPSTREAM_CONTRACT_FAILURE"
UNSUPPORTED_STAGE_DOMAIN = "UNSUPPORTED_STAGE_DOMAIN"
RHINO_BINDING_FAILURE = "RHINO_BINDING_FAILURE"
RHINO_OPERATION_FAILURE = "RHINO_OPERATION_FAILURE"
ACCEPTANCE_GATE_FAILURE = "ACCEPTANCE_GATE_FAILURE"

STANDALONE_GATES = (
    "CARDINALITY",
    "VALIDITY",
    "SOLIDITY",
    "NAKED_BOUNDARY",
    "PATH_CORRESPONDENCE",
    "WIDTH_CORRESPONDENCE",
    "HEIGHT_CORRESPONDENCE",
    "REFERENCE_SIDE",
    "SECTION_PLACEMENT",
    "BOUNDING_BOX",
)

MONOLITHIC_GATES = (
    "CARDINALITY",
    "VALIDITY",
    "SOLIDITY",
    "NAKED_BOUNDARY",
    "CONNECTED_COMPONENT",
    "RIB_PRESERVATION",
    "HOST_PRESERVATION",
    "RIB_INTERIOR_PROBE",
    "HOST_INTERIOR_PROBE",
    "VOLUME_CORRESPONDENCE",
    "BOUNDING_BOX",
    "EXACT_INTERFACE",
)


class RibHostRealizationError(RuntimeError):
    """Stable V0.4-F production failure with category, code, and evidence."""

    def __init__(
        self,
        category: str,
        code: str,
        message: str,
        *,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{category}/{code}: {message}")
        self.category = category
        self.code = code
        self.evidence = dict(evidence or {})


@dataclass(frozen=True)
class StandaloneRibRealization:
    brep: object
    representation_kind: str
    identity: RibSemanticIdentity
    source_path: object
    reference_side: int
    operation_tolerance: float
    acceptance_summary: Mapping[str, Any]


@dataclass(frozen=True)
class MonolithicRibHostRealization:
    brep: object
    representation_kind: str
    identity: RibSemanticIdentity
    source_path: object
    reference_side: int
    operation_tolerance: float
    interface_evidence: Mapping[str, Any]
    standalone_acceptance_summary: Mapping[str, Any]
    monolithic_acceptance_summary: Mapping[str, Any]


def _fail(
    category: str, code: str, message: str, **evidence: Any
) -> None:
    raise RibHostRealizationError(
        category, code, message, evidence=evidence
    )


def _finite_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_SEMANTIC_VALUE", f"{name} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_SEMANTIC_VALUE", f"{name} must be finite.")
    return result


def _xyz(value: object, name: str) -> tuple[float, float, float]:
    try:
        if all(hasattr(value, axis) for axis in "XYZ"):
            result = tuple(float(getattr(value, axis)) for axis in "XYZ")
        else:
            if len(value) != 3:  # type: ignore[arg-type]
                raise ValueError
            result = tuple(float(item) for item in value)  # type: ignore[union-attr]
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise RibHostRealizationError(
            UPSTREAM_CONTRACT_FAILURE,
            "INVALID_SEMANTIC_COORDINATE",
            f"{name} must contain three finite coordinates.",
        ) from exc
    if not all(math.isfinite(item) for item in result):
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "INVALID_SEMANTIC_COORDINATE",
            f"{name} must contain three finite coordinates.",
        )
    return result  # type: ignore[return-value]


def _point3d(point: Sequence[float]) -> object:
    try:
        return Rhino.Geometry.Point3d(*(float(value) for value in point))
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "POINT3D_BINDING_FAILURE",
            "Rhino Point3d construction failed.",
        ) from exc


def _add(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return tuple(float(a) + float(b) for a, b in zip(left, right))  # type: ignore[return-value]


def _subtract(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return tuple(float(a) - float(b) for a, b in zip(left, right))  # type: ignore[return-value]


def _scale(vector: Sequence[float], factor: float) -> tuple[float, float, float]:
    return tuple(float(value) * factor for value in vector)  # type: ignore[return-value]


def _midpoint(left: Sequence[float], right: Sequence[float]) -> tuple[float, float, float]:
    return _scale(_add(left, right), 0.5)


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.dist(tuple(float(item) for item in left), tuple(float(item) for item in right))


def _semantic_points(intent: CurvedRibIntent) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        _xyz(point, "semantic section point")
        for section in intent.sections
        for point in section.ordered_corners
    )


def _point_bounds(
    points: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if not points:
        _fail(UPSTREAM_CONTRACT_FAILURE, "EMPTY_SEMANTIC_GEOMETRY", "No semantic points were supplied.")
    return (
        tuple(min(float(point[index]) for point in points) for index in range(3)),
        tuple(max(float(point[index]) for point in points) for index in range(3)),
    )  # type: ignore[return-value]


def _bbox(geometry: object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    try:
        bounds = geometry.GetBoundingBox(True)
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "BOUNDING_BOX_QUERY_FAILURE",
            "Brep.GetBoundingBox(True) failed.",
        ) from exc
    if bounds is None or not hasattr(bounds, "IsValid"):
        _fail(RHINO_BINDING_FAILURE, "BOUNDING_BOX_BINDING_FAILURE", "GetBoundingBox returned an unexpected binding.")
    if not bool(bounds.IsValid):
        _fail(ACCEPTANCE_GATE_FAILURE, "INVALID_BOUNDING_BOX", "Brep bounding box is invalid.")
    return _xyz(bounds.Min, "bounding box minimum"), _xyz(bounds.Max, "bounding box maximum")


def _bbox_agrees(
    actual: tuple[Sequence[float], Sequence[float]],
    expected: tuple[Sequence[float], Sequence[float]],
    tolerance: float,
) -> tuple[bool, float]:
    deviation = max(
        abs(float(a) - float(e))
        for actual_corner, expected_corner in zip(actual, expected)
        for a, e in zip(actual_corner, expected_corner)
    )
    return deviation <= tolerance, deviation


def _projected_bounds(
    bounds: tuple[Sequence[float], Sequence[float]], axis: Sequence[float]
) -> tuple[float, float, float]:
    corners = tuple(
        (x, y, z)
        for x in (bounds[0][0], bounds[1][0])
        for y in (bounds[0][1], bounds[1][1])
        for z in (bounds[0][2], bounds[1][2])
    )
    values = tuple(_dot(corner, axis) for corner in corners)
    return min(values), max(values), max(values) - min(values)


def _brep_closest_point(brep: object, point: Sequence[float]) -> tuple[float, float, float]:
    try:
        closest = brep.ClosestPoint(_point3d(point))
    except RibHostRealizationError:
        raise
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "BREP_CLOSEST_POINT_BINDING_FAILURE",
            "Brep.ClosestPoint failed.",
        ) from exc
    if closest is None or not all(hasattr(closest, axis) for axis in "XYZ"):
        _fail(RHINO_BINDING_FAILURE, "BREP_CLOSEST_POINT_BINDING_FAILURE", "Brep.ClosestPoint returned an unexpected binding.")
    if not bool(getattr(closest, "IsValid", False)):
        _fail(RHINO_OPERATION_FAILURE, "BREP_CLOSEST_POINT_FAILURE", "Brep.ClosestPoint returned an invalid point.")
    return _xyz(closest, "closest Brep point")


def _brep_distance(brep: object, point: Sequence[float]) -> float:
    return _distance(point, _brep_closest_point(brep, point))


def _naked_edge_count(brep: object) -> int:
    try:
        return len(tuple(brep.DuplicateNakedEdgeCurves(True, True)))
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "NAKED_EDGE_BINDING_FAILURE",
            "DuplicateNakedEdgeCurves failed.",
        ) from exc


def _read_operation_tolerance() -> float:
    try:
        document = Rhino.RhinoDoc.ActiveDoc
        value = float(document.ModelAbsoluteTolerance) if document is not None else math.nan
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "OPERATION_TOLERANCE_UNAVAILABLE",
            "RhinoDoc.ActiveDoc.ModelAbsoluteTolerance could not be read.",
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        _fail(RHINO_BINDING_FAILURE, "OPERATION_TOLERANCE_UNAVAILABLE", "Rhino operation tolerance must be positive and finite.")
    return value


def _expected_axes(family: str) -> tuple[tuple[float, float, float], ...]:
    if family == "U":
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    if family == "V":
        return (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    _fail(UNSUPPORTED_STAGE_DOMAIN, "UNSUPPORTED_PATH_FAMILY", f"V0.4-F supports only U/V families; got {family!r}.")


def _validate_identity(identity: object) -> RibSemanticIdentity:
    if not isinstance(identity, RibSemanticIdentity):
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "INVALID_IDENTITY_CONTEXT",
            "identity must be a RibSemanticIdentity.",
            actual_type=type(identity).__name__,
        )
    return identity


def _validate_s0_intent(intent: object) -> Mapping[str, Any]:
    if not isinstance(intent, CurvedRibIntent):
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "INVALID_CURVED_RIB_INTENT",
            "intent must be a CurvedRibIntent.",
            actual_type=type(intent).__name__,
        )
    width = _finite_scalar(intent.rib_width, "rib_width")
    height = _finite_scalar(intent.rib_height, "rib_height")
    if width <= 0.0 or height <= 0.0:
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_SECTION_SIZE", "rib_width and rib_height must be positive.")
    if intent.reference_side not in (-1, +1):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_REFERENCE_SIDE", "reference_side must be exactly -1 or +1.")
    if len(intent.sections) < MINIMUM_SECTION_COUNT:
        _fail(UNSUPPORTED_STAGE_DOMAIN, "INSUFFICIENT_SECTION_COUNT", f"V0.4-F requires at least {MINIMUM_SECTION_COUNT} sections.")
    if len(intent.sections) != len(intent.source_path.samples) or any(
        section.source_frame is not frame
        for section, frame in zip(intent.sections, intent.source_path.samples)
    ):
        _fail(UPSTREAM_CONTRACT_FAILURE, "D1_CORRESPONDENCE_FAILURE", "Sections must preserve source-path identity and order.")

    expected_t, expected_w, expected_n = _expected_axes(intent.source_path.family)
    maximum_axis_deviation = 0.0
    maximum_semantic_deviation = 0.0
    previous_varying: float | None = None
    for index, section in enumerate(intent.sections):
        frame = section.source_frame
        actual_axes = (
            _xyz(frame.tangent, f"sections[{index}].T"),
            _xyz(frame.width_axis, f"sections[{index}].W"),
            _xyz(frame.parametric_normal, f"sections[{index}].N"),
        )
        for actual, expected in zip(actual_axes, (expected_t, expected_w, expected_n)):
            deviation = _distance(actual, expected)
            maximum_axis_deviation = max(maximum_axis_deviation, deviation)
            if deviation > CORE_NUMERICAL_TOLERANCE:
                _fail(
                    UNSUPPORTED_STAGE_DOMAIN,
                    "NON_CANONICAL_S0_FRAME",
                    "A section frame is outside the authoritative S0 canonical axes.",
                    station_index=index,
                    axis_deviation=deviation,
                    tolerance=CORE_NUMERICAL_TOLERANCE,
                )

        try:
            normalized_uv = tuple(float(value) for value in frame.normalized_uv)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RibHostRealizationError(
                UPSTREAM_CONTRACT_FAILURE,
                "INVALID_PATH_PROVENANCE",
                "A source frame has malformed normalized UV provenance.",
                evidence={"station_index": index},
            ) from exc
        if len(normalized_uv) != 2 or not all(
            math.isfinite(value) for value in normalized_uv
        ):
            _fail(
                UPSTREAM_CONTRACT_FAILURE,
                "INVALID_PATH_PROVENANCE",
                "A source frame has malformed normalized UV provenance.",
                station_index=index,
            )
        varying = normalized_uv[0] if intent.source_path.family == "U" else normalized_uv[1]
        if previous_varying is not None and varying <= previous_varying:
            _fail(UPSTREAM_CONTRACT_FAILURE, "PATH_ORDER_FAILURE", "Path stations must retain increasing logical traversal.")
        previous_varying = varying

        point = _xyz(frame.point, f"sections[{index}].P")
        growth = _scale(expected_n, float(intent.reference_side))
        expected_bottom_minus = _add(point, _scale(expected_w, -width / 2.0))
        expected_bottom_plus = _add(point, _scale(expected_w, width / 2.0))
        expected_top_minus = _add(expected_bottom_minus, _scale(growth, height))
        expected_top_plus = _add(expected_bottom_plus, _scale(growth, height))
        actual_values = (
            _xyz(section.growth_direction, f"sections[{index}].G"),
            _xyz(section.bottom_minus, f"sections[{index}].BottomMinus"),
            _xyz(section.bottom_plus, f"sections[{index}].BottomPlus"),
            _xyz(section.top_minus, f"sections[{index}].TopMinus"),
            _xyz(section.top_plus, f"sections[{index}].TopPlus"),
        )
        expected_values = (
            growth,
            expected_bottom_minus,
            expected_bottom_plus,
            expected_top_minus,
            expected_top_plus,
        )
        for actual, expected in zip(actual_values, expected_values):
            deviation = _distance(actual, expected)
            maximum_semantic_deviation = max(maximum_semantic_deviation, deviation)
            if deviation > CORE_NUMERICAL_TOLERANCE:
                _fail(
                    UPSTREAM_CONTRACT_FAILURE,
                    "RECTANGULAR_SECTION_SEMANTICS_FAILURE",
                    "A section does not match the frozen rectangular semantics.",
                    station_index=index,
                    semantic_deviation=deviation,
                    tolerance=CORE_NUMERICAL_TOLERANCE,
                )
    return {
        "family": intent.source_path.family,
        "section_count": len(intent.sections),
        "expected_T": expected_t,
        "expected_W": expected_w,
        "expected_N": expected_n,
        "maximum_axis_deviation": maximum_axis_deviation,
        "maximum_semantic_deviation": maximum_semantic_deviation,
        "core_numerical_tolerance": CORE_NUMERICAL_TOLERANCE,
    }


def _create_semantic_prism(intent: CurvedRibIntent) -> object:
    expected = _point_bounds(_semantic_points(intent))
    try:
        bounds = Rhino.Geometry.BoundingBox(_point3d(expected[0]), _point3d(expected[1]))
    except RibHostRealizationError:
        raise
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_OPERATION_FAILURE,
            "BOUNDING_BOX_CONSTRUCTION_FAILURE",
            "Rhino BoundingBox construction raised.",
        ) from exc
    if bounds is None or not hasattr(bounds, "IsValid"):
        _fail(RHINO_BINDING_FAILURE, "BOUNDING_BOX_BINDING_FAILURE", "BoundingBox returned an unexpected binding.")
    if not bool(bounds.IsValid):
        _fail(RHINO_OPERATION_FAILURE, "BOUNDING_BOX_CONSTRUCTION_FAILURE", "BoundingBox returned invalid bounds.")
    try:
        brep = Rhino.Geometry.Brep.CreateFromBox(bounds)
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_OPERATION_FAILURE,
            "CREATE_FROM_BOX_FAILURE",
            "Brep.CreateFromBox raised.",
        ) from exc
    if brep is None:
        _fail(RHINO_OPERATION_FAILURE, "CREATE_FROM_BOX_FAILURE", "Brep.CreateFromBox returned None.")
    if not hasattr(brep, "IsValid"):
        _fail(RHINO_BINDING_FAILURE, "CREATE_FROM_BOX_BINDING_FAILURE", "Brep.CreateFromBox returned an unexpected binding.")
    return brep


def _standalone_acceptance(
    intent: CurvedRibIntent, brep: object, operation_tolerance: float, guard: Mapping[str, Any]
) -> Mapping[str, Any]:
    if not bool(brep.IsValid):
        _fail(ACCEPTANCE_GATE_FAILURE, "STANDALONE_ACCEPTANCE_FAILURE", "Standalone Rib is invalid.", failed_gates=("VALIDITY",))
    actual_bounds = _bbox(brep)
    expected_bounds = _point_bounds(_semantic_points(intent))
    bbox_ok, bbox_deviation = _bbox_agrees(actual_bounds, expected_bounds, operation_tolerance)
    anchors = tuple(_xyz(section.anchor_point, "path anchor") for section in intent.sections)
    section_points = _semantic_points(intent)
    path_deviation = max(_brep_distance(brep, point) for point in anchors)
    section_deviation = max(_brep_distance(brep, point) for point in section_points)
    frame = intent.sections[0].source_frame
    width_min, width_max, actual_width = _projected_bounds(actual_bounds, frame.width_axis)
    normal_min, normal_max, actual_height = _projected_bounds(actual_bounds, frame.parametric_normal)
    attachment = _dot(intent.sections[0].anchor_point, frame.parametric_normal)
    actual_relative_normal = normal_min - attachment, normal_max - attachment
    expected_relative_normal = (
        (0.0, float(intent.rib_height))
        if intent.reference_side == +1
        else (-float(intent.rib_height), 0.0)
    )
    reference_side_deviation = max(
        abs(actual - expected)
        for actual, expected in zip(actual_relative_normal, expected_relative_normal)
    )
    naked_edge_count = _naked_edge_count(brep)
    gates = {
        "CARDINALITY": True,
        "VALIDITY": bool(brep.IsValid),
        "SOLIDITY": bool(brep.IsSolid),
        "NAKED_BOUNDARY": naked_edge_count == 0,
        "PATH_CORRESPONDENCE": path_deviation <= operation_tolerance,
        "WIDTH_CORRESPONDENCE": abs(actual_width - intent.rib_width) <= operation_tolerance,
        "HEIGHT_CORRESPONDENCE": abs(actual_height - intent.rib_height) <= operation_tolerance,
        "REFERENCE_SIDE": reference_side_deviation <= operation_tolerance,
        "SECTION_PLACEMENT": section_deviation <= operation_tolerance,
        "BOUNDING_BOX": bbox_ok,
    }
    failed = tuple(name for name in STANDALONE_GATES if not gates[name])
    summary = {
        "route": "SEMANTIC_EXTREMA_TO_BOUNDING_BOX_TO_BREP_CREATE_FROM_BOX",
        "gate_results": gates,
        "failed_gates": failed,
        "guard": dict(guard),
        "operation_tolerance": operation_tolerance,
        "maximum_path_deviation": path_deviation,
        "maximum_section_deviation": section_deviation,
        "actual_width": actual_width,
        "actual_height": actual_height,
        "width_projection_range": (width_min, width_max),
        "actual_relative_normal_range": actual_relative_normal,
        "expected_relative_normal_range": expected_relative_normal,
        "reference_side_deviation": reference_side_deviation,
        "naked_edge_count": naked_edge_count,
        "bounding_box_min": actual_bounds[0],
        "bounding_box_max": actual_bounds[1],
        "bounding_box_maximum_deviation": bbox_deviation,
    }
    if failed:
        _fail(ACCEPTANCE_GATE_FAILURE, "STANDALONE_ACCEPTANCE_FAILURE", "Standalone Rib failed mandatory acceptance gates.", **summary)
    return summary


def _validate_host(host: object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if host is None or not hasattr(host, "IsValid") or not hasattr(host, "IsSolid"):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_HOST", "Host must be one inspectable Rhino Brep.")
    if not bool(host.IsValid):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_HOST", "Host Brep must be valid.")
    if not bool(host.IsSolid):
        _fail(UPSTREAM_CONTRACT_FAILURE, "INVALID_HOST", "Host Brep must be closed and solid.")
    return _bbox(host)


def _s0_bottom_footprint_points(
    intent: CurvedRibIntent,
    *,
    interior_only: bool = False,
) -> tuple[tuple[float, float, float], ...]:
    """Return a fixed S0-only probe lattice over the whole semantic footprint."""

    first_anchor = _xyz(intent.sections[0].anchor_point, "first section anchor")
    last_anchor = _xyz(intent.sections[-1].anchor_point, "last section anchor")
    width_axis = _xyz(intent.sections[0].source_frame.width_axis, "S0 width axis")
    points = []
    longitudinal_indices = (
        range(1, FOOTPRINT_LONGITUDINAL_DIVISIONS)
        if interior_only
        else range(FOOTPRINT_LONGITUDINAL_DIVISIONS + 1)
    )
    width_indices = (
        range(1, FOOTPRINT_WIDTH_DIVISIONS)
        if interior_only
        else range(FOOTPRINT_WIDTH_DIVISIONS + 1)
    )
    for longitudinal_index in longitudinal_indices:
        longitudinal_fraction = (
            longitudinal_index / FOOTPRINT_LONGITUDINAL_DIVISIONS
        )
        anchor = tuple(
            start + longitudinal_fraction * (end - start)
            for start, end in zip(first_anchor, last_anchor)
        )
        for width_index in width_indices:
            width_fraction = width_index / FOOTPRINT_WIDTH_DIVISIONS - 0.5
            points.append(
                _add(
                    anchor,
                    _scale(width_axis, width_fraction * float(intent.rib_width)),
                )
            )
    return tuple(points)


def _local_interface_samples(
    intent: CurvedRibIntent,
    closed_rib: object,
    host: object,
    footprint_points: Sequence[Sequence[float]],
    interior_footprint_points: Sequence[Sequence[float]],
) -> Mapping[str, Any]:
    """Inspect only the actual Host geometry below the S0 Rib footprint."""

    normal = _xyz(intent.sections[0].source_frame.parametric_normal, "S0 normal")
    growth = _scale(normal, float(intent.reference_side))
    rib_closest_points = tuple(
        _brep_closest_point(closed_rib, point) for point in footprint_points
    )
    host_closest_points = tuple(
        _brep_closest_point(host, point) for point in footprint_points
    )
    rib_boundary_distances = tuple(
        _distance(point, closest)
        for point, closest in zip(footprint_points, rib_closest_points)
    )
    host_boundary_distances = tuple(
        _distance(point, closest)
        for point, closest in zip(footprint_points, host_closest_points)
    )
    rib_attachment_coordinates = tuple(
        _dot(point, normal) for point in rib_closest_points
    )
    host_attachment_coordinates = tuple(
        _dot(point, normal) for point in host_closest_points
    )
    signed_separations = tuple(
        (rib_coordinate - host_coordinate) * float(intent.reference_side)
        for rib_coordinate, host_coordinate in zip(
            rib_attachment_coordinates, host_attachment_coordinates
        )
    )

    opposite_side_probes = tuple(
        _add(point, _scale(growth, -LOCAL_SIDE_PROBE_OFFSET))
        for point in interior_footprint_points
    )
    rib_side_probes = tuple(
        _add(point, _scale(growth, LOCAL_SIDE_PROBE_OFFSET))
        for point in interior_footprint_points
    )
    opposite_side_inside = tuple(
        _is_point_inside(
            host,
            point,
            INTERFACE_TOLERANCE,
            "Host local opposite-material-side probe",
        )
        for point in opposite_side_probes
    )
    rib_side_inside = tuple(
        _is_point_inside(
            host,
            point,
            INTERFACE_TOLERANCE,
            "Host local Rib-side exclusion probe",
        )
        for point in rib_side_probes
    )
    maximum_gap = max(0.0, max(signed_separations))
    coordinate_penetration = max(0.0, -min(signed_separations))
    actual_penetration = max(
        coordinate_penetration,
        LOCAL_SIDE_PROBE_OFFSET if any(rib_side_inside) else 0.0,
    )
    footprint_boundary_consistent = (
        max(host_boundary_distances) <= INTERFACE_TOLERANCE
    )
    opposite_material_side = all(opposite_side_inside) and not any(rib_side_inside)
    footprint_contained = footprint_boundary_consistent and opposite_material_side
    return {
        "footprint_points": tuple(tuple(point) for point in footprint_points),
        "rib_closest_points": rib_closest_points,
        "host_closest_points": host_closest_points,
        "rib_boundary_distances": rib_boundary_distances,
        "host_boundary_distances": host_boundary_distances,
        "rib_attachment_coordinates": rib_attachment_coordinates,
        "host_attachment_coordinates": host_attachment_coordinates,
        "signed_separations": signed_separations,
        "opposite_side_probes": opposite_side_probes,
        "rib_side_probes": rib_side_probes,
        "opposite_side_inside": opposite_side_inside,
        "rib_side_inside": rib_side_inside,
        "actual_gap": maximum_gap,
        "actual_penetration": actual_penetration,
        "semantic_footprint_boundary_consistent": footprint_boundary_consistent,
        "host_on_local_opposite_material_side": opposite_material_side,
        "semantic_footprint_containment": footprint_contained,
    }


def _interface_evidence(
    intent: CurvedRibIntent,
    closed_rib: object,
    host: object,
) -> Mapping[str, Any]:
    normal = _xyz(intent.sections[0].source_frame.parametric_normal, "S0 normal")
    anchors = tuple(_xyz(section.anchor_point, "section anchor") for section in intent.sections)
    footprint_points = _s0_bottom_footprint_points(intent)
    interior_footprint_points = _s0_bottom_footprint_points(
        intent, interior_only=True
    )
    attachment_coordinates = tuple(_dot(point, normal) for point in anchors)
    bottom_coordinates = tuple(_dot(point, normal) for point in footprint_points)
    semantic_attachment = sum(attachment_coordinates) / len(attachment_coordinates)
    semantic_bottom_deviation = max(
        abs(value - semantic_attachment)
        for value in attachment_coordinates + bottom_coordinates
    )

    local = _local_interface_samples(
        intent,
        closed_rib,
        host,
        footprint_points,
        interior_footprint_points,
    )
    rib_attachment_coordinates = local["rib_attachment_coordinates"]
    host_attachment_coordinates = local["host_attachment_coordinates"]
    actual_rib_attachment = sum(rib_attachment_coordinates) / len(
        rib_attachment_coordinates
    )
    actual_host_attachment = sum(host_attachment_coordinates) / len(
        host_attachment_coordinates
    )
    gap = float(local["actual_gap"])
    penetration = float(local["actual_penetration"])
    rib_boundary_distances = local["rib_boundary_distances"]
    host_boundary_distances = local["host_boundary_distances"]
    semantic_consistent = semantic_bottom_deviation <= INTERFACE_TOLERANCE
    rib_consistent = (
        max(
            abs(value - semantic_attachment)
            for value in rib_attachment_coordinates
        )
        <= INTERFACE_TOLERANCE
        and max(rib_boundary_distances) <= INTERFACE_TOLERANCE
    )
    host_consistent = (
        max(
            abs(value - semantic_attachment)
            for value in host_attachment_coordinates
        )
        <= INTERFACE_TOLERANCE
        and max(host_boundary_distances) <= INTERFACE_TOLERANCE
        and bool(local["semantic_footprint_containment"])
    )
    gap_penetration_acceptable = (
        gap <= INTERFACE_TOLERANCE
        and penetration <= INTERFACE_TOLERANCE
        and max(abs(value) for value in local["signed_separations"])
        <= INTERFACE_TOLERANCE
    )
    opposite_side = bool(local["host_on_local_opposite_material_side"])
    exact = semantic_consistent and rib_consistent and host_consistent and gap_penetration_acceptable and opposite_side
    evidence = {
        "semantic_attachment_coordinate": semantic_attachment,
        "semantic_bottom_plane_deviation": semantic_bottom_deviation,
        "actual_rib_attachment_coordinate": actual_rib_attachment,
        "actual_host_attachment_coordinate": actual_host_attachment,
        "actual_signed_separation": sum(local["signed_separations"])
        / len(local["signed_separations"]),
        "actual_signed_separation_minimum": min(local["signed_separations"]),
        "actual_signed_separation_maximum": max(local["signed_separations"]),
        "actual_gap": gap,
        "actual_penetration": penetration,
        "maximum_bottom_to_rib_boundary_distance": max(rib_boundary_distances),
        "maximum_bottom_to_host_boundary_distance": max(host_boundary_distances),
        "semantic_intent_consistent": semantic_consistent,
        "actual_closed_rib_attachment_consistent": rib_consistent,
        "actual_host_attachment_consistent": host_consistent,
        "actual_geometry_gap_penetration_acceptable": gap_penetration_acceptable,
        "semantic_footprint_containment": bool(
            local["semantic_footprint_containment"]
        ),
        "semantic_footprint_boundary_consistent": bool(
            local["semantic_footprint_boundary_consistent"]
        ),
        "semantic_footprint_probe_count": len(footprint_points),
        "semantic_footprint_interior_probe_count": len(
            interior_footprint_points
        ),
        "semantic_footprint_longitudinal_divisions": (
            FOOTPRINT_LONGITUDINAL_DIVISIONS
        ),
        "semantic_footprint_width_divisions": FOOTPRINT_WIDTH_DIVISIONS,
        "maximum_footprint_to_host_boundary_distance": max(
            host_boundary_distances
        ),
        "local_opposite_side_inside_count": sum(
            bool(value) for value in local["opposite_side_inside"]
        ),
        "local_rib_side_inside_count": sum(
            bool(value) for value in local["rib_side_inside"]
        ),
        "host_on_local_opposite_material_side": opposite_side,
        "local_side_probe_offset": LOCAL_SIDE_PROBE_OFFSET,
        "representative_host_interior_probe": local["opposite_side_probes"][
            len(local["opposite_side_probes"]) // 2
        ],
        "interface_tolerance": INTERFACE_TOLERANCE,
        "exact_shared_interface": exact,
    }
    if not exact:
        _fail(UPSTREAM_CONTRACT_FAILURE, "EXACT_INTERFACE_FAILURE", "Rib and Host do not satisfy the exact shared-interface contract.", **evidence)
    return evidence


def _boolean_union(closed_rib: object, host: object, operation_tolerance: float) -> tuple[object, Mapping[str, Any]]:
    try:
        raw = Rhino.Geometry.Brep.CreateBooleanUnion(
            [closed_rib, host], operation_tolerance
        )
    except Exception as exc:
        raise RibHostRealizationError(
            RHINO_OPERATION_FAILURE,
            "BOOLEAN_UNION_FAILURE",
            "Brep.CreateBooleanUnion raised.",
        ) from exc
    if raw is None:
        _fail(RHINO_OPERATION_FAILURE, "BOOLEAN_UNION_FAILURE", "Brep.CreateBooleanUnion returned None.")
    try:
        results = tuple(raw)
    except TypeError as exc:
        raise RibHostRealizationError(
            RHINO_BINDING_FAILURE,
            "BOOLEAN_UNION_BINDING_FAILURE",
            "Brep.CreateBooleanUnion returned an unexpected binding.",
        ) from exc
    if not results:
        _fail(RHINO_OPERATION_FAILURE, "BOOLEAN_UNION_FAILURE", "Brep.CreateBooleanUnion returned an empty result.")
    if any(item is None for item in results):
        _fail(RHINO_OPERATION_FAILURE, "BOOLEAN_UNION_FAILURE", "Brep.CreateBooleanUnion returned null geometry.")
    if any(not hasattr(item, "IsValid") for item in results):
        _fail(RHINO_BINDING_FAILURE, "BOOLEAN_UNION_BINDING_FAILURE", "Brep.CreateBooleanUnion returned a non-Brep item.")
    if len(results) != 1:
        _fail(ACCEPTANCE_GATE_FAILURE, "MONOLITHIC_CARDINALITY_FAILURE", "BooleanUnion must return exactly one Brep.", cardinality=len(results), failed_gates=("CARDINALITY",))
    return results[0], {
        "python_type": type(raw).__name__,
        "cardinality": 1,
        "item_type": type(results[0]).__name__,
        "invocation_count": 1,
    }


def connected_components_from_adjacency(
    adjacency: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    normalized = tuple(tuple(sorted(set(int(item) for item in row))) for row in adjacency)
    count = len(normalized)
    if any(item < 0 or item >= count for row in normalized for item in row):
        _fail(RHINO_BINDING_FAILURE, "ADJACENCY_BINDING_FAILURE", "AdjacentFaces returned an out-of-range face index.")
    unseen = set(range(count))
    components: list[tuple[int, ...]] = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        queue = [start]
        component: list[int] = []
        while queue:
            current = queue.pop(0)
            component.append(current)
            for neighbor in normalized[current]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    queue.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _face_components(brep: object) -> tuple[tuple[int, ...], ...]:
    try:
        faces = tuple(brep.Faces)
    except Exception as exc:
        raise RibHostRealizationError(RHINO_BINDING_FAILURE, "FACE_BINDING_FAILURE", "Brep faces could not be enumerated.") from exc
    adjacency = []
    for face in faces:
        try:
            adjacency.append(tuple(int(item) for item in face.AdjacentFaces()))
        except Exception as exc:
            raise RibHostRealizationError(RHINO_BINDING_FAILURE, "ADJACENCY_BINDING_FAILURE", "BrepFace.AdjacentFaces failed.") from exc
    return connected_components_from_adjacency(adjacency)


def _volume(brep: object, label: str) -> float:
    try:
        properties = Rhino.Geometry.VolumeMassProperties.Compute(brep)
    except Exception as exc:
        raise RibHostRealizationError(RHINO_OPERATION_FAILURE, "VOLUME_COMPUTE_FAILURE", f"VolumeMassProperties.Compute({label}) raised.") from exc
    if properties is None:
        _fail(RHINO_OPERATION_FAILURE, "VOLUME_COMPUTE_FAILURE", f"VolumeMassProperties.Compute({label}) returned None.")
    try:
        volume = float(properties.Volume)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RibHostRealizationError(RHINO_BINDING_FAILURE, "VOLUME_BINDING_FAILURE", "VolumeMassProperties returned an unexpected binding.") from exc
    if not math.isfinite(volume) or volume <= 0.0:
        _fail(RHINO_OPERATION_FAILURE, "VOLUME_COMPUTE_FAILURE", f"{label} volume must be positive and finite.")
    return volume


def volume_absolute_tolerance(expected_volume: float, operation_tolerance: float) -> float:
    expected = _finite_scalar(expected_volume, "expected_volume")
    tolerance = _finite_scalar(operation_tolerance, "operation_tolerance")
    if expected <= 0.0 or tolerance <= 0.0:
        raise ValueError("expected_volume and operation_tolerance must be positive.")
    return max(
        1e-9 * max(1.0, expected),
        tolerance * max(1.0, expected ** (2.0 / 3.0)),
    )


def _is_point_inside(brep: object, point: Sequence[float], tolerance: float, label: str) -> bool:
    try:
        result = brep.IsPointInside(_point3d(point), tolerance, True)
    except RibHostRealizationError:
        raise
    except Exception as exc:
        raise RibHostRealizationError(RHINO_BINDING_FAILURE, "POINT_INSIDE_BINDING_FAILURE", f"Brep.IsPointInside({label}) failed.") from exc
    if type(result).__name__ not in {"bool", "Boolean"}:
        _fail(RHINO_BINDING_FAILURE, "POINT_INSIDE_BINDING_FAILURE", "Brep.IsPointInside returned an unexpected binding.")
    return bool(result)


def _remote_host_probes(
    host: object,
    intent: CurvedRibIntent,
    operation_tolerance: float,
) -> tuple[tuple[float, float, float], ...]:
    bounds = _bbox(host)
    center = _midpoint(bounds[0], bounds[1])
    frame = intent.sections[0].source_frame
    tangent = _xyz(frame.tangent, "T")
    width_axis = _xyz(frame.width_axis, "W")
    normal = _xyz(frame.parametric_normal, "N")
    _, _, t_span = _projected_bounds(bounds, tangent)
    _, _, w_span = _projected_bounds(bounds, width_axis)
    _, _, n_span = _projected_bounds(bounds, normal)
    margin = max(operation_tolerance * 10.0, 1e-6)
    material_direction = _scale(normal, -float(intent.reference_side))
    seeds = (
        _add(center, _scale(material_direction, n_span / 2.0 + margin)),
        _add(center, _scale(tangent, t_span / 2.0 + margin)),
        _add(center, _scale(tangent, -(t_span / 2.0 + margin))),
        _add(center, _scale(width_axis, w_span / 2.0 + margin)),
        _add(center, _scale(width_axis, -(w_span / 2.0 + margin))),
    )
    return tuple(_brep_closest_point(host, seed) for seed in seeds)


def _host_interior_probe(
    host: object,
    intent: CurvedRibIntent,
    operation_tolerance: float,
) -> tuple[tuple[float, float, float], Mapping[str, Any]]:
    """Choose one S0 Host-material probe away from the attachment boundary."""

    first_anchor = _xyz(intent.sections[0].anchor_point, "first anchor")
    last_anchor = _xyz(intent.sections[-1].anchor_point, "last anchor")
    attachment_point = _midpoint(first_anchor, last_anchor)
    growth = _xyz(intent.sections[0].growth_direction, "growth direction")
    material_direction = _scale(growth, -1.0)
    host_bounds = _bbox(host)
    normal = _xyz(
        intent.sections[0].source_frame.parametric_normal, "S0 normal"
    )
    _, _, host_normal_span = _projected_bounds(host_bounds, normal)
    search_distance = host_normal_span + operation_tolerance
    material_side_seed = _add(
        attachment_point, _scale(material_direction, search_distance)
    )
    opposing_boundary_point = _brep_closest_point(host, material_side_seed)
    material_depth = _dot(
        _subtract(opposing_boundary_point, attachment_point),
        material_direction,
    )
    if material_depth <= 2.0 * operation_tolerance:
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "HOST_MATERIAL_SIDE_FAILURE",
            "The supplied Host has insufficient local material depth for a non-boundary interior probe.",
            attachment_point=attachment_point,
            material_side_seed=material_side_seed,
            opposing_boundary_point=opposing_boundary_point,
            local_material_depth=material_depth,
            operation_tolerance=operation_tolerance,
        )
    probe = _midpoint(attachment_point, opposing_boundary_point)
    boundary_clearance = _brep_distance(host, probe)
    if boundary_clearance <= operation_tolerance:
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "HOST_MATERIAL_SIDE_FAILURE",
            "The deterministic Host interior probe is not sufficiently separated from the Host boundary.",
            attachment_point=attachment_point,
            material_side_seed=material_side_seed,
            opposing_boundary_point=opposing_boundary_point,
            host_interior_probe=probe,
            host_interior_probe_boundary_clearance=boundary_clearance,
            local_material_depth=material_depth,
            operation_tolerance=operation_tolerance,
        )
    return probe, {
        "attachment_point": attachment_point,
        "material_side_seed": material_side_seed,
        "opposing_boundary_point": opposing_boundary_point,
        "local_material_depth": material_depth,
        "host_interior_probe_boundary_clearance": boundary_clearance,
        "operation_tolerance": operation_tolerance,
    }


def _combined_bounds(
    first: tuple[Sequence[float], Sequence[float]],
    second: tuple[Sequence[float], Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return (
        tuple(min(float(first[0][i]), float(second[0][i])) for i in range(3)),
        tuple(max(float(first[1][i]), float(second[1][i])) for i in range(3)),
    )  # type: ignore[return-value]


def _monolithic_acceptance(
    intent: CurvedRibIntent,
    closed_rib: object,
    host: object,
    candidate: object,
    operation_tolerance: float,
    interface: Mapping[str, Any],
    raw_return: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not bool(candidate.IsValid):
        _fail(ACCEPTANCE_GATE_FAILURE, "MONOLITHIC_ACCEPTANCE_FAILURE", "Monolithic result is invalid.", failed_gates=("VALIDITY",))
    if not bool(candidate.IsSolid):
        _fail(ACCEPTANCE_GATE_FAILURE, "MONOLITHIC_ACCEPTANCE_FAILURE", "Monolithic result is not solid.", failed_gates=("SOLIDITY",))

    actual_bounds = _bbox(candidate)
    rib_bounds = _bbox(closed_rib)
    host_bounds = _bbox(host)
    expected_bounds = _combined_bounds(rib_bounds, host_bounds)
    bbox_ok, bbox_deviation = _bbox_agrees(actual_bounds, expected_bounds, operation_tolerance)
    components = _face_components(candidate)
    naked_edge_count = _naked_edge_count(candidate)

    top_points = tuple(
        _xyz(point, "Rib top point")
        for section in intent.sections
        for point in (section.top_minus, section.top_plus)
    )
    side_points = tuple(
        _midpoint(section.bottom_minus, section.top_minus)
        for section in intent.sections
    ) + tuple(
        _midpoint(section.bottom_plus, section.top_plus)
        for section in intent.sections
    )
    section_boundary_points = top_points + side_points
    rib_boundary_distances = tuple(_brep_distance(candidate, point) for point in section_boundary_points)

    remote_host_points = _remote_host_probes(host, intent, operation_tolerance)
    remote_host_distances = tuple(_brep_distance(candidate, point) for point in remote_host_points)

    first_anchor = _xyz(intent.sections[0].anchor_point, "first anchor")
    last_anchor = _xyz(intent.sections[-1].anchor_point, "last anchor")
    growth = _xyz(intent.sections[0].growth_direction, "growth direction")
    rib_probe = _add(_midpoint(first_anchor, last_anchor), _scale(growth, intent.rib_height / 2.0))
    host_probe, host_probe_evidence = _host_interior_probe(
        host, intent, operation_tolerance
    )
    input_host_inside = _is_point_inside(
        host, host_probe, operation_tolerance, "input Host"
    )
    if not input_host_inside:
        _fail(
            UPSTREAM_CONTRACT_FAILURE,
            "HOST_MATERIAL_SIDE_FAILURE",
            "The deterministic Host interior probe is not inside the supplied Host.",
            host_interior_probe=host_probe,
            input_host_interior_probe_inside=input_host_inside,
            **host_probe_evidence,
        )
    rib_inside = _is_point_inside(candidate, rib_probe, operation_tolerance, "final Rib")
    host_inside = _is_point_inside(candidate, host_probe, operation_tolerance, "final Host")

    rib_volume = _volume(closed_rib, "closed Rib")
    host_volume = _volume(host, "Host")
    final_volume = _volume(candidate, "monolithic result")
    expected_volume = rib_volume + host_volume
    volume_tolerance = volume_absolute_tolerance(expected_volume, operation_tolerance)
    volume_deviation = abs(final_volume - expected_volume)
    top_widths = tuple(_distance(section.top_minus, section.top_plus) for section in intent.sections)
    semantic_heights = tuple(_distance(section.bottom_minus, section.top_minus) for section in intent.sections)
    semantic_shape_ok = (
        all(abs(value - intent.rib_width) <= CORE_NUMERICAL_TOLERANCE for value in top_widths)
        and all(abs(value - intent.rib_height) <= CORE_NUMERICAL_TOLERANCE for value in semantic_heights)
    )
    rib_preserved = max(rib_boundary_distances) <= operation_tolerance and semantic_shape_ok
    host_preserved = max(remote_host_distances) <= operation_tolerance
    gates = {
        "CARDINALITY": True,
        "VALIDITY": bool(candidate.IsValid),
        "SOLIDITY": bool(candidate.IsSolid),
        "NAKED_BOUNDARY": naked_edge_count == 0,
        "CONNECTED_COMPONENT": len(components) == 1,
        "RIB_PRESERVATION": rib_preserved,
        "HOST_PRESERVATION": host_preserved,
        "RIB_INTERIOR_PROBE": rib_inside,
        "HOST_INTERIOR_PROBE": host_inside,
        "VOLUME_CORRESPONDENCE": volume_deviation <= volume_tolerance,
        "BOUNDING_BOX": bbox_ok,
        "EXACT_INTERFACE": bool(interface["exact_shared_interface"]),
    }
    failed = tuple(name for name in MONOLITHIC_GATES if not gates[name])
    summary = {
        "route": "SINGLE_EXACT_INTERFACE_BREP_CREATE_BOOLEAN_UNION",
        "gate_results": gates,
        "failed_gates": failed,
        "operation_tolerance": operation_tolerance,
        "raw_boolean_return": dict(raw_return),
        "naked_edge_count": naked_edge_count,
        "connected_face_components": components,
        "maximum_rib_exterior_deviation": max(rib_boundary_distances),
        "rib_exterior_probe_count": len(rib_boundary_distances),
        "maximum_remote_host_deviation": max(remote_host_distances),
        "remote_host_probe_count": len(remote_host_distances),
        "rib_interior_probe": rib_probe,
        "rib_interior_probe_inside": rib_inside,
        "pre_boolean_representative_host_probe": interface[
            "representative_host_interior_probe"
        ],
        "host_interior_probe": host_probe,
        "host_interior_probe_source": dict(host_probe_evidence),
        "input_host_interior_probe_inside": input_host_inside,
        "host_interior_probe_inside": host_inside,
        "closed_rib_volume": rib_volume,
        "host_volume": host_volume,
        "expected_volume": expected_volume,
        "final_volume": final_volume,
        "volume_absolute_deviation": volume_deviation,
        "volume_absolute_tolerance": volume_tolerance,
        "bounding_box_min": actual_bounds[0],
        "bounding_box_max": actual_bounds[1],
        "bounding_box_maximum_deviation": bbox_deviation,
    }
    if failed:
        _fail(ACCEPTANCE_GATE_FAILURE, "MONOLITHIC_ACCEPTANCE_FAILURE", "Monolithic result failed mandatory acceptance gates.", **summary)
    return summary


class RhinoMonolithicRibHostBackend:
    """Implement the frozen V0.4-F S0 production route without fallback."""

    def realize_standalone(
        self, intent: CurvedRibIntent, identity: RibSemanticIdentity
    ) -> StandaloneRibRealization:
        identity = _validate_identity(identity)
        operation_tolerance = _read_operation_tolerance()
        return self._realize_standalone(intent, identity, operation_tolerance)

    def _realize_standalone(
        self,
        intent: CurvedRibIntent,
        identity: RibSemanticIdentity,
        operation_tolerance: float,
    ) -> StandaloneRibRealization:
        guard = _validate_s0_intent(intent)
        brep = _create_semantic_prism(intent)
        acceptance = _standalone_acceptance(intent, brep, operation_tolerance, guard)
        return StandaloneRibRealization(
            brep=brep,
            representation_kind=STANDALONE_REPRESENTATION,
            identity=identity,
            source_path=intent.source_path,
            reference_side=intent.reference_side,
            operation_tolerance=operation_tolerance,
            acceptance_summary=acceptance,
        )

    def realize(
        self,
        intent: CurvedRibIntent,
        identity: RibSemanticIdentity,
        host_brep: object,
    ) -> MonolithicRibHostRealization:
        identity = _validate_identity(identity)
        operation_tolerance = _read_operation_tolerance()
        standalone = self._realize_standalone(intent, identity, operation_tolerance)
        _validate_host(host_brep)
        interface = _interface_evidence(intent, standalone.brep, host_brep)
        candidate, raw_return = _boolean_union(
            standalone.brep, host_brep, operation_tolerance
        )
        acceptance = _monolithic_acceptance(
            intent,
            standalone.brep,
            host_brep,
            candidate,
            operation_tolerance,
            interface,
            raw_return,
        )
        return MonolithicRibHostRealization(
            brep=candidate,
            representation_kind=MONOLITHIC_REPRESENTATION,
            identity=identity,
            source_path=intent.source_path,
            reference_side=intent.reference_side,
            operation_tolerance=operation_tolerance,
            interface_evidence=interface,
            standalone_acceptance_summary=standalone.acceptance_summary,
            monolithic_acceptance_summary=acceptance,
        )
