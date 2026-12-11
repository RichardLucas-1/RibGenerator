"""Automated contract tests for the V0.4-D D2 Rhino boundary."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import types

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

# Import production code under a temporary minimal module shell, then restore
# sys.modules so Core isolation tests still observe that Rhino is not loaded.
_previous_rhino = sys.modules.get("Rhino")
_previous_system = sys.modules.get("System")
sys.modules["Rhino"] = types.SimpleNamespace(Geometry=types.SimpleNamespace())
sys.modules["System"] = types.SimpleNamespace()
try:
    import curved_rib_rhino_backend as backend
finally:
    if _previous_rhino is None:
        del sys.modules["Rhino"]
    else:
        sys.modules["Rhino"] = _previous_rhino
    if _previous_system is None:
        del sys.modules["System"]
    else:
        sys.modules["System"] = _previous_system
from curved_rib_intent import build_curved_rib_intent
from rib_local_frame import build_rib_local_frame
from surface_differential import SurfaceFirstOrderSample
from surface_rib_path import SurfaceRibPath


class _Interval:
    def __init__(self, start: float, end: float) -> None:
        self.T0 = start
        self.T1 = end


class _Point:
    Unset = object()

    def __init__(self, x: float, y: float, z: float) -> None:
        self.X = float(x)
        self.Y = float(y)
        self.Z = float(z)
        self.IsValid = all(math.isfinite(value) for value in (self.X, self.Y, self.Z))


class _Vector(_Point):
    Unset = object()


def _point_tuple(point) -> tuple[float, float, float]:
    return float(point.X), float(point.Y), float(point.Z)


class _StraightCurve:
    def __init__(self, start=(0.0, 0.0, 0.0), end=(10.0, 0.0, 0.0)) -> None:
        self.start = tuple(start)
        self.end = tuple(end)
        self.Domain = _Interval(0.0, 1.0)
        self.IsValid = True
        self.IsClosed = self.start == self.end
        self.reverse_calls = 0
        self.closest_calls = 0
        self.point_calls = 0

    @property
    def PointAtStart(self):
        return _Point(*self.start)

    @property
    def PointAtEnd(self):
        return _Point(*self.end)

    @property
    def TangentAtStart(self):
        return self.TangentAt(0.0)

    def PointAt(self, parameter: float):
        self.point_calls += 1
        return _Point(
            *(left + float(parameter) * (right - left) for left, right in zip(self.start, self.end))
        )

    def TangentAt(self, _parameter: float):
        vector = tuple(right - left for left, right in zip(self.start, self.end))
        length = math.hypot(*vector)
        return _Vector(*(value / length for value in vector))

    def ClosestPoint(self, point):
        self.closest_calls += 1
        target = _point_tuple(point)
        direction = tuple(right - left for left, right in zip(self.start, self.end))
        denominator = sum(value * value for value in direction)
        parameter = sum((value - left) * delta for value, left, delta in zip(target, self.start, direction)) / denominator
        return True, max(0.0, min(1.0, parameter))

    def DuplicateCurve(self):
        return _StraightCurve(self.start, self.end)

    def Reverse(self):
        self.start, self.end = self.end, self.start
        self.reverse_calls += 1
        return True


class _PolylineCurve:
    def __init__(self, points) -> None:
        self.points = tuple(_point_tuple(point) for point in points)
        self.Domain = _Interval(0.0, float(len(self.points) - 1))
        self.IsValid = len(self.points) >= 2
        self.IsClosed = self.points[0] == self.points[-1]

    @property
    def PointAtStart(self):
        return _Point(*self.points[0])

    @property
    def PointAtEnd(self):
        return _Point(*self.points[-1])

    @property
    def TangentAtStart(self):
        return self.TangentAt(0.0)

    def PointAt(self, parameter: float):
        value = max(0.0, min(float(parameter), self.Domain.T1))
        index = min(int(math.floor(value)), len(self.points) - 2)
        fraction = value - index
        left, right = self.points[index], self.points[index + 1]
        return _Point(*(a + fraction * (b - a) for a, b in zip(left, right)))

    def TangentAt(self, parameter: float):
        index = min(int(math.floor(float(parameter))), len(self.points) - 2)
        left, right = self.points[index], self.points[index + 1]
        direction = tuple(b - a for a, b in zip(left, right))
        length = math.hypot(*direction)
        return _Vector(*(value / length for value in direction))

    def ClosestPoint(self, point):
        target = _point_tuple(point)
        best = (math.inf, 0.0)
        for index, (left, right) in enumerate(zip(self.points, self.points[1:])):
            direction = tuple(b - a for a, b in zip(left, right))
            denominator = sum(value * value for value in direction)
            local = 0.0 if denominator == 0.0 else sum(
                (value - start) * delta
                for value, start, delta in zip(target, left, direction)
            ) / denominator
            local = max(0.0, min(1.0, local))
            closest = tuple(a + local * delta for a, delta in zip(left, direction))
            distance = math.dist(target, closest)
            if distance < best[0]:
                best = distance, index + local
        return True, best[1]


class _Polyline:
    def __init__(self, _capacity: int) -> None:
        self.points = []

    def Add(self, point) -> None:
        self.points.append(point)

    def __iter__(self):
        return iter(self.points)


def _frame(family: str, varying: float, fixed: float = 0.25):
    u, v = (varying, fixed) if family == "U" else (fixed, varying)
    sample = SurfaceFirstOrderSample(
        normalized_uv=(u, v),
        native_uv=(10.0 * u, 20.0 * v),
        point=(10.0 * u, 20.0 * v, 0.0),
        du_normalized=(10.0, 0.0, 0.0),
        dv_normalized=(0.0, 20.0, 0.0),
        parametric_normal=(0.0, 0.0, 1.0),
    )
    return build_rib_local_frame(sample, family)  # type: ignore[arg-type]


def _intent(family: str = "U", count: int = 2):
    varying = tuple(index / (count - 1) for index in range(count)) if count > 1 else (0.0,)
    path = SurfaceRibPath(family, 0.25, tuple(_frame(family, value) for value in varying))
    return build_curved_rib_intent(path, 4.0, 6.0, 1)


def _intent_at(family: str, varying):
    path = SurfaceRibPath(
        family,
        0.25,
        tuple(_frame(family, float(value)) for value in varying),
    )
    return build_curved_rib_intent(path, 4.0, 6.0, 1)


def _geometry_shell(**overrides):
    values = {
        "Point3d": _Point,
        "Vector3d": _Vector,
        "Polyline": _Polyline,
        "PolylineCurve": _PolylineCurve,
        "Curve": object,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def test_frozen_sampling_and_minimum_counts() -> None:
    assert backend.MINIMUM_SECTION_COUNT == 2
    assert backend.PATH_FIDELITY_SAMPLE_COUNT == 101
    assert backend.CORRESPONDENCE_PATH_STATION_COUNT == 101
    assert backend.ACTUAL_SECTION_SAMPLE_COUNT == 101
    assert backend.P_SEAM_PLANE_SAMPLE_COUNT == 1001


@pytest.mark.parametrize(
    "endpoints,statuses,expected",
    [
        ((0.0, 0.0), ("PASS",) * 99, ("PASS", "no sampled actual-output flip/inversion observed")),
        ((0.0, 0.2), ("PASS",) * 99, ("FAIL", "ENDPOINT_PROFILE_INCIDENCE_FAILED")),
        ((0.0, 0.0), ("PASS",) * 98 + ("FAIL",), ("FAIL", "SAMPLED_ACTUAL_OUTPUT_FLIP_OR_INVERSION_OBSERVED")),
        ((0.0, 0.0), ("PASS",) * 98 + ("INSUFFICIENT",), ("INSUFFICIENT", "INTERIOR_CORRESPONDENCE_WAS_AMBIGUOUS")),
        ((0.0, 0.0), ("PASS",) * 98, ("INSUFFICIENT", "INTERIOR_CORRESPONDENCE_WAS_AMBIGUOUS")),
    ],
)
def test_correspondence_classification(endpoints, statuses, expected) -> None:
    assert backend._classify_correspondence(endpoints, statuses, 0.1) == expected


def test_path_fidelity_is_101_by_101_bidirectional_nearest_sampling(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    left = _StraightCurve()
    right = _StraightCurve()

    evidence = backend._sampled_bidirectional_deviation(left, right)

    assert evidence.sample_count_per_curve == 101
    assert evidence.sampled_maximum_nearest_distance_deviation == 0.0
    assert left.closest_calls == 101
    assert right.closest_calls == 101


def test_curve_closest_binding_exception_and_reported_failure_are_distinct(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))

    class _Raises(_StraightCurve):
        def ClosestPoint(self, point):
            raise TypeError("overload")

    class _ReportsFailure(_StraightCurve):
        def ClosestPoint(self, point):
            return False, 0.0

    with pytest.raises(backend.CurvedRibRealizationError) as binding:
        backend._curve_closest(_Raises(), (0.0, 0.0, 0.0))
    with pytest.raises(backend.CurvedRibRealizationError) as geometry:
        backend._curve_closest(_ReportsFailure(), (0.0, 0.0, 0.0))

    assert binding.value.code == "CURVE_CLOSEST_POINT_API_BINDING_FAILURE"
    assert geometry.value.code == "RHINO_CLOSEST_POINT_FAILURE"


def test_brep_closest_binding_exception_and_invalid_result_are_distinct(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))

    class _Raises:
        def ClosestPoint(self, point):
            raise TypeError("overload")

    class _Invalid:
        def ClosestPoint(self, point):
            result = _Point(0.0, 0.0, 0.0)
            result.IsValid = False
            return result

    with pytest.raises(backend.CurvedRibRealizationError) as binding:
        backend._brep_closest_distance(_Raises(), (0.0, 0.0, 0.0))
    with pytest.raises(backend.CurvedRibRealizationError) as geometry:
        backend._brep_closest_distance(_Invalid(), (0.0, 0.0, 0.0))

    assert binding.value.code == "BREP_CLOSEST_POINT_API_BINDING_FAILURE"
    assert geometry.value.code == "RHINO_CLOSEST_POINT_FAILURE"


def test_profile_starts_at_semantic_p_and_follows_positive_width_axis(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    section = _intent().sections[0]

    profile = backend._make_profile(section)

    assert _point_tuple(profile.PointAtStart) == section.anchor_point
    assert profile.points == (
        section.anchor_point,
        section.bottom_plus,
        section.top_plus,
        section.top_minus,
        section.bottom_minus,
        section.anchor_point,
    )
    assert backend._dot(_point_tuple(profile.TangentAtStart), section.source_frame.width_axis) > 0.0


class _FakeEnum:
    def __init__(self) -> None:
        self.calls = []

    def GetNames(self, enum_type):
        self.calls.append(("GetNames", enum_type))
        return enum_type.names

    def GetValues(self, enum_type):
        self.calls.append(("GetValues", enum_type))
        return tuple(range(len(enum_type.names)))

    def Parse(self, enum_type, name):
        self.calls.append(("Parse", enum_type, name))
        return enum_type.names.index(name)

    def GetName(self, enum_type, value):
        self.calls.append(("GetName", enum_type, value))
        return enum_type.names[value]


class _Convert:
    @staticmethod
    def ToInt64(value):
        return int(value)


def test_all_sweep_enums_are_runtime_resolved_and_exact_13_arguments_are_used(monkeypatch) -> None:
    enum_api = _FakeEnum()
    enum_types = {
        "SweepFrame": types.SimpleNamespace(names=("Freeform", "Roadlike")),
        "SweepBlend": types.SimpleNamespace(names=("Global", "Local")),
        "SweepMiter": types.SimpleNamespace(names=("None", "Trimmed")),
        "SweepRebuild": types.SimpleNamespace(names=("None", "Rebuild")),
    }
    captured = {}
    class _Brep:
        def __init__(self, valid=True) -> None:
            self.IsValid = valid

        @staticmethod
        def CreateFromSweep(*arguments):
            captured["arguments"] = arguments
            return (valid_brep,)

    valid_brep = _Brep()

    geometry = _geometry_shell(Brep=_Brep, **enum_types)
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=geometry))
    monkeypatch.setattr(
        backend,
        "System",
        types.SimpleNamespace(Enum=enum_api, Convert=_Convert),
    )
    monkeypatch.setattr(backend, "_curve_array", lambda curves: ("typed", tuple(curves)))

    assert backend._create_sweep("rail", ("p0", "p1"), 0.001) == (valid_brep,)

    arguments = captured["arguments"]
    assert len(arguments) == 13
    assert arguments == (
        "rail",
        ("typed", ("p0", "p1")),
        _Point.Unset,
        _Point.Unset,
        0,
        _Vector.Unset,
        False,
        1,
        0,
        0.001,
        0,
        0,
        0.0,
    )
    assert [call[0] for call in enum_api.calls].count("GetNames") == 4
    assert [call[0] for call in enum_api.calls].count("GetValues") == 4
    assert [call[0] for call in enum_api.calls].count("Parse") == 4
    assert [call[0] for call in enum_api.calls].count("GetName") == 4


@pytest.mark.parametrize(
    "raw_result,code",
    [
        (None, "SWEEP_CAD_FAILURE"),
        ((), "SWEEP_CAD_FAILURE"),
        ((None,), "SWEEP_CAD_FAILURE"),
        ("TWO", "BREP_CARDINALITY_FAILURE"),
        ("INVALID", "INVALID_BREP"),
    ],
)
def test_sweep_result_failures_are_explicit(monkeypatch, raw_result, code) -> None:
    class _Brep:
        def __init__(self, valid=True) -> None:
            self.IsValid = valid

        @staticmethod
        def CreateFromSweep(*_arguments):
            if raw_result == "TWO":
                return (_Brep(), _Brep())
            if raw_result == "INVALID":
                return (_Brep(False),)
            return raw_result

    enum_type = types.SimpleNamespace(names=("Freeform", "Local", "None"))
    geometry = _geometry_shell(
        Brep=_Brep,
        SweepFrame=enum_type,
        SweepBlend=enum_type,
        SweepMiter=enum_type,
        SweepRebuild=enum_type,
    )
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=geometry))
    monkeypatch.setattr(
        backend,
        "System",
        types.SimpleNamespace(Enum=_FakeEnum(), Convert=_Convert),
    )
    monkeypatch.setattr(backend, "_curve_array", lambda curves: tuple(curves))

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._create_sweep("rail", ("p0", "p1"), 0.001)
    assert caught.value.code == code


class _Adapter:
    def __init__(self, mismatch_axis: int | None = None) -> None:
        self.mismatch_axis = mismatch_axis

    def evaluate_first_order(self, u: float, v: float):
        native = [10.0 * u, 20.0 * v]
        if self.mismatch_axis is not None:
            native[self.mismatch_axis] += 1.0
        return types.SimpleNamespace(native_uv=tuple(native))


class _Surface:
    def __init__(self, curve=None) -> None:
        self.curve = curve or _StraightCurve()
        self.iso_calls = []

    def Domain(self, axis: int):
        return _Interval(0.0, 10.0 if axis == 0 else 20.0)

    def IsoCurve(self, selector: int, fixed: float):
        self.iso_calls.append((selector, fixed))
        return self.curve


@pytest.mark.parametrize("family,expected_axis,expected_value", [("U", 1, 5.0), ("V", 0, 2.5)])
def test_preserved_native_coordinate_is_authoritative_for_each_family(
    family, expected_axis, expected_value
) -> None:
    intent = _intent(family)
    fixed, evidence = backend._fixed_native_provenance(_Surface(), intent, _Adapter())

    assert fixed == expected_value
    assert evidence["fixed_native_axis"] == expected_axis
    assert evidence["fixed_native_tolerance"] == pytest.approx(
        1e-12 * (20.0 if family == "U" else 10.0)
    )


def test_adapter_remapping_mismatch_fails_explicitly() -> None:
    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._fixed_native_provenance(_Surface(), _intent("U"), _Adapter(1))
    assert caught.value.code == "INCONSISTENT_NATIVE_PROVENANCE"


def test_exact_isocurve_selector_and_private_reverse_do_not_mutate_core(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    intent = _intent("U")
    before = intent.source_path.samples
    surface = _Surface(_StraightCurve((10.0, 5.0, 0.0), (0.0, 5.0, 0.0)))

    exact, evidence = backend._extract_exact_oriented_path(surface, intent, _Adapter())

    assert surface.iso_calls == [(0, 5.0)]
    assert evidence["raw_curve_orientation"] == "REVERSED"
    assert evidence["private_curve_reversed"] is True
    assert _point_tuple(exact.PointAtStart) == intent.sections[0].anchor_point
    assert intent.source_path.samples is before
    assert all(section.source_frame is frame for section, frame in zip(intent.sections, before))


def test_non_endpoint_two_station_path_is_legal_for_orientation_and_full_locus(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    intent = _intent_at("U", (0.2, 0.8))
    exact_source = _StraightCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))

    exact, evidence = backend._extract_exact_oriented_path(
        _Surface(exact_source), intent, _Adapter()
    )
    partial_edge = _StraightCurve((2.0, 5.0, 0.0), (8.0, 5.0, 0.0))
    full_edge = _StraightCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))
    locus, locus_evidence = backend._identify_p_locus(
        types.SimpleNamespace(Edges=(partial_edge, full_edge)),
        exact,
        intent,
        0.001,
    )

    assert evidence["raw_curve_orientation"] == "FORWARD"
    assert _point_tuple(exact.PointAtStart) == (0.0, 5.0, 0.0)
    assert locus_evidence["edge_index"] == 1
    assert _point_tuple(locus.PointAtStart) == (0.0, 5.0, 0.0)


class _MixedTangentCurve(_StraightCurve):
    def TangentAt(self, parameter: float):
        return _Vector(1.0 if parameter < 0.5 else -1.0, 0.0, 0.0)


def test_mixed_raw_tangent_signs_are_ambiguous(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    intent = _intent_at("U", (0.2, 0.8))

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._extract_exact_oriented_path(
            _Surface(_MixedTangentCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))),
            intent,
            _Adapter(),
        )
    assert caught.value.code == "AMBIGUOUS_PATH_ORIENTATION"


@pytest.mark.parametrize("mode", ["raise", "none", "invalid"])
def test_isocurve_extraction_failures_are_explicit(monkeypatch, mode) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))

    class _FailingSurface(_Surface):
        def IsoCurve(self, selector, fixed):
            if mode == "raise":
                raise TypeError("binding")
            if mode == "none":
                return None
            curve = _StraightCurve()
            curve.IsValid = False
            return curve

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._extract_exact_oriented_path(_FailingSurface(), _intent(), _Adapter())
    assert caught.value.code == "ISOCURVE_EXTRACTION_FAILURE"


def test_station_anchor_source_mismatch_is_explicit(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._extract_exact_oriented_path(
            _Surface(_StraightCurve((0.0, 0.0, 0.0), (10.0, 0.0, 0.0))),
            _intent("U"),
            _Adapter(),
        )
    assert caught.value.code == "SOURCE_PATH_MISMATCH"


def test_v_family_uses_isocurve_selector_one(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    intent = _intent("V")
    surface = _Surface(_StraightCurve((2.5, 0.0, 0.0), (2.5, 20.0, 0.0)))

    backend._extract_exact_oriented_path(surface, intent, _Adapter())

    assert surface.iso_calls == [(1, 2.5)]


def test_identifiable_p_locus_must_be_unique(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    intent = _intent()
    matching = _StraightCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))
    brep = types.SimpleNamespace(Edges=(matching, matching.DuplicateCurve()))

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._identify_p_locus(brep, matching, intent, 0.001)
    assert caught.value.code == "P_LOCUS_UNAVAILABLE"
    assert caught.value.evidence["candidate_count"] == 2


def test_p_seam_plane_uniqueness_uses_exactly_1001_samples(monkeypatch) -> None:
    monkeypatch.setattr(backend, "Rhino", types.SimpleNamespace(Geometry=_geometry_shell()))
    curve = _StraightCurve()

    crossings, _ = backend._count_sampled_plane_crossings(
        curve, (5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-9
    )

    assert crossings == 1
    assert curve.point_calls == 1001


def test_interior_rhino_binding_exception_is_not_classified_as_cad_insufficient(monkeypatch) -> None:
    monkeypatch.setattr(
        backend,
        "_interior_correspondence_record_impl",
        lambda *args: (_ for _ in ()).throw(RuntimeError("TangentAt binding failed")),
    )

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._interior_correspondence_record(
            object(), object(), _intent().sections[0], 1, 0.001
        )
    assert caught.value.code == "CORRESPONDENCE_API_BINDING_FAILURE"


def test_plane_constructor_binding_exception_is_harness_error(monkeypatch) -> None:
    class _FailingPlane:
        def __init__(self, *args):
            raise TypeError("constructor binding")

    monkeypatch.setattr(
        backend,
        "Rhino",
        types.SimpleNamespace(Geometry=_geometry_shell(Plane=_FailingPlane)),
    )

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._interior_correspondence_record(
            object(), object(), _intent().sections[0], 1, 0.001
        )
    assert caught.value.code == "CORRESPONDENCE_API_BINDING_FAILURE"


class _Plane:
    def __init__(self, origin, normal) -> None:
        self.origin = origin
        self.normal = normal
        self.IsValid = True


def _section_curve(section, *, inverted=False):
    growth = tuple(-value for value in section.growth_direction) if inverted else section.growth_direction
    top_plus = tuple(a + 6.0 * b for a, b in zip(section.bottom_plus, growth))
    top_minus = tuple(a + 6.0 * b for a, b in zip(section.bottom_minus, growth))
    return _PolylineCurve(
        _Point(*point)
        for point in (
            section.anchor_point,
            section.bottom_plus,
            top_plus,
            top_minus,
            section.bottom_minus,
            section.anchor_point,
        )
    )


def _intersection_rhino(result_factory, captured):
    class _Intersection:
        @staticmethod
        def BrepPlane(brep, plane, tolerance):
            captured["arguments"] = (brep, plane, tolerance)
            return result_factory()

    return types.SimpleNamespace(
        Geometry=_geometry_shell(
            Plane=_Plane,
            Intersect=types.SimpleNamespace(Intersection=_Intersection),
        )
    )


def test_interior_brep_plane_contract_happy_path_and_orientation_fail(monkeypatch) -> None:
    section = build_curved_rib_intent(
        SurfaceRibPath("U", 0.25, (_frame("U", 0.5),)), 4.0, 6.0, 1
    ).sections[0]
    p_locus = _StraightCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0))
    brep = object()
    captured = {}
    current = {"inverted": False}
    monkeypatch.setattr(
        backend,
        "Rhino",
        _intersection_rhino(
            lambda: (True, (_section_curve(section, inverted=current["inverted"]),), ()),
            captured,
        ),
    )

    passed = backend._interior_correspondence_record(brep, p_locus, section, 50, 0.001)
    current["inverted"] = True
    failed = backend._interior_correspondence_record(brep, p_locus, section, 50, 0.001)

    assert captured["arguments"][0] is brep
    assert isinstance(captured["arguments"][1], _Plane)
    assert captured["arguments"][2] == 0.001
    assert passed["status"] == "PASS"
    assert passed["actual_section_sample_count"] == 101
    assert passed["sampled_seam_plane_crossing_count"] == 1
    assert failed["status"] == "FAIL"
    assert failed["orientation_checks"]["growth_side_orientation_preserved"] is False


@pytest.mark.parametrize(
    "raw_result,reason",
    [
        ((False, (), ()), "BREP_PLANE_REPORTED_FAILURE"),
        ((True, (), ()), "REALIZED_SECTION_COUNT_NOT_UNIQUE"),
        ((True, (None,), ()), "REALIZED_SECTION_IS_NULL"),
        ((True, (_PolylineCurve((_Point(0, 0, 0), _Point(1, 0, 0))),), ()), "REALIZED_SECTION_IS_OPEN"),
        ((True, (_PolylineCurve((_Point(0, 0, 0), _Point(0, 0, 0))),), (_Point(0, 0, 0),)), "POINT_OR_TANGENCY_EVENTS_PRESENT"),
    ],
)
def test_interior_brep_plane_ambiguities_are_insufficient(monkeypatch, raw_result, reason) -> None:
    section = build_curved_rib_intent(
        SurfaceRibPath("U", 0.25, (_frame("U", 0.5),)), 4.0, 6.0, 1
    ).sections[0]
    monkeypatch.setattr(
        backend,
        "Rhino",
        _intersection_rhino(lambda: raw_result, {}),
    )

    record = backend._interior_correspondence_record(
        object(), _StraightCurve((0.0, 5.0, 0.0), (10.0, 5.0, 0.0)), section, 50, 0.001
    )

    assert record["status"] == "INSUFFICIENT"
    assert record["reason"] == reason


def test_sampled_correspondence_always_requests_99_interior_stations(monkeypatch) -> None:
    intent = _intent(count=2)
    validation_intent = types.SimpleNamespace(sections=(intent.sections[0],) * 101)
    calls = []
    monkeypatch.setattr(backend, "_curve_to_brep_maximum", lambda *args: 0.0)

    def record(*args):
        calls.append(args[3])
        return {"station_index": args[3], "status": "PASS"}

    monkeypatch.setattr(backend, "_interior_correspondence_record", record)

    evidence = backend._sampled_correspondence(
        object(), object(), (object(), object()), validation_intent, 0.001
    )

    assert calls == list(range(1, 100))
    assert evidence.interior_station_count == 99
    assert evidence.status == "PASS"


def test_curve_array_uses_typed_rhino_curve_array(monkeypatch) -> None:
    captured = {}

    class _ArrayFactory:
        def __class_getitem__(cls, item):
            captured["item"] = item
            return lambda values: ("typed-array", tuple(values))

    curve_type = type("Curve", (), {})
    monkeypatch.setattr(
        backend,
        "Rhino",
        types.SimpleNamespace(Geometry=types.SimpleNamespace(Curve=curve_type)),
    )
    monkeypatch.setattr(backend, "System", types.SimpleNamespace(Array=_ArrayFactory))

    assert backend._curve_array(("a", "b")) == ("typed-array", ("a", "b"))
    assert captured["item"] is curve_type


def test_operation_tolerance_is_read_from_active_document(monkeypatch) -> None:
    document = types.SimpleNamespace(ModelAbsoluteTolerance=0.0025)
    monkeypatch.setattr(
        backend,
        "Rhino",
        types.SimpleNamespace(RhinoDoc=types.SimpleNamespace(ActiveDoc=document)),
    )
    assert backend._read_operation_tolerance() == 0.0025


def test_backend_accepts_two_sections_and_preserves_core_identity(monkeypatch) -> None:
    intent = _intent(count=2)
    source_path = intent.source_path
    source_samples = source_path.samples
    brep = types.SimpleNamespace(IsValid=True)
    fidelity = backend.PathFidelityEvidence(101, 0.0, 0.0, 0.0, "PASS")
    correspondence = backend.CorrespondenceEvidence(
        "PASS", "no sampled actual-output flip/inversion observed", (0.0, 0.0), 99, ()
    )
    tolerance_reads = []
    monkeypatch.setattr(
        backend,
        "_read_operation_tolerance",
        lambda: tolerance_reads.append("read") or 0.001,
    )
    monkeypatch.setattr(backend, "RhinoSurfaceAdapter", lambda surface: "adapter")
    monkeypatch.setattr(backend, "_extract_exact_oriented_path", lambda *args: ("rail", {"family": "U"}))
    monkeypatch.setattr(backend, "_make_profile", lambda section: object())
    monkeypatch.setattr(backend, "_create_sweep", lambda *args: (brep,))
    monkeypatch.setattr(backend, "_curve_to_brep_maximum", lambda *args: 0.0)
    monkeypatch.setattr(backend, "_identify_p_locus", lambda *args: ("seam", {"edge_index": 0}))
    monkeypatch.setattr(backend, "_sampled_bidirectional_deviation", lambda *args: fidelity)
    monkeypatch.setattr(backend, "_build_validation_intent", lambda *args: intent)
    monkeypatch.setattr(backend, "_curve_closest", lambda *args: (0.0, 0.0, (0.0, 0.0, 0.0)))
    monkeypatch.setattr(backend, "_sampled_correspondence", lambda *args: correspondence)
    monkeypatch.setattr(backend, "_diagnostics", lambda *args: {"brep_count": 1})

    result = backend.RhinoCurvedRibBackend().realize(object(), intent)

    assert result.brep is brep
    assert tolerance_reads == ["read"]
    assert intent.source_path is source_path
    assert intent.source_path.samples is source_samples
    assert all(section.source_frame is frame for section, frame in zip(intent.sections, source_samples))


def test_backend_rejects_fewer_than_two_sections_before_rhino_boundary() -> None:
    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend.RhinoCurvedRibBackend().realize(object(), _intent(count=1))
    assert caught.value.code == "INSUFFICIENT_SECTION_COUNT"


def _patch_realize_until_validation(
    monkeypatch, intent, *, profile_residual=0.0, fidelity_status="PASS", correspondence_status="PASS"
):
    brep = types.SimpleNamespace(IsValid=True)
    fidelity_residual = 0.0 if fidelity_status == "PASS" else 0.01
    fidelity = backend.PathFidelityEvidence(
        101, fidelity_residual, fidelity_residual, fidelity_residual, fidelity_status
    )
    correspondence = backend.CorrespondenceEvidence(
        correspondence_status,
        "no sampled actual-output flip/inversion observed" if correspondence_status == "PASS" else "failed",
        (0.0, 0.0),
        99,
        (),
    )
    monkeypatch.setattr(backend, "_read_operation_tolerance", lambda: 0.001)
    monkeypatch.setattr(backend, "RhinoSurfaceAdapter", lambda surface: "adapter")
    monkeypatch.setattr(backend, "_extract_exact_oriented_path", lambda *args: ("rail", {}))
    monkeypatch.setattr(backend, "_make_profile", lambda section: object())
    monkeypatch.setattr(backend, "_create_sweep", lambda *args: (brep,))
    monkeypatch.setattr(backend, "_curve_to_brep_maximum", lambda *args: profile_residual)
    monkeypatch.setattr(backend, "_identify_p_locus", lambda *args: ("seam", {}))
    monkeypatch.setattr(backend, "_sampled_bidirectional_deviation", lambda *args: fidelity)
    monkeypatch.setattr(backend, "_build_validation_intent", lambda *args: intent)
    monkeypatch.setattr(backend, "_curve_closest", lambda *args: (0.0, 0.0, (0.0, 0.0, 0.0)))
    monkeypatch.setattr(backend, "_sampled_correspondence", lambda *args: correspondence)
    return brep


def test_realize_rejects_explicit_profile_incidence_failure(monkeypatch) -> None:
    intent = _intent()
    _patch_realize_until_validation(monkeypatch, intent, profile_residual=0.01)

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend.RhinoCurvedRibBackend().realize(object(), intent)
    assert caught.value.code == "PROFILE_INCIDENCE_FAILURE"


def test_realize_rejects_sampled_path_fidelity_failure(monkeypatch) -> None:
    intent = _intent()
    _patch_realize_until_validation(monkeypatch, intent, fidelity_status="FAIL")

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend.RhinoCurvedRibBackend().realize(object(), intent)
    assert caught.value.code == "PATH_FIDELITY_FAILURE"


@pytest.mark.parametrize("status", ["FAIL", "INSUFFICIENT"])
def test_realize_rejects_nonpassing_correspondence(monkeypatch, status) -> None:
    intent = _intent()
    _patch_realize_until_validation(monkeypatch, intent, correspondence_status=status)

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend.RhinoCurvedRibBackend().realize(object(), intent)
    assert caught.value.code == f"CORRESPONDENCE_{status}"


@pytest.mark.parametrize("value", [None, 0.0, -0.1, math.nan, math.inf])
def test_invalid_active_document_tolerance_fails_explicitly(monkeypatch, value) -> None:
    document = None if value is None else types.SimpleNamespace(ModelAbsoluteTolerance=value)
    monkeypatch.setattr(
        backend,
        "Rhino",
        types.SimpleNamespace(RhinoDoc=types.SimpleNamespace(ActiveDoc=document)),
    )

    with pytest.raises(backend.CurvedRibRealizationError) as caught:
        backend._read_operation_tolerance()
    assert caught.value.code == "OPERATION_TOLERANCE_UNAVAILABLE"


def test_production_module_contains_no_forbidden_fallback_or_pipeline_integration() -> None:
    source_path = PYTHON_DIR / "curved_rib_rhino_backend.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }

    assert "CreateFromLoft" not in source
    assert called_attributes.isdisjoint({"JoinBreps", "CapPlanarHoles", "Repair"})
    assert "generate_ribs" not in source
    assert "Grasshopper" not in source
