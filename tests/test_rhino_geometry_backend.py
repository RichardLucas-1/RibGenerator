"""CPython contract tests for the Rhino GeometryBackend V0.3-B2 subset."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SOURCE = PROJECT_ROOT / "python"
if str(PYTHON_SOURCE) not in sys.path:
    sys.path.insert(0, str(PYTHON_SOURCE))

from geometry import GeometryBackend


class FakePoint3d:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.X, self.Y, self.Z = x, y, z


class FakeVector3d:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.X, self.Y, self.Z = x, y, z


class FakeBoundingBox:
    def __init__(
        self,
        minimum: tuple[float, float, float] = (-1.0, -2.0, -3.0),
        maximum: tuple[float, float, float] = (4.0, 5.0, 6.0),
        valid: bool = True,
    ) -> None:
        self.Min = FakePoint3d(*minimum)
        self.Max = FakePoint3d(*maximum)
        self.IsValid = valid


class FakeGeometryBase:
    def __init__(self, name: str, duplicate_result: object = ...) -> None:
        self.name = name
        self.duplicate_result = duplicate_result
        self.events: list[str] = []
        self.transforms: list[object] = []
        self.transform_result = True
        self.IsValid = True
        self.bounding_box = FakeBoundingBox()

    def Duplicate(self) -> object:
        self.events.append("duplicate")
        if self.duplicate_result is not ...:
            return self.duplicate_result
        duplicate = FakeGeometryBase(f"{self.name}-copy")
        duplicate.events = self.events
        return duplicate

    def Transform(self, transform: object) -> bool:
        self.events.append("transform")
        self.transforms.append(transform)
        return self.transform_result

    def GetBoundingBox(self, accurate: bool) -> FakeBoundingBox:
        assert accurate is True
        return self.bounding_box


class FakeCurve(FakeGeometryBase):
    pass


class FakeSurface(FakeGeometryBase):
    extrusion_result: object = ...
    extrusion_calls: list[tuple[FakeCurve, FakeVector3d]] = []

    @staticmethod
    def CreateExtrusion(
        curve: FakeCurve, direction: FakeVector3d
    ) -> object:
        FakeSurface.extrusion_calls.append((curve, direction))
        if FakeSurface.extrusion_result is ...:
            return FakeSurface("curve-extrusion")
        return FakeSurface.extrusion_result


class FakePolylineCurve(FakeCurve):
    fail = False

    def __init__(self, points: list[FakePoint3d]) -> None:
        if self.fail:
            raise ValueError("simulated Rhino failure")
        super().__init__("polyline")
        self.points = list(points)


class FakeLineCurve(FakeCurve):
    instances: list["FakeLineCurve"] = []

    def __init__(self, start: FakePoint3d, end: FakePoint3d) -> None:
        super().__init__("extrusion-path")
        self.StartPoint = start
        self.EndPoint = end
        self.instances.append(self)


class FakeFace:
    extrusion_result: object = ...
    extrusion_calls: list[tuple[FakeLineCurve, bool]] = []

    def CreateExtrusion(self, path_curve: FakeLineCurve, cap: bool) -> object:
        self.extrusion_calls.append((path_curve, cap))
        if self.extrusion_result is ...:
            return FakeBrep("surface-extrusion", face_count=4, edge_count=8)
        return self.extrusion_result


class FakeFaceList(list[FakeFace]):
    @property
    def Count(self) -> int:
        return len(self)


class FakeEdgeList(list[object]):
    @property
    def Count(self) -> int:
        return len(self)


class FakeBrep(FakeGeometryBase):
    create_from_surface_result: object = ...
    create_from_surface_calls: list[FakeSurface] = []

    def __init__(
        self,
        name: str,
        face_count: int = 1,
        edge_count: int = 4,
        is_solid: bool = False,
    ) -> None:
        super().__init__(name)
        self.Faces = FakeFaceList(FakeFace() for _ in range(face_count))
        self.Edges = FakeEdgeList(object() for _ in range(edge_count))
        self.IsSolid = is_solid

    @staticmethod
    def CreateFromSurface(surface: FakeSurface) -> object:
        FakeBrep.create_from_surface_calls.append(surface)
        if FakeBrep.create_from_surface_result is ...:
            return FakeBrep("surface-brep")
        return FakeBrep.create_from_surface_result


class FakeTransform:
    @staticmethod
    def Translation(vector: FakeVector3d) -> object:
        return SimpleNamespace(vector=vector)


@pytest.fixture
def backend_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    fake_rhino = ModuleType("Rhino")
    fake_rhino.Geometry = SimpleNamespace(
        GeometryBase=FakeGeometryBase,
        Curve=FakeCurve,
        Surface=FakeSurface,
        Brep=FakeBrep,
        Point3d=FakePoint3d,
        Vector3d=FakeVector3d,
        PolylineCurve=FakePolylineCurve,
        LineCurve=FakeLineCurve,
        Transform=FakeTransform,
    )
    monkeypatch.setitem(sys.modules, "Rhino", fake_rhino)
    sys.modules.pop("rhino_geometry_backend", None)
    FakePolylineCurve.fail = False
    FakeSurface.extrusion_result = ...
    FakeSurface.extrusion_calls = []
    FakeBrep.create_from_surface_result = ...
    FakeBrep.create_from_surface_calls = []
    FakeFace.extrusion_result = ...
    FakeFace.extrusion_calls = []
    FakeLineCurve.instances = []
    module = importlib.import_module("rhino_geometry_backend")
    yield module
    sys.modules.pop("rhino_geometry_backend", None)


def test_satisfies_frozen_geometry_backend_protocol(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()

    assert isinstance(backend, GeometryBackend)


def test_make_polyline_preserves_point_coordinate_order(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()

    polyline = backend.make_polyline(
        ((1.0, 2.0, 3.0), (-4.0, 5.5, 6.25), (7.0, 8.0, 9.0))
    )

    assert [(point.X, point.Y, point.Z) for point in polyline.points] == [
        (1.0, 2.0, 3.0),
        (-4.0, 5.5, 6.25),
        (7.0, 8.0, 9.0),
    ]


def test_make_polyline_reports_rhino_failure(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    FakePolylineCurve.fail = True

    with pytest.raises(RuntimeError, match="failed to create"):
        backend.make_polyline(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))


def test_make_polyline_rejects_too_few_points(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()

    with pytest.raises(ValueError, match="at least two"):
        backend.make_polyline(((0.0, 0.0, 0.0),))


def test_translate_duplicates_before_transform_and_preserves_input(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    original = FakeGeometryBase("source")

    translated = backend.translate(original, (11.0, -12.5, 13.25))

    assert translated is not original
    assert original.events == ["duplicate", "transform"]
    assert original.transforms == []
    assert len(translated.transforms) == 1
    vector = translated.transforms[0].vector
    assert (vector.X, vector.Y, vector.Z) == (11.0, -12.5, 13.25)


def test_translate_reports_duplicate_failure(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    original = FakeGeometryBase("source", duplicate_result=None)

    with pytest.raises(RuntimeError, match="returned no geometry"):
        backend.translate(original, (1.0, 2.0, 3.0))


def test_translate_reports_transform_failure(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    rejected_copy = FakeGeometryBase("copy")
    rejected_copy.transform_result = False
    original = FakeGeometryBase("source", duplicate_result=rejected_copy)

    with pytest.raises(RuntimeError, match="rejected"):
        backend.translate(original, (1.0, 2.0, 3.0))

    assert original.transforms == []
    assert len(rejected_copy.transforms) == 1


def test_inspect_returns_minimal_plain_mapping(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    geometry = FakeGeometryBase("source")

    assert backend.inspect(geometry) == {
        "geometry_type": "FakeGeometryBase",
        "valid": True,
        "bounding_box_valid": True,
        "bounding_box_min": (-1.0, -2.0, -3.0),
        "bounding_box_max": (4.0, 5.0, 6.0),
    }


def test_extrude_curve_dispatches_to_surface_create_extrusion(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    curve = FakeCurve("centerline")

    result = backend.extrude(curve, (0.0, 0.0, 10.0))

    assert isinstance(result, FakeSurface)
    assert len(FakeSurface.extrusion_calls) == 1
    called_curve, vector = FakeSurface.extrusion_calls[0]
    assert called_curve is curve
    assert (vector.X, vector.Y, vector.Z) == (0.0, 0.0, 10.0)


def test_extrude_surface_builds_vector_path_and_uses_cap_false(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    surface = FakeSurface("height-surface")

    result = backend.extrude(surface, (-2.5, 4.0, 6.5))

    assert isinstance(result, FakeBrep)
    assert FakeBrep.create_from_surface_calls == [surface]
    assert len(FakeFace.extrusion_calls) == 1
    path_curve, cap = FakeFace.extrusion_calls[0]
    assert (
        path_curve.StartPoint.X,
        path_curve.StartPoint.Y,
        path_curve.StartPoint.Z,
    ) == (0.0, 0.0, 0.0)
    assert (
        path_curve.EndPoint.X,
        path_curve.EndPoint.Y,
        path_curve.EndPoint.Z,
    ) == (-2.5, 4.0, 6.5)
    assert cap is False


def test_curve_extrusion_reports_none(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    FakeSurface.extrusion_result = None

    with pytest.raises(RuntimeError, match="returned no surface"):
        backend.extrude(FakeCurve("centerline"), (0.0, 0.0, 10.0))


def test_curve_extrusion_rejects_invalid_surface(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    invalid_surface = FakeSurface("invalid")
    invalid_surface.IsValid = False
    FakeSurface.extrusion_result = invalid_surface

    with pytest.raises(RuntimeError, match="invalid surface"):
        backend.extrude(FakeCurve("centerline"), (0.0, 0.0, 10.0))


def test_surface_conversion_reports_none(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    FakeBrep.create_from_surface_result = None

    with pytest.raises(RuntimeError, match="returned no Brep from the surface"):
        backend.extrude(FakeSurface("height-surface"), (0.0, 4.0, 0.0))


def test_surface_conversion_requires_one_valid_face_brep(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    invalid_brep = FakeBrep("invalid")
    invalid_brep.IsValid = False
    FakeBrep.create_from_surface_result = invalid_brep

    with pytest.raises(RuntimeError, match="invalid Brep"):
        backend.extrude(FakeSurface("height-surface"), (0.0, 4.0, 0.0))

    FakeBrep.create_from_surface_result = FakeBrep("two-faces", face_count=2)
    with pytest.raises(RuntimeError, match="exactly one BrepFace"):
        backend.extrude(FakeSurface("height-surface"), (0.0, 4.0, 0.0))


def test_surface_extrusion_reports_none(backend_module: ModuleType) -> None:
    backend = backend_module.RhinoGeometryBackend()
    FakeFace.extrusion_result = None

    with pytest.raises(RuntimeError, match="returned no Brep from surface extrusion"):
        backend.extrude(FakeSurface("height-surface"), (4.0, 0.0, 0.0))


def test_surface_extrusion_rejects_invalid_brep(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    invalid_result = FakeBrep("invalid-result")
    invalid_result.IsValid = False
    FakeFace.extrusion_result = invalid_result

    with pytest.raises(RuntimeError, match="invalid Brep"):
        backend.extrude(FakeSurface("height-surface"), (4.0, 0.0, 0.0))


def test_extrude_rejects_unsupported_geometry_type(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()

    with pytest.raises(TypeError, match="only Rhino.Geometry.Curve or"):
        backend.extrude(FakeBrep("unsupported"), (4.0, 0.0, 0.0))


def test_inspect_brep_adds_plain_topology_diagnostics(
    backend_module: ModuleType,
) -> None:
    backend = backend_module.RhinoGeometryBackend()
    brep = FakeBrep("result", face_count=5, edge_count=12, is_solid=False)
    brep.bounding_box = FakeBoundingBox(
        minimum=(1.0, 2.0, 3.0),
        maximum=(11.0, 12.0, 13.0),
    )

    diagnostics = backend.inspect(brep)

    assert diagnostics == {
        "geometry_type": "FakeBrep",
        "valid": True,
        "bounding_box_valid": True,
        "bounding_box_min": (1.0, 2.0, 3.0),
        "bounding_box_max": (11.0, 12.0, 13.0),
        "face_count": 5,
        "edge_count": 12,
        "is_solid": False,
    }
