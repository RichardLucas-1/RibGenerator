"""Pure-Core contract tests for V0.4-C ordered surface rib paths."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import math
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import surface_rib_path as path_module
from rib import build_centerlines
from rib_local_frame import RibLocalFrameSample, build_rib_local_frame
from surface import sample_surface
from surface_differential import SurfaceFirstOrderSample
from surface_rib_path import SurfaceRibPath, build_surface_rib_paths


class PlaneEvaluator:
    """Asymmetric normalized plane implementing both old and new Core seams."""

    def __init__(self) -> None:
        self.first_order_calls: list[tuple[float, float]] = []

    def evaluate(self, u: float, v: float):
        return 2.0 + 6.0 * u, -5.0 + 20.0 * v, 0.0

    def evaluate_first_order(self, u: float, v: float) -> SurfaceFirstOrderSample:
        self.first_order_calls.append((u, v))
        return SurfaceFirstOrderSample(
            normalized_uv=(u, v),
            native_uv=(2.0 + 6.0 * u, -5.0 + 20.0 * v),
            point=self.evaluate(u, v),
            du_normalized=(6.0, 0.0, 0.0),
            dv_normalized=(0.0, 20.0, 0.0),
            parametric_normal=(0.0, 0.0, 1.0),
        )


def _frame(family: str, u: float, v: float) -> RibLocalFrameSample:
    sample = SurfaceFirstOrderSample(
        normalized_uv=(u, v),
        native_uv=(u, v),
        point=(u, v, 0.0),
        du_normalized=(1.0, 0.0, 0.0),
        dv_normalized=(0.0, 1.0, 0.0),
        parametric_normal=(0.0, 0.0, 1.0),
    )
    return build_rib_local_frame(sample, family)  # type: ignore[arg-type]


def _path(family: str, fixed: float, varying=(0.0, 1.0)) -> SurfaceRibPath:
    frames = tuple(
        _frame(family, value, fixed) if family == "U" else _frame(family, fixed, value)
        for value in varying
    )
    return SurfaceRibPath(family, fixed, frames)  # type: ignore[arg-type]


def test_asymmetric_compatibility_lattice_has_exact_layout_order_and_counts() -> None:
    evaluator = PlaneEvaluator()

    u_paths, v_paths = build_surface_rib_paths(evaluator, u_count=3, v_count=5)

    assert isinstance(u_paths, tuple) and isinstance(v_paths, tuple)
    assert len(u_paths) == 6
    assert len(v_paths) == 4
    assert [path.fixed_normalized_parameter for path in u_paths] == pytest.approx(
        [0.0, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1.0]
    )
    assert [path.fixed_normalized_parameter for path in v_paths] == pytest.approx(
        [0.0, 1 / 3, 2 / 3, 1.0]
    )
    assert all(len(path.samples) == 4 for path in u_paths)
    assert all(len(path.samples) == 6 for path in v_paths)
    assert all(
        [sample.normalized_uv[0] for sample in path.samples]
        == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
        for path in u_paths
    )
    assert all(
        [sample.normalized_uv[1] for sample in path.samples]
        == pytest.approx([0.0, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1.0])
        for path in v_paths
    )
    assert len({sample.normalized_uv for path in u_paths for sample in path.samples}) == 24
    assert sum(len(path.samples) for path in (*u_paths, *v_paths)) == 48
    assert len((*u_paths, *v_paths)) == 10
    assert len(evaluator.first_order_calls) == 24
    assert len(set(evaluator.first_order_calls)) == 24


def test_nominal_path_semantics_do_not_depend_on_count_density_or_index() -> None:
    coarse_u_paths, _ = build_surface_rib_paths(PlaneEvaluator(), 2, 2)
    dense_u_paths, _ = build_surface_rib_paths(PlaneEvaluator(), 4, 4)
    coarse = coarse_u_paths[1]
    dense = dense_u_paths[2]

    assert (coarse.family, coarse.fixed_normalized_parameter) == (
        dense.family,
        dense.fixed_normalized_parameter,
    ) == ("U", 0.5)
    assert len(coarse.samples) == 3
    assert len(dense.samples) == 5
    assert coarse_u_paths.index(coarse) != dense_u_paths.index(dense)


def test_shared_uv_site_preserves_provenance_and_family_specific_s0_signs() -> None:
    u_paths, v_paths = build_surface_rib_paths(PlaneEvaluator(), 3, 5)
    u_frame = u_paths[4].samples[2]
    v_frame = v_paths[2].samples[4]

    assert u_frame.normalized_uv == v_frame.normalized_uv == (2 / 3, 4 / 5)
    assert u_frame.native_uv == v_frame.native_uv
    assert u_frame.point == v_frame.point
    assert u_frame.parametric_normal == v_frame.parametric_normal == (0.0, 0.0, 1.0)
    assert (u_frame.tangent, u_frame.width_axis) == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )
    assert (v_frame.tangent, v_frame.width_axis) == (
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
    )


def test_every_path_frame_equals_the_frozen_v04_b_boundary() -> None:
    evaluator = PlaneEvaluator()
    u_paths, v_paths = build_surface_rib_paths(evaluator, 3, 5)

    for path in (*u_paths, *v_paths):
        for frame in path.samples:
            expected_sample = PlaneEvaluator().evaluate_first_order(*frame.normalized_uv)
            assert frame == build_rib_local_frame(expected_sample, path.family)


def test_flat_points_and_order_match_legacy_grid_centerlines() -> None:
    evaluator = PlaneEvaluator()
    legacy_u, legacy_v = build_centerlines(sample_surface(evaluator, 3, 5))
    u_paths, v_paths = build_surface_rib_paths(evaluator, 3, 5)

    assert [[sample.point for sample in path.samples] for path in u_paths] == legacy_u
    assert [[sample.point for sample in path.samples] for path in v_paths] == legacy_v


def test_surface_rib_path_is_immutable_and_preserves_frame_objects_and_order() -> None:
    frames = (_frame("U", 0.0, 0.25), _frame("U", 0.7, 0.25))
    path = SurfaceRibPath("U", 0.25, frames)

    assert path.samples is frames
    assert path.samples[0] is frames[0]
    with pytest.raises(FrozenInstanceError):
        path.samples = ()  # type: ignore[misc]


@pytest.mark.parametrize("family", [None, "u", "W", 1])
def test_path_rejects_unsupported_family(family: object) -> None:
    with pytest.raises(ValueError, match="family"):
        SurfaceRibPath(family, 0.25, ())  # type: ignore[arg-type]


@pytest.mark.parametrize("fixed", [True, -0.1, 1.1, math.nan, math.inf, "0.5"])
def test_path_rejects_invalid_fixed_parameter(fixed: object) -> None:
    with pytest.raises(ValueError, match="fixed_normalized_parameter"):
        SurfaceRibPath("U", fixed, ())  # type: ignore[arg-type]


def test_path_rejects_mutable_or_non_frame_samples() -> None:
    with pytest.raises(ValueError, match="immutable tuple"):
        SurfaceRibPath("U", 0.0, [])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RibLocalFrameSample"):
        SurfaceRibPath("U", 0.0, (object(),))  # type: ignore[arg-type]


def test_path_rejects_family_mismatch_and_off_path_uv() -> None:
    with pytest.raises(ValueError, match="does not match"):
        SurfaceRibPath("U", 0.25, (_frame("V", 0.0, 0.25),))
    with pytest.raises(ValueError, match="does not lie"):
        SurfaceRibPath("U", 0.25, (_frame("U", 0.0, 0.5),))


@pytest.mark.parametrize("varying", [(0.0, 0.5, 0.5), (0.0, 0.75, 0.25)])
def test_path_rejects_duplicate_or_reversed_varying_coordinates(varying) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        _path("U", 0.25, varying)


def test_path_rejects_invalid_sample_uv_without_repair() -> None:
    frame = replace(_frame("U", 0.0, 0.25), normalized_uv=(math.nan, 0.25))
    with pytest.raises(ValueError, match="normalized U"):
        SurfaceRibPath("U", 0.25, (frame,))


def test_collection_layer_rejects_wrong_family_and_nonincreasing_placement() -> None:
    with pytest.raises(ValueError, match="expected 'U'"):
        path_module._validate_path_collection((_path("V", 0.0),), "U")
    with pytest.raises(ValueError, match="strictly increasing"):
        path_module._validate_path_collection(
            (_path("U", 0.5), _path("U", 0.25)), "U"
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        path_module._validate_path_collection(
            (_path("V", 0.5), _path("V", 0.5)), "V"
        )


@pytest.mark.parametrize("name", ["u_count", "v_count"])
@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5, None])
def test_builder_rejects_invalid_v03_compatible_counts(name: str, invalid: object) -> None:
    counts = {"u_count": 2, "v_count": 2, name: invalid}
    with pytest.raises(ValueError, match=rf"{name} must be an integer >= 1"):
        build_surface_rib_paths(PlaneEvaluator(), **counts)  # type: ignore[arg-type]


def test_builder_rejects_internal_compatibility_sample_count_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_path_type = path_module.SurfaceRibPath

    class TruncatedUPath(real_path_type):
        """Test-only fault: corrupt a valid U path after Layer A validation."""

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.family == "U":
                object.__setattr__(self, "samples", self.samples[:-1])

    monkeypatch.setattr(path_module, "SurfaceRibPath", TruncatedUPath)

    with pytest.raises(
        RuntimeError, match="internal U-path compatibility-lattice invariant failed"
    ):
        path_module.build_surface_rib_paths(PlaneEvaluator(), u_count=3, v_count=5)


@pytest.mark.parametrize("surface", [None, object()])
def test_builder_requires_first_order_surface_seam(surface: object) -> None:
    with pytest.raises(ValueError, match="surface|evaluate_first_order"):
        build_surface_rib_paths(surface, 1, 1)


def test_evaluation_failure_is_fail_fast_and_returns_no_partial_paths() -> None:
    class FailingEvaluator(PlaneEvaluator):
        def evaluate_first_order(self, u: float, v: float) -> SurfaceFirstOrderSample:
            if (u, v) == (0.5, 0.5):
                raise RuntimeError("synthetic evaluation failure")
            return super().evaluate_first_order(u, v)

    evaluator = FailingEvaluator()
    with pytest.raises(RuntimeError, match="synthetic evaluation failure"):
        build_surface_rib_paths(evaluator, 2, 2)
    assert evaluator.first_order_calls == [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.5, 0.0)]


def test_frame_failure_is_fail_fast_without_fallback_or_skipping() -> None:
    class DegenerateEvaluator(PlaneEvaluator):
        def evaluate_first_order(self, u: float, v: float) -> SurfaceFirstOrderSample:
            sample = super().evaluate_first_order(u, v)
            if (u, v) == (0.5, 0.5):
                return replace(sample, du_normalized=(0.0, 0.0, 0.0))
            return sample

    evaluator = DegenerateEvaluator()
    with pytest.raises(ValueError, match="du_normalized.*degenerate"):
        build_surface_rib_paths(evaluator, 2, 2)
    assert evaluator.first_order_calls[-1] == (0.5, 0.5)


def test_core_module_has_no_rhino_grasshopper_or_later_geometry_dependencies() -> None:
    source = (PYTHON_DIR / "surface_rib_path.py").read_text(encoding="utf-8")
    assert "import Rhino" not in source
    assert "import Grasshopper" not in source
    assert "IsoCurve" not in source
    for forbidden in ("Sweep", "Loft", "Boolean", "RMF", "Bishop"):
        assert forbidden not in source
