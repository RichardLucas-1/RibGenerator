"""Contract tests for the Rhino-style normalized surface adapter."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from rhino_surface_adapter import RhinoSurfaceAdapter
from surface import sample_surface


class FakeDomain:
    def __init__(self, t0: object, t1: object) -> None:
        self.T0 = t0
        self.T1 = t1


class FakePoint:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.X = x
        self.Y = y
        self.Z = z


class FakeVector(FakePoint):
    pass


DEFAULT_EVALUATION = object()


class FakeRhinoSurface:
    def __init__(
        self,
        u_domain: FakeDomain | None = None,
        v_domain: FakeDomain | None = None,
    ) -> None:
        self.domains = [
            u_domain or FakeDomain(2.0, 8.0),
            v_domain or FakeDomain(-5.0, 15.0),
        ]
        self.point_at_calls: list[tuple[float, float]] = []

    def Domain(self, index: int) -> FakeDomain:
        return self.domains[index]

    def PointAt(self, u: float, v: float) -> FakePoint:
        self.point_at_calls.append((u, v))
        return FakePoint(u, 100.0 + v, 1000.0 + 10.0 * u + v)


class FakeFirstOrderSurface(FakeRhinoSurface):
    def __init__(
        self,
        u_domain: FakeDomain | None = None,
        v_domain: FakeDomain | None = None,
        evaluation: object = DEFAULT_EVALUATION,
    ) -> None:
        super().__init__(u_domain, v_domain)
        self.evaluation = evaluation
        self.evaluate_calls: list[tuple[float, float, int]] = []

    def Evaluate(self, u: float, v: float, order: int) -> object:
        self.evaluate_calls.append((u, v, order))
        if self.evaluation is not DEFAULT_EVALUATION:
            return self.evaluation
        return (
            True,
            FakePoint(u, v, u - v),
            [FakeVector(1.0, 2.0, 3.0), FakeVector(4.0, 5.0, 6.0)],
        )


@pytest.mark.parametrize(
    ("normalized", "expected_u", "expected_v"),
    [
        (0.0, 2.0, -5.0),
        (0.5, 5.0, 5.0),
        (1.0, 8.0, 15.0),
    ],
)
def test_maps_normalized_domain_without_swapping_uv_or_xyz(
    normalized: float, expected_u: float, expected_v: float
) -> None:
    surface = FakeRhinoSurface()
    adapter = RhinoSurfaceAdapter(surface)

    point = adapter.evaluate(normalized, normalized)

    assert surface.point_at_calls == [(expected_u, expected_v)]
    assert point == (
        expected_u,
        100.0 + expected_v,
        1000.0 + 10.0 * expected_u + expected_v,
    )


def test_maps_u_and_v_independently() -> None:
    surface = FakeRhinoSurface()
    adapter = RhinoSurfaceAdapter(surface)

    point = adapter.evaluate(0.25, 0.75)

    assert surface.point_at_calls == [(3.5, 10.0)]
    assert point == (3.5, 110.0, 1045.0)


@pytest.mark.parametrize(
    ("u", "v"),
    [
        (-0.01, 0.5),
        (1.01, 0.5),
        (0.5, -0.01),
        (0.5, 1.01),
        (math.nan, 0.5),
        (math.inf, 0.5),
        (0.5, -math.inf),
        ("0.5", 0.5),
        (True, 0.5),
    ],
)
def test_rejects_invalid_normalized_parameters(u: object, v: object) -> None:
    adapter = RhinoSurfaceAdapter(FakeRhinoSurface())

    with pytest.raises(ValueError):
        adapter.evaluate(u, v)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("u_domain", "v_domain"),
    [
        (FakeDomain(2.0, 2.0), FakeDomain(-5.0, 15.0)),
        (FakeDomain(2.0, 8.0), FakeDomain(3.0, 3.0)),
        (FakeDomain(math.nan, 8.0), FakeDomain(-5.0, 15.0)),
        (FakeDomain(2.0, math.inf), FakeDomain(-5.0, 15.0)),
        (FakeDomain(2.0, 8.0), FakeDomain(-math.inf, 15.0)),
        (FakeDomain(2.0, 8.0), FakeDomain(-5.0, math.nan)),
        (FakeDomain("two", 8.0), FakeDomain(-5.0, 15.0)),
    ],
)
def test_rejects_invalid_domains(
    u_domain: FakeDomain, v_domain: FakeDomain
) -> None:
    with pytest.raises(ValueError):
        RhinoSurfaceAdapter(FakeRhinoSurface(u_domain, v_domain))


def test_freezes_domain_endpoints_during_initialization() -> None:
    surface = FakeRhinoSurface()
    adapter = RhinoSurfaceAdapter(surface)
    surface.domains[0].T0 = 100.0
    surface.domains[0].T1 = 200.0
    surface.domains[1] = FakeDomain(300.0, 400.0)

    point = adapter.evaluate(0.5, 0.5)

    assert surface.point_at_calls == [(5.0, 5.0)]
    assert point == (5.0, 105.0, 1055.0)


def test_integrates_with_core_sample_surface() -> None:
    surface = FakeRhinoSurface()
    adapter = RhinoSurfaceAdapter(surface)

    point_grid = sample_surface(adapter, 3, 5)

    assert len(point_grid) == 4
    assert all(len(row) == 6 for row in point_grid)
    assert point_grid[0][0] == (2.0, 95.0, 1015.0)
    assert point_grid[3][5] == (8.0, 115.0, 1095.0)
    assert point_grid[1][2] == (4.0, 103.0, 1043.0)


def test_first_order_preserves_uv_order_and_signed_chain_rule() -> None:
    surface = FakeFirstOrderSurface(
        FakeDomain(2.0, 8.0),
        FakeDomain(15.0, -5.0),
    )

    sample = RhinoSurfaceAdapter(surface).evaluate_first_order(0.25, 0.75)

    assert surface.evaluate_calls == [(3.5, 0.0, 1)]
    assert sample.normalized_uv == (0.25, 0.75)
    assert sample.native_uv == (3.5, 0.0)
    assert sample.point == (3.5, 0.0, 3.5)
    assert sample.du_normalized == (6.0, 12.0, 18.0)
    assert sample.dv_normalized == (-80.0, -100.0, -120.0)
    cross = (
        sample.du_normalized[1] * sample.dv_normalized[2]
        - sample.du_normalized[2] * sample.dv_normalized[1],
        sample.du_normalized[2] * sample.dv_normalized[0]
        - sample.du_normalized[0] * sample.dv_normalized[2],
        sample.du_normalized[0] * sample.dv_normalized[1]
        - sample.du_normalized[1] * sample.dv_normalized[0],
    )
    cross_length = math.sqrt(sum(value * value for value in cross))
    assert sample.parametric_normal == pytest.approx(
        tuple(value / cross_length for value in cross)
    )


class ReparameterizedSurface(FakeRhinoSurface):
    def Evaluate(self, u: float, v: float, order: int) -> object:
        u_span = self.domains[0].T1 - self.domains[0].T0
        v_span = self.domains[1].T1 - self.domains[1].T0
        normalized_u = (u - self.domains[0].T0) / u_span
        normalized_v = (v - self.domains[1].T0) / v_span
        return (
            True,
            FakePoint(
                2.0 * normalized_u,
                3.0 * normalized_v,
                normalized_u - 2.0 * normalized_v,
            ),
            [
                FakeVector(2.0 / u_span, 0.0, 1.0 / u_span),
                FakeVector(0.0, 3.0 / v_span, -2.0 / v_span),
            ],
        )


def test_first_order_is_invariant_under_native_reparameterization() -> None:
    surfaces = [
        ReparameterizedSurface(FakeDomain(0.0, 1.0), FakeDomain(0.0, 1.0)),
        ReparameterizedSurface(FakeDomain(2.0, 8.0), FakeDomain(15.0, -5.0)),
    ]

    samples = [
        RhinoSurfaceAdapter(surface).evaluate_first_order(0.25, 0.75)
        for surface in surfaces
    ]

    assert samples[0].point == pytest.approx(samples[1].point)
    assert samples[0].du_normalized == pytest.approx(samples[1].du_normalized)
    assert samples[0].dv_normalized == pytest.approx(samples[1].dv_normalized)
    assert samples[0].parametric_normal == pytest.approx(
        samples[1].parametric_normal
    )


def test_first_order_normal_follows_uv_order_without_world_axis_correction() -> None:
    surface = FakeFirstOrderSurface(
        evaluation=(
            True,
            FakePoint(0.0, 0.0, 0.0),
            [FakeVector(1.0, 0.0, 0.0), FakeVector(0.0, -1.0, 0.0)],
        )
    )

    sample = RhinoSurfaceAdapter(surface).evaluate_first_order(0.5, 0.5)

    assert sample.parametric_normal == (0.0, 0.0, -1.0)
    assert math.sqrt(sum(value * value for value in sample.parametric_normal)) == 1.0


def test_missing_first_order_api_does_not_break_legacy_adapter() -> None:
    adapter = RhinoSurfaceAdapter(FakeRhinoSurface())

    assert adapter.evaluate(0.25, 0.75) == (3.5, 110.0, 1045.0)
    with pytest.raises(ValueError, match="Evaluate"):
        adapter.evaluate_first_order(0.25, 0.75)


@pytest.mark.parametrize(
    ("evaluation", "message"),
    [
        (
            (False, FakePoint(0.0, 0.0, 0.0), [FakeVector(1, 0, 0), FakeVector(0, 1, 0)]),
            "reported failure",
        ),
        (None, "malformed result"),
        (
            (True, FakePoint(math.nan, 0, 0), [FakeVector(1, 0, 0), FakeVector(0, 1, 0)]),
            "evaluated point",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(math.inf, 0, 0), FakeVector(0, 1, 0)]),
            "native U derivative",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(0, 0, 0), FakeVector(0, 1, 0)]),
            "du_normalized",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(1e-13, 0, 0), FakeVector(0, 1, 0)]),
            "du_normalized",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(1, 0, 0), FakeVector(0, 0, 0)]),
            "dv_normalized",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(1, 0, 0), FakeVector(2, 0, 0)]),
            "degenerate",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(1, 0, 0), FakeVector(1, 1e-13, 0)]),
            "degenerate",
        ),
        (
            (True, FakePoint(0, 0, 0), [FakeVector(1, 0, 0)]),
            "fewer than two derivatives",
        ),
    ],
)
def test_first_order_rejects_failed_invalid_or_degenerate_results(
    evaluation: object, message: str
) -> None:
    surface = FakeFirstOrderSurface(evaluation=evaluation)

    with pytest.raises(RuntimeError, match=message):
        RhinoSurfaceAdapter(surface).evaluate_first_order(0.5, 0.5)


def test_first_order_rejects_non_finite_derivative_after_span_scaling() -> None:
    surface = FakeFirstOrderSurface(
        FakeDomain(0.0, 1e308),
        FakeDomain(0.0, 1.0),
        evaluation=(
            True,
            FakePoint(0.0, 0.0, 0.0),
            [FakeVector(2.0, 0.0, 0.0), FakeVector(0.0, 1.0, 0.0)],
        ),
    )

    with pytest.raises(RuntimeError, match="du_normalized"):
        RhinoSurfaceAdapter(surface).evaluate_first_order(0.5, 0.5)


def test_first_order_accepts_regular_values_above_degeneracy_thresholds() -> None:
    surface = FakeFirstOrderSurface(
        evaluation=(
            True,
            FakePoint(0.0, 0.0, 0.0),
            [FakeVector(2e-12, 0.0, 0.0), FakeVector(0.0, 2e-12, 0.0)],
        )
    )

    sample = RhinoSurfaceAdapter(surface).evaluate_first_order(0.5, 0.5)

    assert sample.parametric_normal == (0.0, 0.0, 1.0)
