"""Pure-Core contract tests for V0.4-B pointwise rib frames."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from rib_local_frame import RibLocalFrameSample, build_rib_local_frame
from surface_differential import SurfaceFirstOrderSample


def _sample(
    *,
    du=(6.0, 0.0, 0.0),
    dv=(0.0, 11.0, 0.0),
    normal=(0.0, 0.0, 1.0),
    normalized_uv=(0.25, 0.75),
    native_uv=(3.5, 10.0),
    point=(4.0, 5.0, 6.0),
) -> SurfaceFirstOrderSample:
    return SurfaceFirstOrderSample(
        normalized_uv=normalized_uv,
        native_uv=native_uv,
        point=point,
        du_normalized=du,
        dv_normalized=dv,
        parametric_normal=normal,
    )


def _dot(left, right) -> float:
    return sum(a * b for a, b in zip(left, right))


def _cross(left, right):
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _unit(vector):
    length = math.hypot(*vector)
    return tuple(value / length for value in vector)


def test_s0_frames_preserve_increasing_family_direction_and_frozen_signs() -> None:
    sample = _sample()

    u_frame = build_rib_local_frame(sample, "U")
    v_frame = build_rib_local_frame(sample, "V")

    assert (u_frame.tangent, u_frame.width_axis, u_frame.parametric_normal) == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    assert (v_frame.tangent, v_frame.width_axis, v_frame.parametric_normal) == (
        (0.0, 1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def test_result_is_immutable_and_preserves_sample_provenance() -> None:
    sample = _sample()
    frame = build_rib_local_frame(sample, "U")

    assert isinstance(frame, RibLocalFrameSample)
    assert frame.family == "U"
    assert frame.normalized_uv is sample.normalized_uv
    assert frame.native_uv is sample.native_uv
    assert frame.point is sample.point
    assert frame.parametric_normal == sample.parametric_normal
    with pytest.raises(FrozenInstanceError):
        frame.tangent = (0.0, 1.0, 0.0)  # type: ignore[misc]


def test_result_freezes_mutable_source_normal_as_float_tuple() -> None:
    source_normal = [0, 0, 1]
    sample = _sample(normal=source_normal)

    frame = build_rib_local_frame(sample, "U")
    source_normal[2] = -1

    assert frame.parametric_normal == (0.0, 0.0, 1.0)
    assert isinstance(frame.parametric_normal, tuple)


def test_nonorthogonal_derivatives_do_not_define_width_axes() -> None:
    sample = _sample(du=(3.0, 0.0, 0.0), dv=(2.0, 4.0, 0.0))
    u_frame = build_rib_local_frame(sample, "U")
    v_frame = build_rib_local_frame(sample, "V")

    assert u_frame.width_axis != pytest.approx(_unit(sample.dv_normalized))
    assert v_frame.width_axis != pytest.approx(_unit(sample.du_normalized))
    for frame in (u_frame, v_frame):
        assert math.hypot(*frame.tangent) == pytest.approx(1.0)
        assert math.hypot(*frame.width_axis) == pytest.approx(1.0)
        assert _dot(frame.tangent, frame.width_axis) == pytest.approx(0.0)
        assert _dot(frame.width_axis, frame.parametric_normal) == pytest.approx(0.0)
        assert _cross(frame.tangent, frame.width_axis) == pytest.approx(
            frame.parametric_normal
        )


@pytest.mark.parametrize("family", ["U", "V"])
def test_positive_selected_derivative_scaling_does_not_change_frame(family) -> None:
    baseline = build_rib_local_frame(_sample(), family)
    scaled = build_rib_local_frame(
        _sample(du=(60.0, 0.0, 0.0), dv=(0.0, 0.11, 0.0)), family
    )

    assert scaled.tangent == pytest.approx(baseline.tangent)
    assert scaled.width_axis == pytest.approx(baseline.width_axis)
    assert scaled.parametric_normal == baseline.parametric_normal


def test_parametric_normal_is_preserved_without_world_axis_correction() -> None:
    sample = _sample(
        du=(4.0, 0.0, 0.0),
        dv=(0.0, 0.0, 7.0),
        normal=(0.0, -1.0, 0.0),
    )

    frame = build_rib_local_frame(sample, "U")

    assert frame.parametric_normal == sample.parametric_normal
    assert frame.parametric_normal == (0.0, -1.0, 0.0)
    assert _cross(frame.tangent, frame.width_axis) == frame.parametric_normal


@pytest.mark.parametrize("sample", [None, object(), {"du_normalized": (1, 0, 0)}])
def test_non_surface_first_order_sample_fails_explicitly(sample) -> None:
    with pytest.raises(TypeError, match="sample must be a SurfaceFirstOrderSample"):
        build_rib_local_frame(sample, "U")  # type: ignore[arg-type]


@pytest.mark.parametrize("family", [None, "u", "V ", "W", 1])
def test_invalid_family_fails_explicitly(family) -> None:
    with pytest.raises(ValueError, match="family"):
        build_rib_local_frame(_sample(), family)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "family, du, dv",
    [
        ("U", (math.nan, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ("U", (math.inf, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ("V", (1.0, 0.0, 0.0), (0.0, math.nan, 0.0)),
        ("V", (1.0, 0.0, 0.0), (0.0, math.inf, 0.0)),
    ],
)
def test_nonfinite_selected_derivative_fails_explicitly(family, du, dv) -> None:
    with pytest.raises(ValueError, match="normalized"):
        build_rib_local_frame(_sample(du=du, dv=dv), family)


@pytest.mark.parametrize(
    "family, du, dv",
    [
        ("U", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ("U", (1e-13, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ("V", (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("V", (1.0, 0.0, 0.0), (0.0, 1e-13, 0.0)),
    ],
)
def test_degenerate_selected_derivative_fails_explicitly(family, du, dv) -> None:
    with pytest.raises(ValueError, match="degenerate"):
        build_rib_local_frame(_sample(du=du, dv=dv), family)


def test_vector_length_tolerance_boundary_is_explicit() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        build_rib_local_frame(_sample(du=(1e-12, 0.0, 0.0)), "U")

    frame = build_rib_local_frame(_sample(du=(1.01e-12, 0.0, 0.0)), "U")
    assert frame.tangent == (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "normal",
    [
        (math.nan, 0.0, 1.0),
        (0.0, math.inf, 1.0),
        (0.0, 0.0, 2.0),
        (math.sqrt(0.5), 0.0, math.sqrt(0.5)),
    ],
)
def test_invalid_parametric_normal_fails_without_repair(normal) -> None:
    with pytest.raises(ValueError, match="parametric-normal|parametric_normal|orthogonality"):
        build_rib_local_frame(_sample(normal=normal), "U")


def test_degenerate_normal_cross_tangent_fails_explicitly() -> None:
    with pytest.raises(ValueError, match=r"parametric_normal x tangent.*degenerate"):
        build_rib_local_frame(_sample(normal=(1.0, 0.0, 0.0)), "U")


def test_unit_and_alignment_tolerance_boundaries_are_explicit() -> None:
    accepted_normal = (5e-10, 0.0, math.sqrt(1.0 - (5e-10) ** 2))
    frame = build_rib_local_frame(_sample(normal=accepted_normal), "U")
    assert frame.parametric_normal == accepted_normal

    rejected_alignment = (2e-9, 0.0, math.sqrt(1.0 - (2e-9) ** 2))
    with pytest.raises(ValueError, match="orthogonality"):
        build_rib_local_frame(_sample(normal=rejected_alignment), "U")

    with pytest.raises(ValueError, match="unit length"):
        build_rib_local_frame(_sample(normal=(0.0, 0.0, 1.0 + 2e-9)), "U")


def test_only_frame_required_source_fields_are_validated() -> None:
    sample = _sample(
        dv=(math.nan, "not-a-number", object()),
        normalized_uv=(math.nan, "unvalidated"),
        native_uv=(object(), math.inf),
        point=(math.inf, object(), "unvalidated"),
    )

    frame = build_rib_local_frame(sample, "U")

    assert frame.tangent == (1.0, 0.0, 0.0)
    assert frame.normalized_uv is sample.normalized_uv
    assert frame.native_uv is sample.native_uv
    assert frame.point is sample.point


def test_core_module_has_no_rhino_or_grasshopper_dependency() -> None:
    source = (PYTHON_DIR / "rib_local_frame.py").read_text(encoding="utf-8")
    assert "import Rhino" not in source
    assert "import Grasshopper" not in source
    assert "rhino_geometry_backend" not in source
