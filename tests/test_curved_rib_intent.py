"""Pure-Core contract tests for V0.4-D D1 curved-rib section semantics."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
import math
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from curved_rib_intent import (
    CORE_NUMERICAL_TOLERANCE,
    CurvedRibIntent,
    CurvedRibSectionIntent,
    build_curved_rib_intent,
)
from rib_local_frame import RibLocalFrameSample, build_rib_local_frame
from surface_differential import SurfaceFirstOrderSample
from surface_rib_path import SurfaceRibPath


def _dot(left, right) -> float:
    return sum(a * b for a, b in zip(left, right))


def _subtract(left, right):
    return tuple(a - b for a, b in zip(left, right))


def _length(vector) -> float:
    return math.hypot(*vector)


def _frame(
    family: str,
    varying: float,
    fixed: float = 0.25,
    *,
    point=None,
) -> RibLocalFrameSample:
    u, v = (varying, fixed) if family == "U" else (fixed, varying)
    sample = SurfaceFirstOrderSample(
        normalized_uv=(u, v),
        native_uv=(2.0 + 6.0 * u, -5.0 + 20.0 * v),
        point=point if point is not None else (2.0 + 6.0 * u, -5.0 + 20.0 * v, 3.0),
        du_normalized=(6.0, 0.0, 0.0),
        dv_normalized=(0.0, 20.0, 0.0),
        parametric_normal=(0.0, 0.0, 1.0),
    )
    return build_rib_local_frame(sample, family)  # type: ignore[arg-type]


def _path(family: str = "U") -> SurfaceRibPath:
    return SurfaceRibPath(
        family,  # type: ignore[arg-type]
        0.25,
        tuple(_frame(family, varying) for varying in (0.0, 0.4, 1.0)),
    )


@pytest.mark.parametrize(
    "name, invalid",
    [
        ("rib_width", True),
        ("rib_width", 0.0),
        ("rib_width", -1.0),
        ("rib_width", math.nan),
        ("rib_width", math.inf),
        ("rib_width", "2.0"),
        ("rib_height", False),
        ("rib_height", 0.0),
        ("rib_height", -1.0),
        ("rib_height", math.nan),
        ("rib_height", -math.inf),
        ("rib_height", "3.0"),
    ],
)
def test_rejects_invalid_width_and_height(name: str, invalid: object) -> None:
    arguments = {"rib_width": 4.0, "rib_height": 6.0, name: invalid}
    with pytest.raises(ValueError, match=name):
        build_curved_rib_intent(_path(), reference_side=1, **arguments)


@pytest.mark.parametrize(
    "invalid", [True, False, 0, 2, -2, 0.999, math.nan, math.inf, "1", None]
)
def test_rejects_invalid_reference_side(invalid: object) -> None:
    with pytest.raises(ValueError, match="reference_side"):
        build_curved_rib_intent(_path(), 4.0, 6.0, invalid)


def test_requires_frozen_surface_rib_path_input() -> None:
    with pytest.raises(TypeError, match="SurfaceRibPath"):
        build_curved_rib_intent(object(), 4.0, 6.0, 1)  # type: ignore[arg-type]


def test_preserves_source_path_frame_order_and_point_provenance() -> None:
    path = _path()

    intent = build_curved_rib_intent(path, 4, 6, 1)

    assert isinstance(intent, CurvedRibIntent)
    assert intent.source_path is path
    assert len(intent.sections) == len(path.samples)
    assert all(isinstance(section, CurvedRibSectionIntent) for section in intent.sections)
    assert [section.source_frame for section in intent.sections] == list(path.samples)
    assert all(
        section.source_frame is frame and section.anchor_point is frame.point
        for section, frame in zip(intent.sections, path.samples)
    )
    assert intent.rib_width == 4.0
    assert intent.rib_height == 6.0
    assert intent.reference_side == 1


def test_section_is_immutable_and_has_canonical_oriented_adjacency() -> None:
    section = build_curved_rib_intent(_path(), 4.0, 6.0, 1).sections[0]

    assert section.ordered_corners == (
        section.bottom_minus,
        section.bottom_plus,
        section.top_plus,
        section.top_minus,
    )
    with pytest.raises(FrozenInstanceError):
        section.bottom_minus = (0.0, 0.0, 0.0)  # type: ignore[misc]


@pytest.mark.parametrize("family", ["U", "V"])
@pytest.mark.parametrize("side", [-1, 1])
def test_rectangle_dimensions_labels_plane_and_attachment(family: str, side: int) -> None:
    path = _path(family)
    intent = build_curved_rib_intent(path, 4.0, 6.0, side)

    for frame, section in zip(path.samples, intent.sections):
        bottom_width = _subtract(section.bottom_plus, section.bottom_minus)
        top_width = _subtract(section.top_plus, section.top_minus)
        minus_height = _subtract(section.top_minus, section.bottom_minus)
        plus_height = _subtract(section.top_plus, section.bottom_plus)
        midpoint = tuple(
            (minus + plus) / 2.0
            for minus, plus in zip(section.bottom_minus, section.bottom_plus)
        )

        assert section.anchor_point is frame.point
        assert midpoint == pytest.approx(frame.point, abs=CORE_NUMERICAL_TOLERANCE)
        assert bottom_width == pytest.approx(
            tuple(4.0 * value for value in frame.width_axis),
            abs=CORE_NUMERICAL_TOLERANCE,
        )
        assert top_width == pytest.approx(bottom_width, abs=CORE_NUMERICAL_TOLERANCE)
        assert section.growth_direction == pytest.approx(
            tuple(side * value for value in frame.parametric_normal),
            abs=CORE_NUMERICAL_TOLERANCE,
        )
        assert minus_height == pytest.approx(
            tuple(6.0 * value for value in section.growth_direction),
            abs=CORE_NUMERICAL_TOLERANCE,
        )
        assert plus_height == pytest.approx(minus_height, abs=CORE_NUMERICAL_TOLERANCE)
        assert _length(bottom_width) == pytest.approx(4.0, abs=CORE_NUMERICAL_TOLERANCE)
        assert _length(top_width) == pytest.approx(4.0, abs=CORE_NUMERICAL_TOLERANCE)
        assert _length(minus_height) == pytest.approx(6.0, abs=CORE_NUMERICAL_TOLERANCE)
        assert _length(plus_height) == pytest.approx(6.0, abs=CORE_NUMERICAL_TOLERANCE)
        assert _dot(bottom_width, minus_height) == pytest.approx(
            0.0, abs=CORE_NUMERICAL_TOLERANCE
        )
        assert _dot(frame.tangent, bottom_width) == pytest.approx(
            0.0, abs=CORE_NUMERICAL_TOLERANCE
        )
        assert _dot(frame.tangent, minus_height) == pytest.approx(
            0.0, abs=CORE_NUMERICAL_TOLERANCE
        )


def test_side_reversal_changes_only_growth_and_top_points() -> None:
    path = _path("U")
    positive = build_curved_rib_intent(path, 4.0, 6.0, 1)
    negative = build_curved_rib_intent(path, 4.0, 6.0, -1)

    assert positive.source_path is negative.source_path is path
    assert [section.source_frame for section in positive.sections] == [
        section.source_frame for section in negative.sections
    ]
    for frame, plus, minus in zip(path.samples, positive.sections, negative.sections):
        assert plus.source_frame is minus.source_frame is frame
        assert plus.anchor_point is minus.anchor_point is frame.point
        assert plus.bottom_minus == minus.bottom_minus
        assert plus.bottom_plus == minus.bottom_plus
        assert minus.growth_direction == pytest.approx(
            tuple(-value for value in plus.growth_direction)
        )
        for positive_top, negative_top, bottom in (
            (plus.top_minus, minus.top_minus, plus.bottom_minus),
            (plus.top_plus, minus.top_plus, plus.bottom_plus),
        ):
            assert tuple(
                (positive_value + negative_value) / 2.0
                for positive_value, negative_value in zip(positive_top, negative_top)
            ) == pytest.approx(bottom, abs=CORE_NUMERICAL_TOLERANCE)


def test_s0_u_and_v_family_width_labels_keep_frozen_signs() -> None:
    u_section = build_curved_rib_intent(_path("U"), 4.0, 6.0, 1).sections[0]
    v_section = build_curved_rib_intent(_path("V"), 4.0, 6.0, 1).sections[0]

    assert u_section.source_frame.width_axis == (0.0, 1.0, 0.0)
    assert _subtract(u_section.bottom_minus, u_section.anchor_point) == (0.0, -2.0, 0.0)
    assert _subtract(u_section.bottom_plus, u_section.anchor_point) == (0.0, 2.0, 0.0)

    assert v_section.source_frame.width_axis == (-1.0, 0.0, 0.0)
    assert _subtract(v_section.bottom_minus, v_section.anchor_point) == (2.0, 0.0, 0.0)
    assert _subtract(v_section.bottom_plus, v_section.anchor_point) == (-2.0, 0.0, 0.0)


def test_repeated_builds_have_deterministic_label_correspondence() -> None:
    path = _path("V")

    first = build_curved_rib_intent(path, 2.5, 1.25, -1)
    second = build_curved_rib_intent(path, 2.5, 1.25, -1)

    assert first == second
    assert [section.ordered_corners for section in first.sections] == [
        section.ordered_corners for section in second.sections
    ]
    assert all(
        first_section.source_frame is second_section.source_frame
        for first_section, second_section in zip(first.sections, second.sections)
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("point", (math.inf, 0.0, 0.0)),
        ("width_axis", (math.nan, 1.0, 0.0)),
        ("parametric_normal", (0.0, 0.0, math.inf)),
        ("point", (1.7e308, 0.0, 0.0)),
    ],
)
def test_rejects_nonfinite_generated_section_coordinates(field: str, value) -> None:
    changes = {field: value}
    if field == "point" and math.isfinite(value[0]):
        changes["width_axis"] = (1.0, 0.0, 0.0)
    frame = replace(_frame("U", 0.0), **changes)
    path = SurfaceRibPath("U", 0.25, (frame,))
    width = 1.7e308 if field == "point" and math.isfinite(value[0]) else 4.0

    with pytest.raises(ValueError, match="generated.*finite"):
        build_curved_rib_intent(path, width, 6.0, 1)


def test_empty_valid_path_does_not_guess_a_d2_minimum_section_count() -> None:
    path = SurfaceRibPath("U", 0.25, ())

    intent = build_curved_rib_intent(path, 4.0, 6.0, 1)

    assert intent.source_path is path
    assert intent.sections == ()


def test_d1_core_module_has_no_cad_or_later_stage_dependency() -> None:
    source = (PYTHON_DIR / "curved_rib_intent.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(
        {"Rhino", "rhinoscriptsyntax", "Grasshopper", "rhino_geometry_backend"}
    )
    for forbidden in ("Sweep", "Loft", "Brep", "P-seam", "adaptive sampling"):
        assert forbidden not in source
