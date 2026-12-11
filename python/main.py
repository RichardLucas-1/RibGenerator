"""Unified public entry point for the flat RibGenerator pipeline."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from geometry import realize_rib_network
from rhino_surface_adapter import RhinoSurfaceAdapter
from rib import build_centerlines, build_rib_definitions
from surface import sample_surface


def _require_positive_integer(name: str, value: Any) -> None:
    """Validate a segment count without accepting booleans as integers."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}.")


def _require_positive_number(name: str, value: Any) -> None:
    """Validate a finite, strictly positive geometric length."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number > 0; got {value!r}.")


def generate_ribs(
    surface: Any,
    u_count: int,
    v_count: int,
    rib_width: float,
    rib_height: float,
) -> Any:
    """Generate flat U/V rib Breps from a Rhino-style surface.

    Parameters
    ----------
    surface:
        Rhino-style object providing ``Domain(index)`` and ``PointAt(u, v)``.
    u_count, v_count:
        Positive integer surface-division counts.
    rib_width, rib_height:
        Finite, strictly positive model-space lengths.

    Returns
    -------
    Any
        ``(u_ribs, v_ribs)`` preserving the Core family order. The function
        generates geometry only; it does not modify a Rhino document.

    Raises
    ------
    ValueError
        If an input violates the frozen V0.2 parameter contract.
    """

    if surface is None:
        raise ValueError("surface must not be None.")

    _require_positive_integer("u_count", u_count)
    _require_positive_integer("v_count", v_count)
    _require_positive_number("rib_width", rib_width)
    _require_positive_number("rib_height", rib_height)

    # Keep RhinoCommon behind the runtime composition seam so importing this
    # public module and validating invalid inputs still works in CPython.
    from rhino_geometry_backend import RhinoGeometryBackend

    adapted_surface = RhinoSurfaceAdapter(surface)
    point_grid = sample_surface(adapted_surface, u_count, v_count)
    u_lines, v_lines = build_centerlines(point_grid)
    definitions = build_rib_definitions(
        u_lines, v_lines, rib_width, rib_height
    )
    return realize_rib_network(definitions, RhinoGeometryBackend())
