"""Rhino-independent surface sampling for RibGenerator V0.2-B."""

from __future__ import annotations

from typing import Any


Point3D = tuple[float, float, float]


def sample_surface(
    surface: Any, u_count: int, v_count: int
) -> list[list[Point3D]]:
    """Sample a surface on the normalized U/V parameter grid.

    ``surface`` must provide a callable ``evaluate(u, v)`` method that returns
    a ``Point3D`` tuple ``(x, y, z)``.

    ``point_grid[i][j]`` stores ``surface.evaluate(u_i, v_j)``, where
    ``u_i = i / u_count`` and ``v_j = j / v_count``. U is the outer-list
    index and V is the inner-list index.
    """

    if surface is None:
        raise ValueError("surface must not be None.")

    for name, value in (("u_count", u_count), ("v_count", v_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1; got {value!r}.")

    evaluate = getattr(surface, "evaluate", None)
    if not callable(evaluate):
        raise ValueError("surface must provide a callable evaluate(u, v) method.")

    return [
        [evaluate(i / u_count, j / v_count) for j in range(v_count + 1)]
        for i in range(u_count + 1)
    ]
