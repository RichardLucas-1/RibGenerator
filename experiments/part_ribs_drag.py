"""Compute rib spacing and direction from Rhino viewport input."""

import math


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(dot(a, a))
    if n < 1e-12:
        raise ValueError('零长度方向')
    return (a[0] / n, a[1] / n, a[2] / n)


def family_axes(start, end, origin, normal):
    """(d, a, v) of a first-family rib from start to end: d its unit direction, a = normal x d the unit direction across
    the ribs in the face, v the rib's offset along a from the frame origin."""
    n = unit(normal)
    d = sub(end, start)
    d = unit(sub(d, tuple(n[k] * dot(d, n) for k in range(3))))  # in the face plane
    a = cross(n, d)
    return d, a, dot(sub(start, origin), a)


def spacing_at(point, origin, a, v0):
    """The spacing the mouse point gives: its distance across the ribs from the rib at offset v0."""
    return abs(dot(sub(point, origin), a) - v0)


def wrap_angle(deg):
    """An undirected line's angle in [-90, 90)."""
    return (deg + 90.) % 180. - 90.


def angle_at(point, origin, d, a, angle):
    """The 方向角 that turns the ribs (now at `angle`, direction d) to point at the mouse point from the origin; None when
    the point is on the origin."""
    p = sub(point, origin)
    x, y = dot(p, d), dot(p, a)
    if math.hypot(x, y) < 1e-9:
        return None
    return wrap_angle(angle + math.degrees(math.atan2(y, x)))


def sketch_lines(origin, d, a, offsets, half_length):
    """(start, end) of lines along d at the given offsets across (a), each half_length to both sides of the origin's
    foot: what the window draws while the mouse moves."""
    out = []
    for v in offsets:
        c = tuple(origin[k] + a[k] * v for k in range(3))
        out.append((tuple(c[k] - d[k] * half_length for k in range(3)), tuple(c[k] + d[k] * half_length for k in range(3))))
    return out


def spaced_offsets(v0, spacing, reach, most=60):
    """Offsets v0 + k * spacing within reach of 0 (both ways), at most `most` of them nearest v0."""
    if spacing <= 0:
        return [v0]
    k = min(int(reach / spacing) + 1, most // 2)
    return [v0 + j * spacing for j in range(-k, k + 1) if abs(v0 + j * spacing) <= reach]
