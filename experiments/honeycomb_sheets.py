"""Curved face sheets of the honeycomb sandwich (pure Python): flat, convex or concave spherical caps.

Each sheet is a height field z = f(x, y) over the panel plan, centred on the panel centre (a/2, b/2):
- flat:    f = z0
- convex:  f = z0 + (sqrt(R^2 - d^2) - R)      (highest at the centre, the edges lower; d = distance from the centre)
- concave: f = z0 - (sqrt(R^2 - d^2) - R)      (lowest at the centre)
z0 is 0 for the bottom sheet and the nominal core height for the top sheet. Core walls, band and hole walls stay
vertical and run from the bottom sheet to the top sheet ("the core extended to meet the sheets"), so the core height
varies over the panel. A vertical plane cuts a sphere in a circle, so a straight wall's top and bottom edges are exact
circular arcs (honeycomb_shell builds them through three projected points).

Checks (errors, never repaired): the cap must stay well inside its sphere (distance to the farthest outline point
<= MAX_SPAN x R) and the core height must stay >= MIN_CORE_FRACTION of the nominal height everywhere on the panel.
"""
import math

from experiments.honeycomb_layout import LayoutError, need

SHEET_KINDS = ('flat', 'convex', 'concave')
MAX_SPAN = .7            # d_max / R: slope at the edge <= about 44 degrees
MIN_CORE_FRACTION = .2


class Sheet:
    def __init__(self, kind='flat', z0=0., radius=0., center=(0., 0.)):
        need(kind in SHEET_KINDS, '面板形状只能是 %s' % ' / '.join(SHEET_KINDS))
        need(kind == 'flat' or radius > 0, '球面面板要给正的球半径')
        self.kind, self.z0, self.R, self.c = kind, float(z0), float(radius), (float(center[0]), float(center[1]))

    @property
    def flat(self):
        return self.kind == 'flat'

    def f(self, x, y):
        if self.flat:
            return self.z0
        d2 = (x - self.c[0]) ** 2 + (y - self.c[1]) ** 2
        sag = math.sqrt(self.R * self.R - d2) - self.R
        return self.z0 + (sag if self.kind == 'convex' else -sag)

    def grad(self, x, y):
        if self.flat:
            return 0., 0.
        dx, dy = x - self.c[0], y - self.c[1]
        s = math.sqrt(self.R * self.R - dx * dx - dy * dy)
        sign = -1. if self.kind == 'convex' else 1.
        return sign * dx / s, sign * dy / s

    def sphere_center(self):
        """Centre of the sphere (x, y, z): below the cap when convex, above it when concave."""
        return (self.c[0], self.c[1], self.z0 - self.R if self.kind == 'convex' else self.z0 + self.R)


def sheets_for(geometry):
    """(bottom, top) Sheet objects from a case geometry dict (keys bottom / top: {"kind", "radius"}; default flat)."""
    c = (geometry['a'] / 2, geometry['b'] / 2)
    bot, top = geometry.get('bottom') or {}, geometry.get('top') or {}
    return (Sheet(bot.get('kind', 'flat'), 0., bot.get('radius', 0.), c),
            Sheet(top.get('kind', 'flat'), geometry['height'], top.get('radius', 0.), c))


def curved(bottom, top):
    return not (bottom.flat and top.flat)


def check_sheets(bottom, top, points, height):
    """points: plan points covering the panel (outline vertices and samples, cell vertices). Raises LayoutError."""
    for name, s in (('下面板', bottom), ('上面板', top)):
        if not s.flat:
            dmax = max(math.dist(p, s.c) for p in points)
            need(dmax <= MAX_SPAN * s.R, '%s球半径 %.4g 太小：板边离中心 %.4g mm，球半径至少 %.4g mm'
                 % (name, s.R, dmax, dmax / MAX_SPAN))
    hmin = min(top.f(*p) - bottom.f(*p) for p in points)
    need(hmin >= MIN_CORE_FRACTION * height, '芯层最薄处只有 %.4g mm（名义芯高 %.4g），上下面板太靠近'
         % (hmin, height))
    return hmin


def strip_area(bottom, top, p, q, n=64):
    """Area of the vertical strip over plan segment pq between the sheets: integral of (f_top - f_bottom) ds."""
    L = math.dist(p, q)
    h = 1. / n
    vals = [top.f(p[0] + (q[0] - p[0]) * i * h, p[1] + (q[1] - p[1]) * i * h)
            - bottom.f(p[0] + (q[0] - p[0]) * i * h, p[1] + (q[1] - p[1]) * i * h) for i in range(n + 1)]
    return L * h / 3 * (vals[0] + vals[-1] + 4 * sum(vals[1:-1:2]) + 2 * sum(vals[2:-1:2]))


def curve_strip_area(bottom, top, pts):
    """Strip area over a plan polyline (dense samples of a curve): trapezoid on (f_top - f_bottom) ds."""
    hs = [top.f(*p) - bottom.f(*p) for p in pts]
    return sum(math.dist(a, b) * (ha + hb) / 2 for a, b, ha, hb in zip(pts, pts[1:], hs, hs[1:]))


def surface_area(sheet, inside, box, n=400):
    """Area of the sheet over the plan region `inside(x, y)` in box (x0, y0, x1, y1): midpoint rule on
    sqrt(1 + |grad f|^2). Accurate to about 1e-3 (the region's edge cuts grid cells)."""
    x0, y0, x1, y1 = box
    hx, hy = (x1 - x0) / n, (y1 - y0) / n
    total = 0.
    for i in range(n):
        x = x0 + (i + .5) * hx
        for j in range(n):
            y = y0 + (j + .5) * hy
            if inside(x, y):
                gx, gy = sheet.grad(x, y)
                total += math.sqrt(1 + gx * gx + gy * gy)
    return total * hx * hy
