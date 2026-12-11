"""Regular curved panels with normal-direction core walls (pure Python): cylinder, sphere, paraboloid of revolution.

Different from honeycomb_sheets (spherical caps with vertical walls and a varying core height): here the panel has one
reference surface, the other sheet is its offset at the constant distance `height` along the normal, and core walls,
band and hole walls are ruled along the normals.

The layout (cells, outline, holes, polar rings) is made in the developed plane of the reference surface and mapped:
- cylinder: isometric unrolling (x along the axis or y, arc length across it), the cells are not distorted;
- sphere, paraboloid: arc length along the meridian from the apex, same azimuth (azimuthal equidistant). Circles round
  the apex stay circles (with their developed radius = meridian arc length), so polar arrays map to rings. Along the
  meridian lengths are kept, round the apex they shrink by rho / s (rho: distance from the axis, s: arc length).
The apex lies over the plan centre (a/2, b/2); the bottom sheet's apex is at z = 0, the top sheet's at z = height; the
normal n always points up (n.z > 0). sense 'convex': the centre is highest, 'concave': lowest.

Geometry spec: {"kind", "radius" (cylinder, sphere) | "focal" (paraboloid), "axis": "x" | "y" (cylinder), "sense",
"reference": "bottom" | "top", "size_on": "surface" | "projected" (circle on sphere / paraboloid: a = b is the diameter
across the rim, the aperture, instead of the developed diameter)}.

With the normal up and w the distance along it, a principal direction with curvature k > 0 stretches by 1 + sg k w,
sg = +1 convex, -1 concave. Everything below (areas, volumes) is integrated from the plan layout with Gauss points and
does not use Rhino: it is the independent check of the Rhino geometry.
Checks are errors (LayoutError), never repaired: check_surface.
"""
import functools
import math

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_holes as hh
from experiments.honeycomb_layout import LayoutError, need

KINDS = ('cylinder', 'sphere', 'paraboloid')
SENSES = ('convex', 'concave')
REFERENCES = ('bottom', 'top')
MIN_RADIUS_RATIO = 5.        # smallest radius of curvature >= 5 x height
MAX_SLOPE_DEG = 45.
MAX_DISTORTION = .10         # circumferential shrink of the map on the reference surface
_EPS = 1e-12


@functools.lru_cache(maxsize=None)
def gauss(n):
    return hh.gauss_legendre(n)


class Surface:
    def __init__(self, kind, size, center=(0., 0.), axis='x', sense='convex', reference='bottom', height=0.):
        need(kind in KINDS, '曲面类型只能是 %s' % ' / '.join(KINDS))
        need(sense in SENSES, '曲面凹凸只能是 %s' % ' / '.join(SENSES))
        need(reference in REFERENCES, '基准面只能是 %s' % ' / '.join(REFERENCES))
        need(axis in ('x', 'y'), '柱面轴向只能是 x / y')
        need(size > 0, '曲面的半径 / 焦距必须为正')
        need(height >= 0, '芯高不能为负')
        self.kind, self.size, self.c = kind, float(size), (float(center[0]), float(center[1]))
        self.axis, self.sense, self.reference, self.h = axis, sense, reference, float(height)
        self.sg = 1. if sense == 'convex' else -1.
        self.z0 = 0. if reference == 'bottom' else self.h       # height of the reference surface's apex

    @property
    def w_bottom(self):
        return 0. if self.reference == 'bottom' else -self.h

    @property
    def w_top(self):
        return self.h if self.reference == 'bottom' else 0.

    def spec(self):
        return dict(kind=self.kind, size=self.size, center=list(self.c), axis=self.axis, sense=self.sense,
                    reference=self.reference, height=self.h)

    # ------------------------------------------------ meridian (sphere, paraboloid): arc length s -> profile
    def rho(self, s):
        """Distance from the axis at meridian arc length s."""
        if self.kind == 'sphere':
            return self.size * math.sin(s / self.size)
        F = self.size
        r = s
        for _ in range(12):                       # Newton (quadratic); ds/drho = sqrt(1 + (rho / 2F)^2)
            p = r / (2 * F)
            f = .5 * r * math.sqrt(1 + p * p) + F * math.asinh(p) - s
            step = f / math.sqrt(1 + p * p)
            r -= step
            if abs(step) <= 1e-12 * max(1., abs(s)):
                break
        return r

    def arc(self, rho):
        """Meridian arc length at distance rho from the axis (inverse of rho)."""
        if self.kind == 'sphere':
            need(rho < self.size, '口径半径 %.4g 不小于球半径 %.4g' % (rho, self.size))
            return self.size * math.asin(rho / self.size)
        p = rho / (2 * self.size)
        return .5 * rho * math.sqrt(1 + p * p) + self.size * math.asinh(p)

    def profile(self, s):
        """(rho, drop, slope angle) at arc length s: drop = depth below (convex) / above (concave) the apex."""
        if self.kind == 'sphere':
            t = s / self.size
            return self.size * math.sin(t), 2 * self.size * math.sin(t / 2) ** 2, t
        r = self.rho(s)
        return r, r * r / (4 * self.size), math.atan(r / (2 * self.size))

    # ------------------------------------------------ map
    def polar(self, x, y):
        dx, dy = x - self.c[0], y - self.c[1]
        s = math.hypot(dx, dy)
        return s, ((dx / s, dy / s) if s > _EPS else (1., 0.))

    def normal(self, x, y):
        if self.kind == 'cylinder':
            t = ((y - self.c[1]) if self.axis == 'x' else (x - self.c[0])) / self.size
            q = self.sg * math.sin(t)
            return (0., q, math.cos(t)) if self.axis == 'x' else (q, 0., math.cos(t))
        s, e = self.polar(x, y)
        slope = self.profile(s)[2]
        q = self.sg * math.sin(slope)
        return (q * e[0], q * e[1], math.cos(slope))

    def point(self, x, y, w=0.):
        """3D point over the plan point (x, y) at distance w along the normal from the reference surface."""
        if self.kind == 'cylinder':
            along, across = (x, y - self.c[1]) if self.axis == 'x' else (y, x - self.c[0])
            t = across / self.size
            q, z = self.size * math.sin(t), self.z0 - self.sg * 2 * self.size * math.sin(t / 2) ** 2
            p = (along, self.c[1] + q, z) if self.axis == 'x' else (self.c[0] + q, along, z)
        else:
            s, e = self.polar(x, y)
            rho, drop, _ = self.profile(s)
            p = (self.c[0] + rho * e[0], self.c[1] + rho * e[1], self.z0 - self.sg * drop)
        if w == 0.:
            return p
        n = self.normal(x, y)
        return (p[0] + w * n[0], p[1] + w * n[1], p[2] + w * n[2])

    def unmap(self, p, w=0.):
        """Plan point of a 3D point that lies on the surface at distance w (inverse of point)."""
        if self.kind == 'cylinder':
            along, across = (p[0], p[1] - self.c[1]) if self.axis == 'x' else (p[1], p[0] - self.c[0])
            v = self.c[1] if self.axis == 'x' else self.c[0]
            t = math.asin(max(-1., min(1., across / (self.size + self.sg * w))))
            return (along, v + self.size * t) if self.axis == 'x' else (v + self.size * t, along)
        dx, dy = p[0] - self.c[0], p[1] - self.c[1]
        r = math.hypot(dx, dy)
        if r <= _EPS:
            return self.c
        if self.kind == 'sphere':
            s = self.size * math.asin(max(-1., min(1., r / (self.size + self.sg * w))))
        else:                       # rho + w sg sin(slope) = r, increasing in rho (check_surface keeps w < radius)
            F = self.size
            lo, hi = 0., r + abs(w) + 1.
            for _ in range(200):
                m = (lo + hi) / 2
                if m + w * self.sg * math.sin(math.atan(m / (2 * F))) < r:
                    lo = m
                else:
                    hi = m
            s = self.arc((lo + hi) / 2)
        return (self.c[0] + s * dx / r, self.c[1] + s * dy / r)

    # ------------------------------------------------ metric
    def frame(self, x, y):
        """(e1, e2, j, k1, k2): plan unit vectors of the two principal directions, the map's stretch along e2 (along e1
        it is 1) and the principal curvatures (positive numbers; the sign is sg)."""
        if self.kind == 'cylinder':
            e1, e2 = ((1., 0.), (0., 1.)) if self.axis == 'x' else ((0., 1.), (1., 0.))
            return e1, e2, 1., 0., 1. / self.size
        s, e = self.polar(x, y)
        rho, _, slope = self.profile(s)
        j = rho / s if s > 1e-9 else 1.
        if self.kind == 'sphere':
            k1 = k2 = 1. / self.size
        else:
            c = math.cos(slope)
            k1, k2 = c ** 3 / (2 * self.size), c / (2 * self.size)
        return e, (-e[1], e[0]), j, k1, k2

    def area_factor(self, x, y, w):
        _, _, j, k1, k2 = self.frame(x, y)
        return j * (1 + self.sg * k1 * w) * (1 + self.sg * k2 * w)

    def speed(self, x, y, v, w):
        """Length on the surface at distance w per unit of plan motion v."""
        e1, e2, j, k1, k2 = self.frame(x, y)
        a = (v[0] * e1[0] + v[1] * e1[1]) * (1 + self.sg * k1 * w)
        b = (v[0] * e2[0] + v[1] * e2[1]) * j * (1 + self.sg * k2 * w)
        return math.hypot(a, b)

    # ------------------------------------------------ integrals over plan segments and cells
    def segment_length(self, p, q, w, n=8):
        v = (q[0] - p[0], q[1] - p[1])
        return sum(g * self.speed(p[0] + t * v[0], p[1] + t * v[1], v, w) for t, g in gauss(n))

    def segment_wall(self, p, q, n=8):
        """Area of the ruled wall over plan segment pq, between the two sheets (walls follow the normals, which are
        perpendicular to every offset curve, so the area is the double integral of the speed)."""
        w0, w1 = self.w_bottom, self.w_top
        return (w1 - w0) * sum(g * self.segment_length(p, q, w0 + t * (w1 - w0), n) for t, g in gauss(4))

    def path_length(self, pts, w):
        return sum(self.segment_length(p, q, w, 3) for p, q in zip(pts, pts[1:]))

    def path_wall(self, pts):
        return sum(self.segment_wall(p, q, 3) for p, q in zip(pts, pts[1:]))

    def cell_integral(self, pts, f):
        """Integral of f(x, y) over the polygon pts (counter-clockwise, may be non-convex): signed triangle fan from
        the mean point with a tensor Gauss rule."""
        n = len(pts)
        ox, oy = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
        total = 0.
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
            cross = (x0 - ox) * (y1 - oy) - (x1 - ox) * (y0 - oy)
            for t, gt in gauss(4):                # Duffy: (o -> edge point at s) scaled by t
                for s, gs in gauss(3):
                    ex, ey = x0 + s * (x1 - x0), y0 + s * (y1 - y0)
                    total += gt * gs * t * cross * f(ox + t * (ex - ox), oy + t * (ey - oy))
        return total

    def volume_factor(self, x, y):
        """Core volume per plan area: integral of area_factor over w."""
        return (self.w_top - self.w_bottom) * sum(g * self.area_factor(x, y, self.w_bottom + t * (self.w_top - self.w_bottom))
                                                  for t, g in gauss(4))


def surface_for(geometry):
    """Surface of a case geometry dict (key "surface"), or None. The apex is over the plan centre."""
    s = geometry.get('surface')
    if not s:
        return None
    a, b = plan_size(geometry)
    return Surface(s['kind'], s.get('focal') if s['kind'] == 'paraboloid' else s.get('radius'), (a / 2, b / 2),
                   s.get('axis', 'x'), s.get('sense', 'convex'), s.get('reference', 'bottom'), geometry['height'])


def plan_size(geometry):
    """Developed plan size (a, b): the geometry's a, b, or for size_on = "projected" (circle on a sphere / paraboloid)
    twice the meridian arc length at the rim radius a / 2 of the reference surface."""
    s = geometry.get('surface') or {}
    a, b = float(geometry['a']), float(geometry['b'])
    if s.get('size_on', 'surface') == 'surface':
        return a, b
    size = s.get('focal') if s['kind'] == 'paraboloid' else s.get('radius')
    d = 2 * Surface(s['kind'], size).arc(a / 2)
    return d, d


def edge_points(shape, holes, e, n=hb.ARC_SAMPLES):
    """n + 1 plan points along a layout edge ('line', p, q), ('arc', s0, s1) or ('hole', i, s0, s1)."""
    if e[0] == 'line':
        (x0, y0), (x1, y1) = e[1], e[2]
        return [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n + 1)]
    if e[0] == 'hole':
        h = holes[e[1]]
        return [h.point(e[2] + (e[3] - e[2]) * k / n) for k in range(n + 1)]
    k0 = math.floor(e[1] + 1e-12)
    prim = shape.prims[k0 % shape.n]
    return [prim.point(e[1] - k0 + (e[2] - e[1]) * k / n) for k in range(n + 1)]


def cell_points(shape, holes, edges, n=32):
    pts = []
    for e in edges:
        pts += edge_points(shape, holes, e, 1 if e[0] == 'line' else n)[:-1]
    return pts


def check_surface(surf, shape, holes, lay, min_wall):
    """Limits of the mapped panel; returns the measured values. Raises LayoutError."""
    pts = [p for e in lay['band'] for p in edge_points(shape, holes, e, 8)]
    h = surf.h
    need(h > 0, '芯高必须为正')
    rmin = 2 * surf.size if surf.kind == 'paraboloid' else surf.size
    need(rmin >= MIN_RADIUS_RATIO * h, '曲率半径 %.4g 太小：至少是芯高 %.4g 的 %g 倍' % (rmin, h, MIN_RADIUS_RATIO))
    if surf.kind == 'cylinder':
        k = 1 if surf.axis == 'x' else 0
        t = max(abs(p[k] - surf.c[k]) for p in pts) / surf.size
        slope, shrink = t, 0.
        need(t < math.pi / 2, '柱面张角太大')
    else:
        s = max(math.dist(p, surf.c) for p in pts)
        need(surf.kind != 'sphere' or s < math.pi / 2 * surf.size, '球面张角太大')
        rho, _, slope = surf.profile(s)
        shrink = 1 - rho / s
    need(math.degrees(slope) <= MAX_SLOPE_DEG, '板边倾角 %.1f° 超过 %g°' % (math.degrees(slope), MAX_SLOPE_DEG))
    need(shrink <= MAX_DISTORTION, '胞元变形 %.1f%% 超过 %g%%（板相对曲率半径太大）' % (100 * shrink, 100 * MAX_DISTORTION))
    lens = {}
    for name, w in (('bottom', surf.w_bottom), ('top', surf.w_top)):
        lens[name] = min(surf.segment_length(p, q, w) for p, q in lay['walls'])
        bands = [surf.path_length(edge_points(shape, holes, e, 8), w) for e in list(lay['band']) + list(lay.get('hole_band', ()))]
        need(lens[name] >= min_wall * (1 - 1e-9) and min(bands) >= min_wall * (1 - 1e-9),
             '映射到曲面后有边短于 %.3g（蜂窝壁 %.3g，包边或孔壁 %.3g）' % (min_wall, lens[name], min(bands)))
    return dict(min_curvature_radius=rmin, edge_slope_deg=math.degrees(slope), max_cell_shrink=shrink,
                min_wall_bottom=lens['bottom'], min_wall_top=lens['top'], stretch_bottom=stretch_range(surf, pts, surf.w_bottom),
                stretch_top=stretch_range(surf, pts, surf.w_top))


def stretch_range(surf, pts, w):
    """(smallest, largest) length ratio surface / plan over the points and the apex, both principal directions."""
    vals = []
    for p in list(pts) + [surf.c]:
        _, _, j, k1, k2 = surf.frame(*p)
        vals += [1 + surf.sg * k1 * w, j * (1 + surf.sg * k2 * w)]
    return [min(vals), max(vals)]


def expected(surf, shape, holes, lay, band=True):
    """Areas, projected areas and core volume from the plan layout (independent of Rhino)."""
    cells = [cell_points(shape, holes, c) for c in lay['cells']]
    out = {}
    for name, w in (('bottom', surf.w_bottom), ('top', surf.w_top)):
        out[name + '_area'] = sum(surf.cell_integral(c, lambda x, y: surf.area_factor(x, y, w)) for c in cells)
        out[name + '_projected'] = sum(surf.cell_integral(c, lambda x, y: surf.area_factor(x, y, w) * surf.normal(x, y)[2])
                                       for c in cells)
    out['core_volume'] = sum(surf.cell_integral(c, surf.volume_factor) for c in cells)
    out['core_area'] = sum(surf.segment_wall(p, q) for p, q in lay['walls'])
    out['band_area'] = sum(surf.path_wall(edge_points(shape, holes, e)) for e in lay['band']) if band else 0.
    out['hole_area'] = sum(surf.path_wall(edge_points(shape, holes, e)) for e in lay.get('hole_band', ()))
    out['rim'] = {name: rim(surf, shape, holes, lay, w) for name, w in (('bottom', surf.w_bottom), ('top', surf.w_top))}
    return out


def rim(surf, shape, holes, lay, w):
    """Box (x0, x1, y0, y1, z0, z1) of the outline at distance w."""
    pts = [surf.point(x, y, w) for e in lay['band'] for x, y in edge_points(shape, holes, e, 16)]
    return [f(p[i] for p in pts) for i in range(3) for f in (min, max)]
