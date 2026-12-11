"""Honeycomb layout inside a curved edge band (pure Python): rounded rectangle, circle, ellipse.

The panel outline is a closed convex curve made of primitives (straight segments, circular arcs, elliptic arcs), all
running counter-clockwise inside the box [0, a] x [0, b]. A point on the outline has the parameter s in [0, N): primitive
int(s), local fraction s - int(s). The rectangle keeps its own code in honeycomb_layout.layout; this module does the
other shapes with the same rules:
- every lattice edge is clipped to the outline; the inside part is a core wall, so walls run up to the band;
- a cell is clipped to the outline; where it leaves the outline it follows the outline to where it comes back;
- the band is split at every wall end and at every primitive joint (and the seam s = 0), and the cells' outline pieces
  are split the same way, so sheets, walls and band meet edge to edge (check_curved);
- a wall or band piece shorter than min_wall is an error (LayoutError), never repaired; offset='auto' searches the
  lattice period for the offset whose shortest piece is longest.
Cells are lists of edges: ('line', p, q) or ('arc', s0, s1) with p = point(s0), q = point(s1), s0 < s1 inside one primitive.
"""
import math

from experiments import honeycomb_layout as hl
from experiments.honeycomb_layout import LayoutError, need, snap, SNAP

SHAPES = ('rect', 'rounded', 'circle', 'ellipse')
# Default shortest wall / band piece, as a fraction of the cell side. A curved outline cuts some lattice edges short
# whatever the offset (best auto offsets for side 10: hex in a 200 x 100 ellipse 1.43 mm, squares in a 200 mm circle
# 1.41 mm), so the rectangle's 0.15 would reject them; 0.1 keeps a stub at least 1 mm long for side 10.
CURVED_MIN_WALL = .1
ARC_SAMPLES = 48


class Seg:
    def __init__(self, p0, p1):
        self.p0, self.p1 = p0, p1

    def point(self, u):
        return (self.p0[0] + (self.p1[0] - self.p0[0]) * u, self.p0[1] + (self.p1[1] - self.p0[1]) * u)

    def length(self, u0=0., u1=1.):
        return math.dist(self.p0, self.p1) * (u1 - u0)

    def cross(self, p, q):
        """[(t on pq, u on self)] of the proper crossing of segment pq with this segment (parallel: none)."""
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = p, q, self.p0, self.p1
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-14:
            return []
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
        eps = 1e-12
        return [(t, min(max(u, 0.), 1.))] if -eps <= t <= 1 + eps and -eps <= u <= 1 + eps else []


class EArc:
    """Elliptic arc c + (rx cos th, ry sin th), th from a0 to a1 (a1 > a0, counter-clockwise); circle when rx == ry."""

    def __init__(self, c, rx, ry, a0, a1):
        self.c, self.rx, self.ry, self.a0, self.a1 = c, rx, ry, a0, a1

    def angle(self, u):
        return self.a0 + (self.a1 - self.a0) * u

    def point(self, u):
        th = self.angle(u)
        return (self.c[0] + self.rx * math.cos(th), self.c[1] + self.ry * math.sin(th))

    def length(self, u0=0., u1=1.):
        if self.rx == self.ry:
            return self.rx * (self.a1 - self.a0) * (u1 - u0)
        n = 64                                       # Simpson on the speed |dP/dth|
        h = (u1 - u0) / n
        speed = [math.hypot(self.rx * math.sin(self.angle(u0 + i * h)), self.ry * math.cos(self.angle(u0 + i * h)))
                 for i in range(n + 1)]
        return (self.a1 - self.a0) * h / 3 * (speed[0] + speed[-1] + 4 * sum(speed[1:-1:2]) + 2 * sum(speed[2:-1:2]))

    def cross(self, p, q):
        """[(t on pq, u on self)]: solve |((p + t d) - c) / (rx, ry)| = 1, keep angles inside [a0, a1]."""
        px, py = (p[0] - self.c[0]) / self.rx, (p[1] - self.c[1]) / self.ry
        dx, dy = (q[0] - p[0]) / self.rx, (q[1] - p[1]) / self.ry
        A, B, C = dx * dx + dy * dy, 2 * (px * dx + py * dy), px * px + py * py - 1
        disc = B * B - 4 * A * C
        if A == 0 or disc < 0:
            return []
        out, eps = [], 1e-12
        for t in sorted({(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)}):
            if not -eps <= t <= 1 + eps:
                continue
            th = math.atan2(py + t * dy, px + t * dx)
            rel = (th - self.a0) % (2 * math.pi)
            span = self.a1 - self.a0
            if rel > span + 1e-12 and rel < 2 * math.pi - 1e-12:
                continue
            if rel >= 2 * math.pi - 1e-12:
                rel = 0.
            out.append((t, min(rel / span, 1.)))
        return out


class Shape:
    """Closed convex outline in [0, a] x [0, b], counter-clockwise, starting at its lowest-left primitive."""

    def __init__(self, kind, a, b, radius=0.):
        need(kind in SHAPES, '包边形状只能是 %s' % ' / '.join(SHAPES))
        need(a > 0 and b > 0, '面板尺寸必须为正：a=%s, b=%s' % (a, b))
        self.kind, self.a, self.b, self.r = kind, float(a), float(b), float(radius)
        cx, cy = a / 2, b / 2
        if kind == 'rect':
            pts = [(0., 0.), (a, 0.), (a, b), (0., b)]
            self.prims = [Seg(p, q) for p, q in zip(pts, pts[1:] + pts[:1])]
        elif kind == 'rounded':
            r = self.r
            need(0 < r < min(a, b) / 2, '圆角半径必须在 0 和 min(a, b)/2 之间：%s' % r)
            h = math.pi / 2
            self.prims = [Seg((r, 0.), (a - r, 0.)), EArc((a - r, r), r, r, -h, 0.),
                          Seg((a, r), (a, b - r)), EArc((a - r, b - r), r, r, 0., h),
                          Seg((a - r, b), (r, b)), EArc((r, b - r), r, r, h, 2 * h),
                          Seg((0., b - r), (0., r)), EArc((r, r), r, r, 2 * h, 3 * h)]
        elif kind == 'circle':
            need(abs(a - b) <= SNAP, '圆形包边要求 a = b（直径），现在 a=%s, b=%s' % (a, b))
            self.prims = [EArc((cx, cy), a / 2, a / 2, -math.pi / 2, 1.5 * math.pi)]
        else:
            self.prims = [EArc((cx, cy), a / 2, b / 2, -math.pi / 2, 1.5 * math.pi)]

    @property
    def n(self):
        return len(self.prims)

    def point(self, s):
        k = int(math.floor(s)) % self.n
        return self.prims[k].point(s - math.floor(s))

    def sdf(self, p):
        """Signed distance-like value: < 0 inside, 0 on, > 0 outside (exact for rect / rounded / circle)."""
        x, y = p
        a, b = self.a, self.b
        if self.kind == 'rect':
            return max(-x, x - a, -y, y - b)
        if self.kind == 'rounded':
            r = self.r
            qx, qy = abs(x - a / 2) - (a / 2 - r), abs(y - b / 2) - (b / 2 - r)
            return math.hypot(max(qx, 0.), max(qy, 0.)) + min(max(qx, qy), 0.) - r
        if self.kind == 'circle':
            return math.hypot(x - a / 2, y - b / 2) - a / 2
        rx, ry = a / 2, b / 2
        return (math.hypot((x - rx) / rx, (y - ry) / ry) - 1) * min(rx, ry)

    def contains(self, p):
        return self.sdf(p) <= SNAP

    def area(self):
        a, b, r = self.a, self.b, self.r
        return dict(rect=a * b, rounded=a * b - (4 - math.pi) * r * r, circle=math.pi * a * a / 4,
                    ellipse=math.pi * a * b / 4)[self.kind]

    def length(self, s0, s1):
        """Outline length from s0 to s1 (s0 <= s1, any number of primitives)."""
        total, s = 0., s0
        while s < s1 - 1e-15:
            k = int(math.floor(s + 1e-12))
            e = min(s1, k + 1.)
            total += self.prims[k % self.n].length(s - k, e - k)
            s = e
        return total

    def perimeter(self):
        return self.length(0., float(self.n))

    def crossings(self, p, q):
        """Sorted [(t, s)] where segment pq meets the outline (duplicates at joints merged)."""
        out = []
        for k, prim in enumerate(self.prims):
            out += [(t, k + u) for t, u in prim.cross(p, q)]
        out.sort()
        merged = []
        for t, s in out:
            if merged and abs(t - merged[-1][0]) * math.dist(p, q) <= SNAP:
                continue
            merged.append((t, s % self.n))
        return merged


def clip(shape, p, q):
    """Inside part of segment pq: (P, Q, sP, sQ) with sP / sQ the outline parameter where an end lies on the outline
    (None inside), or None. The region is convex, so the inside part is one interval."""
    cr = shape.crossings(p, q)
    pin, qin = shape.contains(p), shape.contains(q)
    at = lambda t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    if pin and qin:
        return (p, q, on_outline(cr, 0.), on_outline(cr, 1.))
    if pin:      # no crossing found: p sits on the outline within tolerance and the rest is outside
        return (p, at(cr[-1][0]), on_outline(cr, 0.), cr[-1][1]) if cr else None
    if qin:
        return (at(cr[0][0]), q, cr[0][1], on_outline(cr, 1.)) if cr else None
    if len(cr) >= 2 and shape.contains(at((cr[0][0] + cr[-1][0]) / 2)):
        (t0, s0), (t1, s1) = cr[0], cr[-1]
        return (at(t0), at(t1), s0, s1)
    return None


def on_outline(cr, t_end):
    """Outline parameter of a segment end that lies on the outline (a crossing at that end), else None."""
    for t, s in cr:
        if abs(t - t_end) <= 1e-9:
            return s
    return None


def outline_pieces(shape, s0, s1, breaks):
    """('arc', a, b) pieces from s0 to s1 counter-clockwise (s1 may be <= s0: wraps), split at `breaks` (sorted)."""
    n = shape.n
    end = s1 if s1 > s0 + 1e-12 else s1 + n
    cuts = sorted({c + k * n for c in breaks for k in (0, 1) if s0 + 1e-12 < c + k * n < end - 1e-12})
    pts = [s0] + cuts + [end]
    return [('arc', u, v) for u, v in zip(pts, pts[1:])]


def norm_arc(shape, e):
    """Arc edge with s0 in [0, N) and s1 in (s0, s0 + 1] inside one primitive."""
    _, s0, s1 = e
    k = math.floor(s0 + 1e-12)
    return ('arc', s0 - k + (k % shape.n), s1 - k + (k % shape.n))


def arc_key(e):
    return (round(e[1], 9), round(e[2], 9))


def clipped(shape, clips, p, q):
    """clip() of edge pq computed once per lattice edge (in sorted end order, shared by the two cells and the wall)
    and returned in the direction p -> q."""
    key = tuple(sorted((snap(p), snap(q))))
    if key not in clips:
        clips[key] = clip(shape, *key)
    c = clips[key]
    if c is None or key[0] == snap(p):
        return c
    P, Q, sP, sQ = c
    return (Q, P, sQ, sP)


def clip_cell(shape, poly, breaks, clips):
    """Edges of convex polygon `poly` (counter-clockwise) clipped to the outline, or None when nothing is inside."""
    pieces = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        c = clipped(shape, clips, p, q)
        if c is not None and math.dist(c[0], c[1]) > SNAP:
            pieces.append(c)
    if not pieces:       # cell outside (a cell holding the whole outline would need cells larger than the panel)
        return None
    edges = []
    for i, (P, Q, sP, sQ) in enumerate(pieces):
        edges.append(('line', snap(P), snap(Q)))
        nP, nQ, nsP, nsQ = pieces[(i + 1) % len(pieces)]
        if math.dist(Q, nP) > SNAP:
            need(sQ is not None and nsP is not None, '有格点几乎正好落在包边上（离包边 < %g mm），请调整 offset' % SNAP)
            edges += [norm_arc(shape, e) for e in outline_pieces(shape, sQ, nsP, breaks)]
    return edges


def edge_points(shape, e):
    if e[0] == 'line':
        return [e[1], e[2]]
    k = math.floor(e[1] + 1e-12)
    prim = shape.prims[k % shape.n]
    return [prim.point(e[1] - k + (e[2] - e[1]) * i / ARC_SAMPLES) for i in range(ARC_SAMPLES + 1)]


def cell_area(shape, edges):
    pts = []
    for e in edges:
        pts += edge_points(shape, e)[:-1]
    return hl.polygon_area(pts)


def edge_length(shape, e):
    return math.dist(e[1], e[2]) if e[0] == 'line' else shape.length(e[1], e[2])


def polar_check(shape, offset, array):
    """Boundary rule of the polar array: rings concentric with a circular outline only (the last ring's radial walls
    run to the outline). On straight or elliptic outlines the rings cross the edge at every angle and leave stubs."""
    if array != 'polar':
        return None
    need(shape.kind == 'circle', '环形阵列只用于圆形包边（各圈与包边同心，最外圈的径向壁一直伸到包边）；'
                                 '矩形、圆角矩形、椭圆板请用线性阵列')
    need(abs(offset[0]) <= SNAP and abs(offset[1]) <= SNAP, '环形阵列与圆形包边同心，offset 只能是 0, 0')
    return shape.a / 2


def raw_curved(shape, side, offset, cell='hex', array='linear', inner=None):
    """inner: (r_fit, r_push) of a hole concentric with a circular outline, for a polar array (honeycomb_holes)."""
    outer = polar_check(shape, offset, array)
    polys = hl.cell_polygons(shape.a, shape.b, side, cell, offset, array, outer, inner)
    walls, ends, clips = {}, [], {}
    for poly in polys:
        for p, q in zip(poly, poly[1:] + poly[:1]):
            key = tuple(sorted((snap(p), snap(q))))
            if key in walls:
                continue
            c = clipped(shape, clips, *key)
            if c is None or math.dist(c[0], c[1]) <= SNAP:
                walls[key] = None
                continue
            P, Q, sP, sQ = c
            if sP is not None and sQ is not None and abs(shape.sdf(((P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2))) <= SNAP:
                walls[key] = None            # lies along a straight part of the outline: that is the band
                continue
            walls[key] = (tuple(sorted((snap(P), snap(Q)))), sP, sQ)
            ends += [s for s in (sP, sQ) if s is not None]
    breaks = sorted({round(s, 12) for s in ends} | {float(k) for k in range(shape.n)})
    cells = []
    for poly in polys:
        e = clip_cell(shape, poly, breaks, clips)
        if e is not None and cell_area(shape, e) > SNAP:
            cells.append(e)
    wall_list = sorted(w[0] for w in walls.values() if w is not None)
    band = [('arc', u, v) for u, v in zip(breaks, breaks[1:] + [breaks[0] + shape.n])]
    band = [norm_arc(shape, e) for e in band]
    return cells, wall_list, band


def shortest(shape, side, offset, cell='hex', array='linear'):
    cells, walls, band = raw_curved(shape, side, offset, cell, array)
    return min(min(map(hl.length, walls)), min(edge_length(shape, e) for e in band))


def best_curved_offset(shape, side, steps=12, cell='hex', array='linear'):
    if array == 'polar':
        polar_check(shape, (0., 0.), array)
        return (0., 0.)             # concentric with the circular outline: nothing to search
    else:
        px, py = hl.tiling(cell, side)['period']
    trials = [(i * px / steps, j * py / steps) for i in range(steps) for j in range(steps)]
    def score(o):
        try:
            return round(shortest(shape, side, o, cell, array), 6)
        except LayoutError:      # a lattice point on the outline: not a usable offset
            return -1.
    rank = lambda o: (score(o), -abs(o[0]) - abs(o[1]))
    best = max(trials, key=rank)
    hx, hy = px / steps, py / steps     # one finer pass around the best coarse offset (curved outlines leave stubs)
    best = max([best] + [(best[0] + i * hx / 4, best[1] + j * hy / 4) for i in range(-2, 3) for j in range(-2, 3)],
               key=rank)
    need(score(best) > 0, '找不到可用的蜂窝位置（每个 offset 都有格点落在包边上）')
    return best


def curved_layout(shape, side, offset=(0., 0.), min_wall=None, cell='hex', array='linear'):
    """Layout dict like honeycomb_layout.layout, plus shape / area / perimeter; cells are edge lists."""
    need(side > 0, '蜂窝边长必须为正：%s' % side)
    need(side < min(shape.a, shape.b) / 2, '蜂窝边长 %.3g 相对面板 %.3g x %.3g 太大' % (side, shape.a, shape.b))
    min_wall = CURVED_MIN_WALL * side if min_wall is None else min_wall
    if offset == 'auto':
        offset = best_curved_offset(shape, side, cell=cell, array=array)
    cells, walls, band = raw_curved(shape, side, offset, cell, array)
    short = [w for w in walls if hl.length(w) < min_wall]
    need(not short, '蜂窝壁在包边处被截得太短：%d 段短于 %.3g（最短 %.3g），请调整 offset 或边长'
         % (len(short), min_wall, min(map(hl.length, short), default=0)))
    band_len = [edge_length(shape, e) for e in band]
    need(min(band_len) >= min_wall, '包边被蜂窝壁分得太碎：%d 段短于 %.3g，请调整 offset 或边长'
         % (sum(x < min_wall for x in band_len), min_wall))
    return dict(a=shape.a, b=shape.b, side=side, offset=tuple(offset), shape=shape.kind, radius=shape.r, cells=cells,
                walls=walls, band=band, wall_length=sum(map(hl.length, walls)), band_length=sum(band_len),
                area=shape.area(), perimeter=shape.perimeter(), min_wall=min(map(hl.length, walls)),
                min_band=min(band_len), min_cell_area=min(cell_area(shape, c) for c in cells), **polar_info(shape, side, array))


def polar_info(shape, side, array, inner=0.):
    """array, plus ring depth and ring count of a polar array (the depth is fitted to the outline radius and to a
    concentric hole of radius `inner`)."""
    if array != 'polar':
        return dict(array=array)
    depth, n = hl.polar_ring_depth(shape.a / 2, side, inner)
    return dict(array=array, ring_depth=depth, rings=n)


def check_curved(shape, lay):
    """Every cell line edge is a wall shared by exactly two cells; every cell arc is a band piece used by exactly one
    cell; the cell areas add up to the outline area (to the arc sampling accuracy)."""
    lines, arcs = {}, {}
    for cell in lay['cells']:
        for e in cell:
            if e[0] == 'line':
                key = tuple(sorted((e[1], e[2])))
                lines[key] = lines.get(key, 0) + 1
            else:
                arcs[arc_key(e)] = arcs.get(arc_key(e), 0) + 1
    walls = set(lay['walls'])
    bad = [k for k in lines if k not in walls]
    need(not bad, '有 %d 条格子直边不是蜂窝壁：%s' % (len(bad), bad[:3]))
    need(all(lines.get(w) == 2 for w in walls), '有蜂窝壁不是恰好两个格子的公共边')
    band = {arc_key(e) for e in lay['band']}
    need(set(arcs) == band and all(v == 1 for v in arcs.values()), '格子的包边段和包边分段对不上')
    total = sum(cell_area(shape, c) for c in lay['cells'])
    need(abs(total - lay['area']) <= 2e-4 * lay['area'], '格子面积之和 %.6g 不等于轮廓面积 %.6g' % (total, lay['area']))
    return True
