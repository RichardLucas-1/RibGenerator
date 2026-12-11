"""Cylindrical holes with a hole wall (insert ring) through the honeycomb sandwich panel (pure Python).

A hole is a circle (centre, radius) in the panel plane. Its wall is a vertical cylinder from z = 0 to z = height, like
an inner edge band: core walls are cut where they meet it, the cells follow the circle there, and the hole wall is
split at every wall end and at its seam (s = 0, the circle's lowest point), so sheets, walls, band and hole walls meet
edge to edge (check_holes_layout).

Placement rules (checked, errors are never repaired):
- radius >= cell side: the circle then always crosses walls (a hole inside one cell would need a face with a hole);
- gap hole edge .. outline >= HOLE_OUTLINE_GAP x side: cells touching a hole are whole lattice cells (straight edges);
- gap between hole edges >= HOLE_HOLE_GAP x side: a cell touches at most one hole.
Hole edges in cells: ('hole', i, s_from, s_to) going clockwise around hole i (the cell keeps the hole on its right),
inside one turn (split at the seam). Hole band pieces: ('hole', i, s0, s1) counter-clockwise, s0 < s1.

Conical holes (radius r at the bottom sheet z = 0, r_top at the top sheet z = height; flat sheets only): the layout is
made three times with the holes as cylinders — at the smaller radius (the walls: each runs from the smaller circle
outward and is trimmed by the cone in Rhino), at the bottom radius (bottom sheet cells) and at the top radius (top
sheet cells). A wall line at distance d from the axis lies outside the cone over the height
h clamp((d - r_min) / (r_max - r_min), 0, 1) (at the bottom when the narrow end is at the bottom, else at the top), so
a trimmed wall's area is the integral of that along the wall (wall_area: the independent check of the Rhino faces).
The placement rules use the larger radius for the gaps and the smaller one for radius >= side.
With a polar array, a hole concentric with the circular outline fixes where the rings start (polar_inner).
"""
import math

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_layout as hl
from experiments.honeycomb_layout import LayoutError, need, snap, SNAP

HOLE_OUTLINE_GAP = 2.5
HOLE_HOLE_GAP = 2.


class Hole:
    """Hole of radius r at the bottom sheet and r_top at the top sheet (r_top None: a cylinder)."""

    def __init__(self, x, y, r, r_top=None):
        self.c, self.r = (float(x), float(y)), float(r)
        self.rt = self.r if r_top is None else float(r_top)

    @property
    def cone(self):
        return abs(self.rt - self.r) > SNAP

    @property
    def rmin(self):
        return min(self.r, self.rt)

    @property
    def rmax(self):
        return max(self.r, self.rt)

    def at(self, radius):
        """The cylinder on this hole's axis with the given radius."""
        return Hole(self.c[0], self.c[1], radius)

    def spec(self):
        return [self.c[0], self.c[1], self.r] + ([self.rt] if self.cone else [])

    def avail(self, p, height):
        """Height of the part of the vertical line at p (0 .. height) that lies outside the hole."""
        d = math.dist(p, self.c)
        if not self.cone:
            return height if d >= self.r - SNAP else 0.
        return height * min(1., max(0., (d - self.rmin) / (self.rmax - self.rmin)))

    def point(self, s):
        th = 2 * math.pi * s - math.pi / 2
        return (self.c[0] + self.r * math.cos(th), self.c[1] + self.r * math.sin(th))

    def param(self, p):
        th = math.atan2(p[1] - self.c[1], p[0] - self.c[0])
        s = ((th + math.pi / 2) / (2 * math.pi)) % 1.
        return 0. if s > 1 - 1e-12 else s       # a wall end right at the seam: s = 0 (not 0.9999999999999), as its break

    def inside(self, p):
        return math.dist(p, self.c) < self.r - SNAP

    def interval(self, p, q):
        """(t_in, t_out) where segment pq runs inside the disk, clipped to [0, 1], or None."""
        dx, dy = q[0] - p[0], q[1] - p[1]
        fx, fy = p[0] - self.c[0], p[1] - self.c[1]
        A, B, C = dx * dx + dy * dy, 2 * (fx * dx + fy * dy), fx * fx + fy * fy - self.r * self.r
        disc = B * B - 4 * A * C
        if A == 0 or disc <= 0:
            return None
        t0, t1 = (-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)
        t0, t1 = max(t0, 0.), min(t1, 1.)
        return (t0, t1) if t1 - t0 > 1e-12 else None


def check_placement(shape, holes, side):
    for i, h in enumerate(holes):
        need(h.r > 0 and h.rt > 0, '孔 %d 的半径必须为正' % (i + 1))
        need(h.rmin >= side, '孔 %d 半径 %.3g 小于胞元边长 %.3g：孔要比一个蜂窝格大' % (i + 1, h.rmin, side))
        gap = -shape.sdf(h.c) - h.rmax
        need(gap >= HOLE_OUTLINE_GAP * side, '孔 %d 离包边太近：孔边到包边 %.3g mm，至少 %.3g mm（%.3g 倍边长）'
             % (i + 1, gap, HOLE_OUTLINE_GAP * side, HOLE_OUTLINE_GAP))
        for j in range(i):
            g = math.dist(h.c, holes[j].c) - h.rmax - holes[j].rmax
            need(g >= HOLE_HOLE_GAP * side, '孔 %d 和孔 %d 太近：孔边间距 %.3g mm，至少 %.3g mm'
                 % (j + 1, i + 1, g, HOLE_HOLE_GAP * side))


def cuts(holes, key, cache):
    """Disk intervals on the canonical (sorted) segment key, per hole: {i: (t_in, t_out, P_in, P_out)} (snapped)."""
    if key not in cache:
        p, q = key
        at = lambda t: snap((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
        found = {}
        for i, h in enumerate(holes):
            iv = h.interval(p, q)
            if iv is not None:
                found[i] = (iv[0], iv[1], at(iv[0]), at(iv[1]))
        cache[key] = found
    return cache[key]


def cut_walls(walls, holes, cache):
    """Walls with the hole disks taken out; {hole: [s of wall ends on it]}."""
    out, ends = [], {i: [] for i in range(len(holes))}
    for key in walls:
        p, q = key
        pieces = [(0., p)]
        cut = sorted(cuts(holes, key, cache).items(), key=lambda kv: kv[1][0])
        segs, start = [], (0., p, None)
        for i, (t0, t1, P0, P1) in cut:
            segs.append((start, (t0, P0, i)))
            start = (t1, P1, i)
        segs.append((start, (1., q, None)))
        for (ta, A, ia), (tb, B, ib) in segs:
            if math.dist(A, B) <= SNAP:
                continue
            out.append(tuple(sorted((A, B))))
            for P, i in ((A, ia), (B, ib)):
                if i is not None:
                    ends[i].append(holes[i].param(P))
    return sorted(out), ends


def oriented(holes, key, cache, p):
    """Hole crossings on the edge p -> other end of key, in walking order: [(t, point, hole, kind)], kind 'in'/'out'."""
    events = []
    flip = key[0] != p
    for i, (t0, t1, P0, P1) in cuts(holes, key, cache).items():
        for t, P, kind in ((t0, P0, 'in'), (t1, P1, 'out')):
            if 1e-12 < t < 1 - 1e-12:
                events.append((1 - t if flip else t, P, i, ('out' if kind == 'in' else 'in') if flip else kind))
    return sorted(events)


def cw_arc(i, s_from, s_to):
    """Clockwise hole edge(s) from s_from to s_to, split at the seam."""
    if s_to < s_from - 1e-12:
        return [('hole', i, s_from, s_to)]
    pieces = []
    if s_from > 1e-12:
        pieces.append(('hole', i, s_from, 0.))
    if s_to < 1 - 1e-12:
        pieces.append(('hole', i, 1., s_to))
    return pieces


def cut_cell(edges, holes, cache):
    """Cell (edge list, CCW) minus the hole disks it meets: list of cells (a hole can split a cell in two).

    Boundary nodes in order: each vertex, then the hole crossings on the edge after it ('in' = going into a disk,
    'out' = leaving it). A loop starts at an 'out' node and walks forward along the cell; at an 'in' node it goes round
    that hole clockwise to the nearest 'out' node of the same hole, and goes on from there until it is back."""
    lines = [e for e in edges if e[0] == 'line']
    touched = any(cuts(holes, tuple(sorted((e[1], e[2]))), cache) for e in lines)
    if not touched:
        return [] if lines and any(h.inside(lines[0][1]) for h in holes) else [edges]
    need(len(lines) == len(edges), '孔碰到了被包边截过的格子（检查孔离包边的距离）')
    pts = [e[1] for e in edges]
    n = len(pts)
    nodes = []
    for k in range(n):
        nodes.append(('v', pts[k], None))
        for t, P, i, kind in oriented(holes, tuple(sorted((pts[k], pts[(k + 1) % n]))), cache, pts[k]):
            nodes.append((kind, P, i))
    outs = [j for j, nd in enumerate(nodes) if nd[0] == 'out']
    if not outs:            # every edge runs inside the disk: the whole cell is in the hole
        need(all(any(h.inside(p) or abs(math.dist(p, h.c) - h.r) <= SNAP for h in holes) for p in pts),
             '有格点几乎正好落在孔边上，请调整 offset')
        return []
    used, cells = set(), []
    for start in outs:
        if start in used:
            continue
        loop, j = [], start
        for _ in range(2 * len(nodes) + 2):
            used.add(j)
            nxt = (j + 1) % len(nodes)
            P, Q = nodes[j][1], nodes[nxt][1]
            if math.dist(P, Q) > SNAP:
                loop.append(('line', P, Q))
            if nodes[nxt][0] == 'in':
                i = nodes[nxt][2]
                h = holes[i]
                s_in = h.param(Q)
                cand = [o for o in outs if nodes[o][2] == i]
                o = min(cand, key=lambda o: (s_in - h.param(nodes[o][1])) % 1. or 1.)
                loop += cw_arc(i, s_in, h.param(nodes[o][1]))
                j = o
            else:
                need(nodes[nxt][0] == 'v', '开孔裁剪出错：出孔点后面又是出孔点')
                j = nxt
            if j == start:
                break
        else:
            raise LayoutError('开孔裁剪没有闭合')
        cells.append(loop)
    return cells


def norm(e):
    """Key of a hole edge: (hole, low s, high s)."""
    return (e[1], round(min(e[2], e[3]), 9), round(max(e[2], e[3]), 9))


def polar_inner(shape, holes, array):
    """(r_fit, r_push) of the hole concentric with a circular outline, for a polar array: the rings start at its
    larger radius, the first ring's inner vertices sit at half its smaller radius (inside the hole); None if there is
    no such hole."""
    if array != 'polar' or shape.kind != 'circle':
        return None
    centre = (shape.a / 2, shape.b / 2)
    mid = [h for h in holes if math.dist(h.c, centre) <= SNAP]
    return (mid[0].rmax, .5 * mid[0].rmin) if mid else None


def holes_layout(shape, side, holes, offset='auto', min_wall=None, cell='hex', array='linear'):
    """curved_layout of the outline with the holes cut out: adds holes, hole_band, hole_length; area without holes.

    With conical holes it is the layout with every hole at its smaller radius (walls, cylindrical hole walls) plus
    sheets = {'bottom': cells, 'top': cells} and area_bottom / area_top from the layouts at the bottom / top radii,
    and holes = [x, y, r, r_top] for the cones (wall_area gives the trimmed wall area)."""
    need(holes, '没有孔')
    check_placement(shape, holes, side)
    min_wall = hb.CURVED_MIN_WALL * side if min_wall is None else min_wall
    inner = polar_inner(shape, holes, array)
    variants = [[h.at(h.rmin) for h in holes]]
    if any(h.cone for h in holes):
        variants += [[h.at(h.r) for h in holes], [h.at(h.rt) for h in holes]]
    if offset == 'auto':
        offset = best_offset(shape, side, variants, cell, array, inner=inner)
    lays = [checked(shape, hs, build(shape, side, hs, offset, cell, array, inner), min_wall) for hs in variants]
    lay = lays[0]
    if len(lays) > 1:
        lay.update(sheets=dict(bottom=lays[1]['cells'], top=lays[2]['cells']), area_bottom=lays[1]['area'],
                   area_top=lays[2]['area'], hole_band_bottom=lays[1]['hole_band'], hole_band_top=lays[2]['hole_band'],
                   holes=[h.spec() for h in holes], min_wall=min(l['min_wall'] for l in lays),
                   min_band=min(l['min_band'] for l in lays), min_hole_piece=min(l['min_hole_piece'] for l in lays))
    lay.update(hb.polar_info(shape, side, array, inner[0] if inner else 0.))
    return lay


def checked(shape, holes, lay, min_wall):
    """Reject short walls and short band / hole wall pieces of one layout; adds min_wall, min_band, min_hole_piece."""
    short = [w for w in lay['walls'] if hl.length(w) < min_wall]
    need(not short, '蜂窝壁被截得太短（包边或孔边）：%d 段短于 %.3g（最短 %.3g），请调整 offset 或边长'
         % (len(short), min_wall, min(map(hl.length, short), default=0)))
    hole_len = [2 * math.pi * holes[e[1]].r * (e[3] - e[2]) for e in lay['hole_band']]
    band_len = [hb.edge_length(shape, e) for e in lay['band']]
    need(min(band_len + hole_len) >= min_wall, '包边或孔壁被蜂窝壁分得太碎：最短 %.3g，至少 %.3g'
         % (min(band_len + hole_len), min_wall))
    lay.update(min_wall=min(map(hl.length, lay['walls'])), min_band=min(band_len), min_hole_piece=min(hole_len))
    return lay


def build(shape, side, holes, offset, cell='hex', array='linear', inner=None):
    """Layout with cylindrical holes (each Hole's bottom radius r)."""
    cells0, walls0, band = hb.raw_curved(shape, side, offset, cell, array, inner)
    for h in holes:         # a lattice point on a hole circle only touches it: the cut is not defined there
        need(all(abs(math.dist(p, h.c) - h.r) > 1e-6 for w in walls0 for p in w),
             '有格点正好落在孔边上（孔中心 %.4g, %.4g，半径 %.4g），请调整孔的位置或半径' % (h.c[0], h.c[1], h.r))
    cache = {}
    walls, ends = cut_walls(walls0, holes, cache)
    cells = [c for e in cells0 for c in cut_cell(e, holes, cache)]
    hole_band = []
    for i, h in enumerate(holes):
        breaks = sorted({round(s, 12) for s in ends[i]} | {0.})
        for u, v in zip(breaks, breaks[1:] + [1.]):
            hole_band.append(('hole', i, u, v))
    area = shape.area() - sum(math.pi * h.r ** 2 for h in holes)
    return dict(a=shape.a, b=shape.b, side=side, offset=tuple(offset), shape=shape.kind, radius=shape.r, cells=cells,
                walls=walls, band=band, holes=[(h.c[0], h.c[1], h.r) for h in holes], hole_band=hole_band,
                wall_length=sum(map(hl.length, walls)), band_length=sum(hb.edge_length(shape, e) for e in band),
                hole_length=sum(2 * math.pi * h.r for h in holes), area=area, perimeter=shape.perimeter(),
                min_cell_area=min(cell_area(shape, holes, c) for c in cells))


def best_offset(shape, side, variants, cell='hex', array='linear', steps=12, inner=None):
    """variants: lists of cylindrical holes (one per sheet radius of conical holes); the shortest piece over all of
    them is made as long as possible."""
    if array == 'polar':
        hb.polar_check(shape, (0., 0.), array)
        return (0., 0.)
    px, py = hl.tiling(cell, side)['period']

    def one(o, holes):
        lay = build(shape, side, holes, o, cell, array, inner)
        pieces = [hl.length(w) for w in lay['walls']] + [hb.edge_length(shape, e) for e in lay['band']] + \
                 [2 * math.pi * holes[e[1]].r * (e[3] - e[2]) for e in lay['hole_band']]
        return min(pieces)

    def score(o):
        try:
            return round(min(one(o, hs) for hs in variants), 6)
        except LayoutError:
            return -1.
    trials = [(i * px / steps, j * py / steps) for i in range(steps) for j in range(steps)]
    best = max(trials, key=lambda o: (score(o), -abs(o[0]) - abs(o[1])))
    need(score(best) > 0, '找不到可用的蜂窝位置')
    return best


def edge_pts(shape, holes, e, n=hb.ARC_SAMPLES):
    if e[0] == 'hole':
        h = holes[e[1]]
        return [h.point(e[2] + (e[3] - e[2]) * k / n) for k in range(n + 1)]
    return hb.edge_points(shape, e)


def cell_area(shape, holes, edges):
    pts = []
    for e in edges:
        pts += edge_pts(shape, holes, e)[:-1]
    return hl.polygon_area(pts)


def check_holes_layout(shape, holes, lay):
    """As check_curved, plus: every cell hole edge is a hole band piece used by exactly one cell; areas add up."""
    lines, arcs, hedges = {}, {}, {}
    for cell in lay['cells']:
        for e in cell:
            if e[0] == 'line':
                key = tuple(sorted((e[1], e[2])))
                lines[key] = lines.get(key, 0) + 1
            elif e[0] == 'arc':
                arcs[hb.arc_key(e)] = arcs.get(hb.arc_key(e), 0) + 1
            else:
                hedges[norm(e)] = hedges.get(norm(e), 0) + 1
    walls = set(lay['walls'])
    bad = [k for k in lines if k not in walls]
    need(not bad, '有 %d 条格子直边不是蜂窝壁：%s' % (len(bad), bad[:3]))
    need(all(lines.get(w) == 2 for w in walls), '有蜂窝壁不是恰好两个格子的公共边')
    need(set(arcs) == {hb.arc_key(e) for e in lay['band']} and all(v == 1 for v in arcs.values()),
         '格子的包边段和包边分段对不上')
    need(set(hedges) == {norm(e) for e in lay['hole_band']} and all(v == 1 for v in hedges.values()),
         '格子的孔边和孔壁分段对不上')
    total = sum(cell_area(shape, holes, c) for c in lay['cells'])
    need(abs(total - lay['area']) <= 2e-4 * lay['area'], '格子面积之和 %.6g 不等于开孔后的面积 %.6g' % (total, lay['area']))
    return True


def gauss_legendre(n=20):
    """Gauss-Legendre nodes and weights on [0, 1] (Newton on the Legendre polynomial, pure Python)."""
    out = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - .25) / (n + .5))
        for _ in range(100):
            p0, p1 = 1., x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15:
                break
        out.append(((x + 1) / 2, 1 / ((1 - x * x) * dp * dp)))
    return out


GAUSS = gauss_legendre()


def wall_area(wall, holes, height):
    """Area of the vertical wall over segment `wall` (0 .. height) outside every conical hole: the integral of
    Hole.avail along it, in pieces split where the wall crosses the circles r_min / r_max (kinks of the integrand)."""
    p, q = wall
    length = math.dist(p, q)
    near = [h for h in holes if h.cone and h.at(h.rmax).interval(p, q) is not None]
    if not near:
        return length * height
    ts = {0., 1.}
    for h in near:
        for r in (h.rmin, h.rmax):
            ts |= set(h.at(r).interval(p, q) or ())
    ts = sorted(ts)
    total = 0.
    for t0, t1 in zip(ts, ts[1:]):
        for x, w in GAUSS:
            t = t0 + (t1 - t0) * x
            pt = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
            total += w * (t1 - t0) * min(h.avail(pt, height) for h in near)
    return total * length


def core_area(lay, height):
    """Wall area of a layout, the walls trimmed by its conical holes."""
    holes = [Hole(*h) for h in lay.get('holes', ())]
    return sum(wall_area(w, holes, height) for w in lay['walls'])


def hole_wall_area(hole, height):
    """Lateral area of a hole wall: 2 pi r h for a cylinder, pi (r + r_top) x slant height for a cone."""
    return math.pi * (hole.r + hole.rt) * math.hypot(height, hole.rt - hole.r)
