"""Honeycomb sandwich layout on a rectangle (pure Python, no Rhino): hexagon, square or triangle cells.

Plan view: the edge band runs on the rectangle [0, a] x [0, b] (its mid-plane). The cells come from a tiling
(tiling(): lattice vectors + motif polygons; hex = flat-top regular hexagons of side `side`, quad = squares, tri =
equilateral triangles) anchored at the panel centre plus `offset`, or from a polar array (rings of cells around that
centre, polar_polygons()). Every cell edge is clipped to the rectangle; edges inside become core walls, so walls run
up to the edge band. Interior wall junctions have 3 (hex), 4 (quad) or 6 (tri) walls; lattice edges that fall on
the rectangle sides are band, not walls (along_boundary).

The layout is conformal by construction:
- each cell polygon edge is exactly one wall, or one piece of the band between two consecutive break points;
- band pieces run between consecutive break points (wall ends on the boundary and the four corners).
So the shell model (bottom sheet z = 0, top sheet z = height, walls and band from 0 to height) meets edge to edge.

Coordinates are snapped to SNAP so a point shared by several pieces is the same tuple everywhere.
"""
import math

SNAP = 1e-6


class LayoutError(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise LayoutError(message)


def snap(p):
    return (round(p[0] / SNAP) * SNAP + 0.0, round(p[1] / SNAP) * SNAP + 0.0)


CELLS = ('hex', 'quad', 'tri')
ARRAYS = ('linear', 'polar')
POLAR_CENTER_SIDES = 6


def hexagon(cx, cy, side):
    return [(cx + side * math.cos(math.radians(60 * k)), cy + side * math.sin(math.radians(60 * k))) for k in range(6)]


def tiling(cell, side):
    """Periodic tiling of one cell type: lattice vectors v1, v2, motif polygons (relative to a lattice point) and the
    rectangular period (px, py) of the tiling (used by best_offset).

    - hex: flat-top regular hexagons of side `side`, one per lattice point, centred on it;
    - quad: squares of side `side`, centred on the lattice point;
    - tri: equilateral triangles of side `side`, an up and a down triangle per lattice point (lattice point = vertex).
    """
    h = math.sqrt(3) / 2 * side
    if cell == 'hex':
        return dict(v1=(1.5 * side, h), v2=(0., 2 * h), motif=[hexagon(0., 0., side)], period=(3 * side, 2 * h))
    if cell == 'quad':
        r = side / 2
        return dict(v1=(side, 0.), v2=(0., side), motif=[[(-r, -r), (r, -r), (r, r), (-r, r)]], period=(side, side))
    if cell == 'tri':
        return dict(v1=(side, 0.), v2=(side / 2, h), period=(side, 2 * h),
                    motif=[[(0., 0.), (side, 0.), (side / 2, h)], [(side, 0.), (1.5 * side, h), (side / 2, h)]])
    raise LayoutError('未知的蜂窝格类型：%r（可选 %s）' % (cell, ' / '.join(CELLS)))


def lattice_polygons(a, b, side, cell='hex', offset=(0., 0.)):
    """Unclipped cell polygons of the periodic tiling covering the rectangle, lattice anchored at the panel centre +
    offset. Lattice index i outer, j inner (for hex: column by column, bottom to top)."""
    t = tiling(cell, side)
    (ax, ay), (bx, by) = t['v1'], t['v2']
    ox, oy = a / 2 + offset[0], b / 2 + offset[1]
    margin = max(math.hypot(*p) for poly in t['motif'] for p in poly) + math.hypot(ax, ay) + math.hypot(bx, by)
    det = ax * by - bx * ay
    corners = [(x - ox, y - oy) for x in (-margin, a + margin) for y in (-margin, b + margin)]
    ii = [(x * by - y * bx) / det for x, y in corners]
    jj = [(ax * y - ay * x) / det for x, y in corners]
    out = []
    for i in range(int(math.floor(min(ii))) - 1, int(math.ceil(max(ii))) + 2):
        for j in range(int(math.floor(min(jj))) - 1, int(math.ceil(max(jj))) + 2):
            px, py = ox + i * ax + j * bx, oy + i * ay + j * by
            out += [[(px + x, py + y) for x, y in poly] for poly in t['motif']]
    return out


def polar_rings(radius, side):
    """Sector counts per ring for a polar array: ring k (k >= 1) lies between circles k*side and (k+1)*side.

    Ring 1 has POLAR_CENTER_SIDES sectors (the centre cell is that regular polygon of circumradius `side`); a ring
    doubles its neighbour's count when the sector arc at mid-radius would be longer than sqrt(2) * side."""
    counts = [POLAR_CENTER_SIDES]
    while len(counts) * side < radius:
        k, m = len(counts) + 1, counts[-1]
        counts.append(2 * m if 2 * math.pi * (k + .5) / m > math.sqrt(2) else m)
    return counts


def polar_polygons(a, b, side, cell='quad', offset=(0., 0.)):
    """Unclipped cell polygons of a polar (circular) array centred on the panel centre + offset.

    Circles of radius k*side carry regular polygons with as many vertices as the ring outside them has sectors, so a
    sector of ring k spans one vertex step inside and one or two outside (a quad, or a pentagon where the count
    doubles). cell='quad': those sectors are the cells, the centre is a hexagon. cell='tri': every sector is split
    into triangles and the centre hexagon into six triangles."""
    need(cell in ('quad', 'tri'), '环形阵列只支持 quad / tri 格子，不支持 %r' % (cell,))
    ox, oy = a / 2 + offset[0], b / 2 + offset[1]
    radius = max(math.hypot(x - ox, y - oy) for x in (0., a) for y in (0., b)) + side
    counts = polar_rings(radius, side)
    radii = [k * side for k in range(1, len(counts) + 2)]
    return ring_polygons(ox, oy, radii, counts, cell)


def polar_ring_depth(outer, side, inner=0.):
    """(ring depth, number of rings) of a polar array fitted to a concentric circular outline of radius `outer`.

    Without a centre hole (inner = 0) the centre cell counts as a ring: N = round(outer / side), at least 2, and the
    depth is outer / N, so the last ring ends on the outline. With a concentric hole of radius `inner` the rings run
    from the hole to the outline: N = round((outer - inner) / side), at least 1, depth (outer - inner) / N."""
    if inner > 0:
        n = max(1, int(round((outer - inner) / side)))
        return (outer - inner) / n, n
    n = max(2, int(round(outer / side)))
    return outer / n, n


def polar_circle_polygons(cx, cy, outer, side, cell='quad', inner=None):
    """Polar array fitted to a concentric circular outline of radius `outer` (the boundary rule of the polar array).

    Ring circles at k * depth (polar_ring_depth) carry the vertices as in polar_polygons; the last ring's radial walls
    run on to the outline: its outer vertices are pushed out radially beyond the outline, so clipping to the circle
    gives cells bounded by the outline arc and radial walls of length depth (no stubs).
    inner = (r_fit, r_push): a concentric hole. The rings then start at r_fit (the hole radius) and the first ring's
    inner vertices are pulled in to r_push (inside the hole), so the hole cuts the radial walls at r_fit, again
    without stubs; ring counts start at the smallest 6 x 2^j whose sector arc at mid-ring is <= sqrt(2) x depth.
    The pattern is turned so the seam of the outline and of the hole (their lowest point) lies a third of a sector
    away from the nearest radial wall in every ring (seam_phase)."""
    need(cell in ('quad', 'tri'), '环形阵列只支持 quad / tri 格子，不支持 %r' % (cell,))
    if inner is None:
        depth, n = polar_ring_depth(outer, side)
        counts = polar_rings((n - 1) * depth * (1 - 1e-9), depth)
        need(len(counts) == n - 1, '环形阵列圈数不对')
        radii = [k * depth for k in range(1, n)] + [1.6 * outer]
        return ring_polygons(cx, cy, radii, counts, cell, seam_phase(counts[0]))
    r_fit, r_push = inner
    need(0 < r_push < r_fit < outer, '环形阵列中心孔半径不对：%s' % (inner,))
    depth, n = polar_ring_depth(outer, side, r_fit)
    counts = []
    for k in range(n):
        mid = r_fit + (k + .5) * depth
        m = counts[-1] if counts else POLAR_CENTER_SIDES
        while 2 * math.pi * mid / m > math.sqrt(2) * depth:
            m *= 2
        counts.append(m)
    radii = [r_push] + [r_fit + k * depth for k in range(1, n)] + [1.6 * outer]
    if cell == 'tri':
        # the first ring's diagonals (inner vertex -> outer vertex) cross the hole circle between the radial walls;
        # where depends on how far the inner vertices are pulled in. Pick that radius (inside the smaller hole radius
        # r_min = 2 r_push) so the crossings and the hole's seam (at 1/3 of the first sector, seam_phase) are spread
        # as evenly as possible over the sector.
        radii[0] = first_ring_push(r_fit, 2 * r_push, radii[1], 2 * math.pi / counts[0], len(counts) > 1 and
                                   counts[1] == 2 * counts[0]) or r_push
    return ring_polygons(cx, cy, radii, counts, cell, seam_phase(counts[0]), centre=False)


def crossing(r, r_fit, r_out, phi):
    """Angle at which the segment from (r, 0) (inside the circle r_fit) to (r_out, angle phi) crosses that circle."""
    qx, qy = r_out * math.cos(phi), r_out * math.sin(phi)
    dx, dy = qx - r, qy
    a, b, c = dx * dx + dy * dy, 2 * r * dx, r * r - r_fit * r_fit
    t = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return math.atan2(t * dy, r + t * dx)


def first_ring_push(r_fit, r_min, r_out, dtheta, doubled, samples=400):
    """Radius of the first ring's inner vertices (tri cells round a concentric hole) that makes the smallest gap
    between the wall crossings (radials at 0 and dtheta, the diagonals) and the seam at dtheta / 3 as large as
    possible on the hole circle r_fit and, for a conical hole, also on its smaller circle r_min; None if no radius
    inside r_min works."""
    best, best_gap = None, 0.
    cap = min(r_min, r_fit) * .98
    for i in range(1, samples):
        r = cap * i / samples
        gap = 1.
        for rc in {r_fit, r_min}:
            if doubled:      # the sector's outer vertex at dtheta / 2: diagonals from both inner vertices to it
                f = crossing(r, rc, r_out, dtheta / 2) / dtheta
                marks = [0., f, 1. - f, 1.]
            else:            # one diagonal from the inner vertex to the next outer vertex
                marks = [0., crossing(r, rc, r_out, dtheta) / dtheta, 1.]
            marks = sorted(marks + [1 / 3])
            gap = min([gap] + [b - a for a, b in zip(marks, marks[1:])])
        if gap > best_gap:
            best, best_gap = r, gap
    return best


def seam_phase(m0):
    """Turn of a polar array whose ring counts are m0 x 2^j: the seam angle -pi/2 then sits at 1/3 of a sector of
    the first ring, and so at 1/3 or 2/3 of a sector of every ring (2^j mod 3 is 1 or 2), never near a radial wall."""
    sector = 2 * math.pi / m0
    return 1.5 * math.pi - sector * (math.floor(.75 * m0) + 1 / 3)


def ring_polygons(ox, oy, radii, counts, cell, phase=0., centre=True):
    """Cells of a polar array from its circle radii (len(counts) + 1 of them) and ring sector counts (ring k lies
    between circles k and k + 1 and has counts[k] sectors); centre=True adds the centre cell inside the first circle."""
    circle = [None] + [[(ox + r * math.cos(2 * math.pi * n / m + phase), oy + r * math.sin(2 * math.pi * n / m + phase))
                        for n in range(m)] for r, m in zip(radii, counts + [counts[-1]])]
    first = circle[1]
    if not centre:
        out = []
    elif cell == 'quad':
        out = [list(first)]
    else:
        out = [[(ox, oy), first[n], first[(n + 1) % len(first)]] for n in range(len(first))]
    for k, m in enumerate(counts, start=1):
        inner, outer = circle[k], circle[k + 1]
        step = len(outer) // m
        for n in range(m):
            p0, p1 = inner[n], inner[(n + 1) % m]
            q = [outer[(n * step + s) % len(outer)] for s in range(step + 1)]
            if cell == 'quad':
                out.append([p0, p1] + q[::-1])
            elif step == 1:
                out += [[p0, p1, q[1]], [p0, q[1], q[0]]]
            else:
                out += [[p0, p1, q[1]], [p1, q[2], q[1]], [q[1], q[0], p0]]
    # counter-clockwise like the lattice cells (the curved-outline clipping walks the cell CCW; the ring sectors
    # above come out clockwise)
    signed = lambda poly: sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
    return [poly if signed(poly) > 0 else poly[::-1] for poly in out]


def cell_polygons(a, b, side, cell='hex', offset=(0., 0.), array='linear', outer=None, inner=None):
    """outer: radius of a concentric circular outline, inner: (r_fit, r_push) of a concentric hole; a polar array is
    then fitted to them (polar_circle_polygons)."""
    need(array in ARRAYS, '未知的阵列方式：%r（可选 %s）' % (array, ' / '.join(ARRAYS)))
    need(cell in CELLS, '未知的蜂窝格类型：%r（可选 %s）' % (cell, ' / '.join(CELLS)))
    if array == 'polar' and outer is not None:
        return polar_circle_polygons(a / 2 + offset[0], b / 2 + offset[1], outer, side, cell, inner)
    if array == 'polar':
        return polar_polygons(a, b, side, cell, offset)
    return lattice_polygons(a, b, side, cell, offset)


def cross(p, q, axis, value):
    """Point where segment pq meets the line coord[axis] = value; endpoints ordered so pq and qp agree exactly."""
    p, q = sorted((p, q))
    t = (value - p[axis]) / (q[axis] - p[axis])
    other = 1 - axis
    out = [0., 0.]
    out[axis] = value
    out[other] = p[other] + t * (q[other] - p[other])
    return tuple(out)


def clip_polygon(poly, a, b):
    """Sutherland-Hodgman clip of a convex polygon to [0, a] x [0, b]."""
    for axis, value, keep in ((0, 0., 1), (0, a, -1), (1, 0., 1), (1, b, -1)):
        if not poly:
            return []
        inside = [keep * (p[axis] - value) >= -SNAP for p in poly]
        out = []
        for k, p in enumerate(poly):
            q = poly[(k + 1) % len(poly)]
            if inside[k]:
                out.append(p)
            if inside[k] != inside[(k + 1) % len(poly)]:
                out.append(cross(p, q, axis, value))
        poly = out
    pts = []
    for p in (snap(p) for p in poly):
        if not pts or p != pts[-1]:
            pts.append(p)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return pts


def clip_segment(p, q, a, b):
    """Clip segment pq to the rectangle; None when nothing of positive length is inside."""
    for axis, value, keep in ((0, 0., 1), (0, a, -1), (1, 0., 1), (1, b, -1)):
        dp, dq = keep * (p[axis] - value), keep * (q[axis] - value)
        if dp < -SNAP and dq < -SNAP:
            return None
        if dp < -SNAP:
            p = cross(p, q, axis, value)
        elif dq < -SNAP:
            q = cross(p, q, axis, value)
    p, q = snap(p), snap(q)
    return None if p == q else tuple(sorted((p, q)))


def polygon_area(poly):
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))) / 2


def on_boundary(p, a, b):
    return min(abs(p[0]), abs(p[0] - a), abs(p[1]), abs(p[1] - b)) <= SNAP


def along_boundary(seg, a, b):
    """True when the whole segment lies on one side of the rectangle."""
    (x0, y0), (x1, y1) = seg
    return any(abs(u0 - v) <= SNAP and abs(u1 - v) <= SNAP for u0, u1, v in ((x0, x1, 0.), (x0, x1, a), (y0, y1, 0.), (y0, y1, b)))


def length(seg):
    return math.dist(*seg)


def band_pieces(a, b, walls):
    """Perimeter pieces between consecutive break points (wall ends on the boundary + corners), counter-clockwise."""
    sides = [((0., 0.), (a, 0.)), ((a, 0.), (a, b)), ((a, b), (0., b)), ((0., b), (0., 0.))]
    ends = {p for w in walls for p in w if on_boundary(p, a, b)}
    pieces = []
    for s, e in sides:
        axis = 0 if s[1] == e[1] else 1
        lo, hi = sorted((s[axis], e[axis]))
        fixed = s[1 - axis]
        ts = sorted({lo, hi} | {p[axis] for p in ends if abs(p[1 - axis] - fixed) <= SNAP and lo < p[axis] < hi})
        pts = [snap((t, fixed) if axis == 0 else (fixed, t)) for t in ts]
        pieces += [(p, q) for p, q in zip(pts, pts[1:])]
    return pieces


def raw_layout(a, b, side, offset, cell='hex', array='linear'):
    cells, walls = [], {}
    for poly in cell_polygons(a, b, side, cell, offset, array):
        clipped = clip_polygon(poly, a, b)
        if len(clipped) >= 3 and polygon_area(clipped) > SNAP:
            cells.append(clipped)
        for p, q in zip(poly, poly[1:] + poly[:1]):
            seg = clip_segment(p, q, a, b)
            if seg and not along_boundary(seg, a, b):
                walls[seg] = True
    return cells, sorted(walls)


def shortest_piece(a, b, side, offset, cell='hex', array='linear'):
    _, walls = raw_layout(a, b, side, offset, cell, array)
    return min(min(map(length, walls)), min(map(length, band_pieces(a, b, walls))))


def best_offset(a, b, side, steps=12, cell='hex', array='linear'):
    """Lattice offset (within one period) that makes the shortest wall stub / band piece as long as possible.

    The period is the cell type's rectangular lattice period (tiling()['period']); for a polar array the centre is
    searched over one side x side square. Called only when the user asks for offset='auto'; the chosen offset is
    returned in the layout."""
    px, py = (side, side) if array == 'polar' else tiling(cell, side)['period']
    trials = [(i * px / steps, j * py / steps) for i in range(steps) for j in range(steps)]
    return max(trials, key=lambda o: (round(shortest_piece(a, b, side, o, cell, array), 6), -abs(o[0]) - abs(o[1])))


def layout(a, b, side, offset=(0., 0.), min_wall=None, cell='hex', array='linear'):
    """Cells, walls and band pieces of a honeycomb in the rectangle. Raises LayoutError on short stubs.

    cell: 'hex' | 'quad' | 'tri' (side = cell edge length); array: 'linear' (periodic lattice) | 'polar' (rings of
    cells around the panel centre + offset, side = ring depth; quad or tri only).
    offset='auto' searches one lattice period for the offset with the longest shortest piece (see best_offset)."""
    need(a > 0 and b > 0, '面板尺寸必须为正：a=%s, b=%s' % (a, b))
    need(side > 0, '蜂窝边长必须为正：%s' % side)
    need(side < min(a, b) / 2, '蜂窝边长 %.3g 相对面板 %.3g x %.3g 太大' % (side, a, b))
    need(cell in CELLS, '未知的蜂窝格类型：%r（可选 %s）' % (cell, ' / '.join(CELLS)))
    need(array in ARRAYS, '未知的阵列方式：%r（可选 %s）' % (array, ' / '.join(ARRAYS)))
    need(array != 'polar' or cell != 'hex', '环形阵列只支持 quad / tri 格子，不支持 hex')
    min_wall = .15 * side if min_wall is None else min_wall
    if offset == 'auto':
        offset = best_offset(a, b, side, cell=cell, array=array)
    cells, walls = raw_layout(a, b, side, offset, cell, array)
    short = [w for w in walls if length(w) < min_wall]
    need(not short, '蜂窝壁在包边处被截得太短：%d 段短于 %.3g（最短 %.3g），请调整 offset 或边长'
         % (len(short), min_wall, min(map(length, short), default=0)))
    band = band_pieces(a, b, walls)
    short_band = [p for p in band if length(p) < min_wall]
    need(not short_band, '包边被蜂窝壁分得太碎：%d 段短于 %.3g，请调整 offset 或边长' % (len(short_band), min_wall))
    return dict(a=a, b=b, side=side, offset=tuple(offset), cells=cells, walls=walls, band=band,
                wall_length=sum(map(length, walls)), band_length=sum(map(length, band)),
                min_wall=min(map(length, walls)), min_band=min(map(length, band)),
                min_cell_area=min(map(polygon_area, cells)))


def check_conformal(lay):
    """Every cell edge must be a wall or a band piece, and every wall and interior band piece a cell edge."""
    edges = {}
    for poly in lay['cells']:
        for p, q in zip(poly, poly[1:] + poly[:1]):
            key = tuple(sorted((p, q)))
            edges[key] = edges.get(key, 0) + 1
    walls = set(lay['walls'])
    band = {tuple(sorted(p)) for p in lay['band']}
    bad = [e for e in edges if e not in walls and e not in band]
    need(not bad, '有 %d 条蜂窝格边既不是壁也不是包边段：%s' % (len(bad), bad[:3]))
    need(all(edges.get(w) == 2 for w in walls), '有蜂窝壁不是恰好两个格子的公共边')
    need(all(edges.get(p) == 1 for p in band), '有包边段不是恰好一个格子的边')
    area = sum(map(polygon_area, lay['cells']))
    need(abs(area - lay['a'] * lay['b']) <= 1e-6 * lay['a'] * lay['b'], '格子面积之和 %.6g 不等于面板面积' % area)
    return True


def sheet_mass_terms(lay, height, t_face, t_core, t_band, band=True):
    """Shell areas x thickness (mm^3): two sheets, core walls, edge band — what a shell model integrates."""
    sheets = 2 * lay.get('area', lay['a'] * lay['b']) * t_face      # curved outlines carry their area
    core = lay['wall_length'] * height * t_core
    edge = lay['band_length'] * height * t_band if band else 0.
    return dict(sheets=sheets, core=core, band=edge, total=sheets + core + edge)


def sandwich_ss_frequency(a, b, d, t_face, t_core, side, e, nu, rho, m=1, n=1):
    """Simply supported sandwich plate (Navier, thin faces + shear-deformable hex core), Hz; all lengths in m.

    D = E t_f d^2 / (2 (1 - nu^2)) + 2 E t_f^3 / (12 (1 - nu^2)),  S = G_c d (core height = d in a mid-surface model),
    G_c = 0.577 (t_c / l) G (Gibson-Ashby, regular hexagon, single walls).
    Mass per area: rho (2 t_f + d t_c 2 / (sqrt(3) l)).
    1 / w^2 = 1 / w_b^2 + 1 / w_s^2  with  w_b^2 = D k^4 / mu,  w_s^2 = S k^2 / mu.
    """
    g = e / (2 * (1 + nu))
    big_d = e * t_face * d ** 2 / (2 * (1 - nu ** 2)) + 2 * e * t_face ** 3 / (12 * (1 - nu ** 2))
    gc = math.sqrt(3) / 3 * (t_core / side) * g
    shear = gc * d
    mu = rho * (2 * t_face + d * t_core * 2 / (math.sqrt(3) * side))
    k2 = (m * math.pi / a) ** 2 + (n * math.pi / b) ** 2
    wb2, ws2 = big_d * k2 ** 2 / mu, shear * k2 / mu
    w = math.sqrt(1 / (1 / wb2 + 1 / ws2))
    return dict(f=w / (2 * math.pi), f_bending=math.sqrt(wb2) / (2 * math.pi), D=big_d, S=shear, mu=mu)
