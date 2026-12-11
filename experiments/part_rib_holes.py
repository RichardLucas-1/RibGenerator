"""Cut lightening holes in straight and curved rib webs."""

from dataclasses import dataclass
import math
import time

from experiments.part_ribs import CAD_TOL, RibError, need, inside

EXTRA = .2            # mm the cutter reaches beyond each rib face (inside the checked gap)
OUTLINE = 36          # points on the hole outline and on its margin ring
AUTO_SLACK = .1       # mm an auto stretch must exceed the hole + margins (a hole touching the limit fails the check)
BEND = .5             # mm a curved web's face may lie off its nominal half width within a hole's margin ring
QUAD_R, QUAD_T = 8, 32   # Gauss-Legendre nodes in the radius, uniform nodes in the angle (removed volume of a curved web)
PICK_TOL = 5.         # mm: a picked point at most this far (in plan) from a rib's centre line
PICK_STEP = .5        # mm between the centre line samples a picked point is matched against
PICK_TIE = .01        # mm: plan distances this close are a tie (mirrored ribs), decided by the distance in space
PICK_SPREAD = .8      # the ribs' mean up direction must keep this share of its length: a cylinder panel up to about
                      # +-70 deg passes, a whole cylinder (2 / pi = 0.64 after turning the opposite ones) not (pick_direction)


@dataclass(frozen=True)
class HoleSpec:
    targets: object = 'all'     # 'all' or tuple of rib numbers (1-based, as listed in the status)
    positions: object = (.5,)   # fractions of the rib length, or 'auto'
    height: float = .5          # fraction of the rib height
    a: float = 3.               # mm, radius along the rib (circle radius when b == 0)
    b: float = 0.               # mm, radius up the rib; 0 = circle
    angle: float = 0.           # deg, ellipse turned in the rib plane
    margin: float = 1.          # mm of web kept round every hole
    picks: tuple = ()           # picked points (x, y, z): one hole each, on the nearest rib (module docstring)

    def __post_init__(self):
        for name in ('height', 'a', 'b', 'angle', 'margin'):
            v = getattr(self, name)
            need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), '孔参数 {} 必须是有限数值'.format(name))
        need(0 < self.height < 1, '孔高度位置须在 0～1 之间（不含端点）')
        need(self.a > 0 and self.b >= 0, '孔半径须 > 0，椭圆第二半轴须 ≥ 0（0 表示圆孔）')
        need(self.margin >= 0, '孔边留量须 ≥ 0')
        need(self.targets == 'all' or (isinstance(self.targets, tuple) and self.targets and
                                       all(isinstance(t, int) and not isinstance(t, bool) and t >= 1 for t in self.targets)),
             '开孔的筋须为 all 或筋编号（从 1 开始）')
        need(self.positions == 'auto' or (isinstance(self.positions, tuple) and self.positions and
                                          all(isinstance(p, (int, float)) and not isinstance(p, bool) and 0 < p < 1
                                              for p in self.positions)),
             '孔沿筋长位置须为 auto 或 0～1 之间（不含端点）的数')

        need(isinstance(self.picks, tuple) and all(
            isinstance(p, tuple) and len(p) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                       and math.isfinite(v) for v in p) for p in self.picks),
             '点选的孔位须为 (x, y, z) 点')

    @property
    def radii(self):
        return self.a, self.b or self.a


def split_tokens(text):
    s = str(text)
    for sep in ('，', '、', ';', '；', '\n', '\r', '\t'):
        s = s.replace(sep, ',')
    return [t for chunk in s.split(',') for t in chunk.split()]


def parse_targets(text):
    """'all' / empty -> 'all'; '1, 3' -> (1, 3) (rib numbers as listed in the status)."""
    if text is None or not str(text).strip() or str(text).strip().lower() in ('all', '全部'):
        return 'all'
    out = []
    for k, t in enumerate(split_tokens(text), 1):
        try:
            v = int(t)
        except ValueError:
            raise RibError('开孔的筋第 {} 项“{}”不是整数编号'.format(k, t))
        need(v >= 1, '开孔的筋编号从 1 开始：' + t)
        if v not in out:
            out.append(v)
    return tuple(out)


def parse_positions(text):
    """'auto' / empty -> 'auto'; '0.25, 0.75' -> (0.25, 0.75)."""
    if text is None or not str(text).strip() or str(text).strip().lower() in ('auto', '自动'):
        return 'auto'
    out = []
    for k, t in enumerate(split_tokens(text), 1):
        try:
            v = float(t)
        except ValueError:
            raise RibError('孔沿筋长位置第 {} 项“{}”不是数字'.format(k, t))
        need(math.isfinite(v) and 0 < v < 1, '孔沿筋长位置第 {} 项须在 0～1 之间（不含端点）'.format(k))
        out.append(v)
    return tuple(sorted(out))


def outline(a, b, angle, offset=0., n=OUTLINE):
    """Points (x, y) of the ellipse x = a cos t, y = b sin t turned by angle (deg), each moved
    `offset` along the outward normal (the exact offset curve at those points)."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    out = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x, y = a * math.cos(t), b * math.sin(t)
        nx, ny = b * math.cos(t), a * math.sin(t)
        k = math.hypot(nx, ny)
        x, y = x + offset * nx / k, y + offset * ny / k
        out.append((x * c - y * s, x * s + y * c))
    return out


def in_ellipse(a, b, angle, x, y):
    """(x, y) relative to the centre lies strictly inside the turned ellipse."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    u, v = x * c + y * s, -x * s + y * c
    return (u / a) ** 2 + (v / b) ** 2 < 1.


def half_extent(a, b, angle):
    """Half extent of the turned ellipse along the rib (x) and up it (y)."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return math.hypot(a * c, b * s), math.hypot(a * s, b * c)


def gauss_legendre(n):
    """Nodes and weights of the n-point Gauss-Legendre rule on [0, 1] (Newton on the Legendre polynomial)."""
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
        out.append(((1 - x) / 2, 1 / ((1 - x * x) * dp * dp)))   # weight 2 / ((1 - x^2) p'^2), halved for [0, 1]
    return sorted(out)


def ellipse_nodes(a, b, angle, nr=QUAD_R, nt=QUAD_T):
    """[(x, y, weight)] over the turned ellipse (x along the rib): sum(weight f(x, y)) ~ the integral of f over it.
    x = a r cos t, y = b r sin t (then turned), dA = a b r dr dt; Gauss-Legendre in r, uniform in t (periodic)."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    out = []
    for r, w in gauss_legendre(nr):
        for j in range(nt):
            t = 2 * math.pi * (j + .5) / nt
            x, y = a * r * math.cos(t), b * r * math.sin(t)
            out.append((x * c - y * s, x * s + y * c, w * a * b * r * 2 * math.pi / nt))
    return out


def curved_crossings(hits, half, length, bend=BEND, tol=1e-6):
    """A check line of half length `length` across a curved web, centred on the hole's mid plane, crossing the solid's
    boundary at `hits` (distances from its start): (ok, the farther face beyond the nominal half width, thickness).
    ok: exactly two crossings, one on each side of the centre, each within bend of the nominal half width."""
    pts = []
    for h in sorted(hits):
        if not pts or h - pts[-1] > tol:
            pts.append(h)
    if len(pts) != 2:
        return False, None, None
    lo, hi = pts[0] - length, pts[1] - length
    if not lo < 0 < hi:          # not this web's two faces (e.g. a crossing rib beside): no bend to report
        return False, None, None
    if abs(-lo - half) > bend or abs(hi - half) > bend:
        return False, max(abs(-lo - half), abs(hi - half)), hi - lo
    return True, max(-lo, hi) - half, hi - lo


def plan_foot(p, samples, n):
    """Nearest point of a polyline to p seen along the unit direction n: (plan distance, arc length there, distance in
    space). samples: [(s, (x, y, z))] along the centre line, s increasing."""
    def flat(v):
        d = sum(a * b for a, b in zip(v, n))
        return [a - d * b for a, b in zip(v, n)]
    best = None
    for (s0, a), (s1, b) in zip(samples, samples[1:]):
        pa, ab = flat([x - y for x, y in zip(p, a)]), flat([x - y for x, y in zip(b, a)])
        ll = sum(v * v for v in ab)
        t = 0. if ll == 0 else min(1., max(0., sum(x * y for x, y in zip(pa, ab)) / ll))
        dist = math.sqrt(sum((x - t * y) ** 2 for x, y in zip(pa, ab)))
        if best is None or dist < best[0]:
            q = [x + t * (y - x) for x, y in zip(a, b)]
            best = (dist, s0 + t * (s1 - s0), math.sqrt(sum((x - y) ** 2 for x, y in zip(p, q))))
    return best


def assign_picks(picks, candidates, n, tol=PICK_TOL):
    """[(pick index from 1, rib number, arc length, plan distance)] of each picked point on the rib it goes to.
    candidates: [(rib number, samples)] (plan_foot). Raises RibError naming the point when no rib is within tol."""
    need(candidates, '没有可以开孔的筋')
    out = []
    for k, p in enumerate(picks, 1):
        rows = sorted((plan_foot(p, smp, n) + (no,) for no, smp in candidates), key=lambda r: r[0])
        best = rows[0]
        ties = [r for r in rows if r[0] - best[0] <= PICK_TIE]
        if len(ties) > 1:
            best = min(ties, key=lambda r: r[2])
        need(best[0] <= tol, '第 {} 个孔位点离最近的筋（第 {} 根）还有 {:.2f} mm，超过 {:g} mm：请在正对这个面的视图里，'
                             '点在筋的中心线附近'.format(k, best[3], best[0], tol))
        out.append((k, best[3], best[1], best[0]))
    return out


def auto_centres(length, blocks, half, margin):
    """Arc-length centres, one per free stretch of the core [0, length] outside the blocked
    intervals, where a hole of half length `half` plus `margin` fits."""
    free, at = [], 0.
    for lo, hi in sorted(blocks):
        if lo > at:
            free.append((at, lo))
        at = max(at, hi)
    if at < length:
        free.append((at, length))
    return [(lo + hi) / 2 for lo, hi in free if hi - lo >= 2 * (half + margin) + AUTO_SLACK]


def chosen(webs, targets):
    """Webs to drill: all drillable ones, or the listed numbers (each must exist and be drillable)."""
    if targets == 'all':
        return [w for w in webs if w['core'] is not None]
    by_no = dict((w['no'], w) for w in webs)
    out = []
    for t in targets:
        need(t in by_no, '没有编号为 {} 的筋（共 {} 根）'.format(t, len(webs)))
        need(by_no[t]['core'] is not None, '第 {} 根筋是沿曲线的局部筋，但结果里没有记录中心线（2026-11-26 之前生成的），'
                                           '请重新生成后再开孔'.format(t))
        out.append(by_no[t])
    return out


# ---------------- Rhino part (rt = Rhino module) ----------------

def vec(rt, xyz):
    return rt.Geometry.Vector3d(*xyz)


def pt(rt, xyz):
    return rt.Geometry.Point3d(*xyz)


def side_key(normal):
    """Ribs standing on the same face side (same outward normal) can cross each other."""
    return tuple(round(v, 6) for v in normal)


def planar_webs(rt, ribs, normal, spec):
    n = vec(rt, normal)
    side = side_key(normal)
    out = []
    for r in ribs:
        along = vec(rt, r['along'])
        a = pt(rt, r['start']) + along * (spec['embed'] if r['ends'][0] == 'WALL' else 0.)
        b = pt(rt, r['end']) - along * (spec['embed'] if r['ends'][1] == 'WALL' else 0.)
        out.append(dict(name=r['rib'], no=r.get('no'), side=side, core=rt.Geometry.LineCurve(a, b), d=vec(rt, r['across']),
                        up=lambda p, n=n: n, width=r.get('width_mm', spec['width']), height=r.get('height_mm', spec['height'])))
    return out


def core_curve(rt, r):
    """The recorded centre line of a local rib (points every <= 0.5 mm, interpolated); None when not recorded."""
    pts = r.get('core_points')
    if not pts:
        return None
    c = rt.Geometry.Curve.CreateInterpolatedCurve([pt(rt, p) for p in pts], 3, rt.Geometry.CurveKnotStyle.Chord)
    need(c is not None and c.IsValid, r['rib'] + '：筋中心线重建失败')
    need(abs(c.GetLength() - r['exposed_length_mm']) < .01, r['rib'] + '：重建的筋长与生成时不一致')
    return c


def surface_up(rt, face):
    """Outward face normal at the face point closest to p (the direction a surface rib stands in)."""
    from experiments.part_ribs_surface_paths import normal_at
    srf = face.UnderlyingSurface()

    def up(p):
        ok, u, v = srf.ClosestPoint(p)
        need(ok, '开孔：曲面上找不到筋中心线的投影点')
        return normal_at(face, u, v)
    return up


def path_webs(rt, paths, spec, part=None):
    """Local ribs: a straight one (its core a line, as the extra ribs of region densification) is a web
    like a regular planar rib; one along a curve (on a planar or a curved face) is a curved web drilled
    straight at the hole (module docstring), when its centre line was recorded, else core None."""
    out = []
    surface = paths.get('route') == 'SURFACE'
    for r in paths['ribs']:
        a, b = pt(rt, r['start']), pt(rt, r['end'])
        straight = not surface and abs(a.DistanceTo(b) - r['exposed_length_mm']) < 1e-6
        if not straight:
            core = core_curve(rt, r)
            if core is None or (surface and part is None):
                out.append(dict(name=r['rib'], no=r.get('no'), side=None, core=None))
                continue
            if surface:   # standing on the face's normal: crosses the regular section-plane ribs (side 0)
                up, side = surface_up(rt, part.Faces[paths['faces'][0]]), 0
            else:
                n = vec(rt, r['normal'])
                up, side = (lambda p, n=n: n), side_key(r['normal'])
            d = vec(rt, r['plane_normal']) if surface and r.get('plate') and r.get('plane_normal') else None   # a plate rib's plane
            out.append(dict(name=r['rib'], no=r.get('no'), side=side, core=core, d=d, curved=True, up=up,
                            width=r.get('width_mm', spec['width']), height=r.get('height_mm', paths['height_mm'])))
            continue
        n = vec(rt, r['normal'])
        d = rt.Geometry.Vector3d.CrossProduct(n, b - a)
        d.Unitize()
        out.append(dict(name=r['rib'], no=r.get('no'), side=side_key(r['normal']), core=rt.Geometry.LineCurve(a, b), d=d,
                        up=lambda p, n=n: n, width=r.get('width_mm', spec['width']), height=r.get('height_mm', paths['height_mm'])))
    return out


def curved_core(rt, face, r):
    """The rib's core: the face section in its plane, between the recorded core ends."""
    from experiments.part_ribs_curved import plane_cut
    mid, d = pt(rt, r['core_mid']), vec(rt, r['plane_normal'])
    pieces = plane_cut(rt, face.DuplicateFace(False), rt.Geometry.Plane(pt(rt, r['core_start']), d))
    best = None
    for c in pieces:
        ok, t = c.ClosestPoint(mid)
        if ok and c.PointAt(t).DistanceTo(mid) < .01 and (best is None or c.PointAt(t).DistanceTo(mid) < best[0]):
            best = (c.PointAt(t).DistanceTo(mid), c)
    need(best is not None, r['rib'] + ': 找不到筋的截面线')
    c = best[1]
    if r['ends']:
        ok0, t0 = c.ClosestPoint(pt(rt, r['core_start']))
        ok1, t1 = c.ClosestPoint(pt(rt, r['core_end']))
        need(ok0 and ok1, r['rib'] + ': 筋端定位失败')
        c = c.Trim(min(t0, t1), max(t0, t1))
        need(c is not None, r['rib'] + ': 筋截面线截取失败')
        if t1 < t0:
            c.Reverse()
    need(abs(c.GetLength() - r['exposed_length_mm']) < .01, r['rib'] + ': 重建的筋长与生成时不一致')
    return c


def curved_webs(rt, part, report):
    from experiments.part_ribs_curved import in_plane_up
    face, spec = part.Faces[report['face_index']], report['spec']
    out = []
    for r in report['ribs']:
        d = vec(rt, r['plane_normal'])
        out.append(dict(name=r['rib'], no=r.get('no'), side=0, core=curved_core(rt, face, r), d=d,
                        up=lambda p, d=d: in_plane_up(face, d, p)[0], width=r.get('width_mm', spec['width']),
                        height=r.get('height_mm', spec['height'])))
    return out


def rib_webs(rt, part, report):
    """Numbered webs (1-based, in report order) of every rib of a build result; local ribs along
    curves are listed with core None (not drillable)."""
    route = report['route']
    base = route[:-len('+PATHS')] if route.endswith('+PATHS') else route
    webs = []
    if base == 'PLANAR':
        webs = planar_webs(rt, report['ribs'], report['normal'], report['spec'])
    elif base == 'PLANAR_DOUBLE':
        for s in report['sides']:
            webs += planar_webs(rt, s['ribs'], s['normal'], s['spec'])
    elif base == 'CURVED_SECTION_PLANE':
        webs = curved_webs(rt, part, report)
    if report.get('paths'):
        webs += path_webs(rt, report['paths'], report['spec'], part)
    for k, w in enumerate(webs, 1):  # the number the build gave (kept when ribs were removed by number), else the position
        w['no'] = w.get('no') or k
    return webs


def samples(rt, web, step=PICK_STEP):
    """[(arc length, (x, y, z))] along a web's centre line, at most `step` apart."""
    core = web['core']
    length = core.GetLength()
    n = max(2, int(math.ceil(length / step)) + 1)
    out = []
    for i in range(n):
        s = length * i / (n - 1)
        ok, t = core.LengthParameter(s)
        q = core.PointAt(t) if ok else (core.PointAtStart if i == 0 else core.PointAtEnd)
        out.append((s, (q.X, q.Y, q.Z)))
    return out


def pick_direction(rt, webs):
    """The direction picked points are matched along: the mean of the ribs' up directions at their centre line middles,
    each turned to agree with the first (ribs of both sides of a double-sided face point opposite ways)."""
    total, first = None, None
    for w in webs:
        core = w['core']
        ok, t = core.LengthParameter(core.GetLength() / 2)
        mid = core.PointAt(t if ok else core.Domain.Mid)
        u = w['up'](mid)
        u = [u.X, u.Y, u.Z]
        if first is None:
            first = u
        if sum(a * b for a, b in zip(u, first)) < 0:
            u = [-v for v in u]
        total = u if total is None else [a + b for a, b in zip(total, u)]
    k = math.sqrt(sum(v * v for v in total))
    # a face turning all round (a whole cylinder): no one view looks at it, picked points cannot be matched reliably
    need(k >= PICK_SPREAD * len(webs), '这个面上筋的朝向变化太大（例如整圈的圆柱面），无法按点选的孔位对到筋上：'
                                       '请用“开孔的筋”编号和“孔沿筋长位置”')
    return tuple(v / k for v in total)


def hole_frame(rt, web, s, spec):
    """(centre, x along the rib, y up the rib, d through it) of a hole at arc length s."""
    core = web['core']
    ok, t = core.LengthParameter(s)
    need(ok, web['name'] + ': 孔位置超出筋长')
    p, x = core.PointAt(t), core.TangentAt(t)
    d = web['d']
    if d is None:   # curved web: y = the face normal without its part along the core, d = x cross y
        y = web['up'](p)
        y = y - x * (y * x)
        need(y.Unitize(), web['name'] + ': 孔处筋中心线与面法向平行')
        d = rt.Geometry.Vector3d.CrossProduct(x, y)
        d.Unitize()
        return p + y * (spec.height * web['height']), x, y, d
    y = rt.Geometry.Vector3d.CrossProduct(d, x)
    y.Unitize()
    if y * web['up'](p) < 0:
        y = -y
    return p + y * (spec.height * web['height']), x, y, d


def to3d(c, x, y, uv):
    return c + x * uv[0] + y * uv[1]


def bare_web(hits, half, gap, tol=2 * CAD_TOL):
    """A line of length 2 (half + gap) across a rib, centred on its mid plane, crosses the solid's
    boundary exactly at the two rib faces (distances gap and gap + 2 half from its start) and
    nowhere else: rib material between them, empty space for gap beside each face."""
    pts = []
    for h in sorted(hits):
        if not pts or h - pts[-1] > 1e-6:  # one crossing found on two faces sharing an edge
            pts.append(h)
    return len(pts) == 2 and abs(pts[0] - gap) <= tol and abs(pts[1] - (gap + 2 * half)) <= tol


def near_faces(rt, result, boxes, box):
    """Faces of result whose (trimmed) bounding box meets box: the only ones a short line inside box can cross."""
    return [result.Faces[i] for i, b in enumerate(boxes)
            if all(b.Min[k] <= box.Max[k] + CAD_TOL and box.Min[k] <= b.Max[k] + CAD_TOL for k in range(3))]


def line_hits(rt, faces, a, b):
    """Distances from a of the crossings of segment a-b with the faces; None when the segment runs in a face."""
    line = rt.Geometry.LineCurve(a, b)
    out = []
    for f in faces:
        ok, overlaps, pts = rt.Geometry.Intersect.Intersection.CurveBrepFace(line, f, CAD_TOL)
        need(ok, '开孔检查求交失败')
        if overlaps is not None and len(overlaps):
            return None
        out += [p.DistanceTo(a) for p in (pts or [])]
    return out


GAP = EXTRA + .05  # mm beside each rib face checked empty: covers the cutter's reach


def check_hole(rt, result, boxes, web, hole, spec):
    """(points that are not bare web, points checked): hole outline, its margin ring, centre and 8 inner
    points, each by one short line across the rib (bare_web) against the faces near the hole."""
    a, b = spec.radii
    c, x, y, d = hole['frame']
    half = web['width'] / 2
    pts = outline(a, b, spec.angle) + outline(a, b, spec.angle, spec.margin) + [(0., 0.)] +         [(u * .5, v * .5) for u, v in outline(a, b, spec.angle, n=8)]
    reach = max(a, b) + spec.margin + half + GAP + 1.
    box = rt.Geometry.BoundingBox(c - rt.Geometry.Vector3d(reach, reach, reach), c + rt.Geometry.Vector3d(reach, reach, reach))
    faces = near_faces(rt, result, boxes, box)
    bad = 0
    if web.get('curved'):   # faces found where they are (curved_crossings); the cutter reaches past the farther one
        length, worst, bent = half + GAP + BEND, 0., 0
        box = rt.Geometry.BoundingBox(c - rt.Geometry.Vector3d(reach + BEND, reach + BEND, reach + BEND),
                                      c + rt.Geometry.Vector3d(reach + BEND, reach + BEND, reach + BEND))
        faces = near_faces(rt, result, boxes, box)
        for uv in pts:
            q = to3d(c, x, y, uv)
            hits = line_hits(rt, faces, q - d * length, q + d * length)
            ok, out, _ = curved_crossings(hits or [], half, length) if hits is not None else (False, None, None)
            bad += not ok
            bent += not ok and out is not None and abs(out) > BEND   # the two faces found, but off by more than BEND
            if ok:
                worst = max(worst, out)
        hole['reach'] = half + EXTRA + worst
        hole['bend_mm'] = worst
        hole['bent'] = bent
        bad += not inside(rt, result, c)
        return bad, len(pts) + 1
    for uv in pts:
        q = to3d(c, x, y, uv)
        hits = line_hits(rt, faces, q - d * (half + GAP), q + d * (half + GAP))
        bad += hits is None or not bare_web(hits, half, GAP)
    # Parity: the crossings alone cannot tell a rib from a rib-shaped slot; the centre decides once.
    bad += not inside(rt, result, c)
    return bad, len(pts) + 1


def curved_removed(rt, result, boxes, web, hole, spec):
    """Volume (mm^3) the straight cutter takes out of a curved web: the web thickness measured along d (two
    crossings, curved_crossings) integrated over the hole (ellipse_nodes). Measured on the undrilled result."""
    a, b = spec.radii
    c, x, y, d = hole['frame']
    half = web['width'] / 2
    length = half + GAP + BEND
    reach = max(a, b) + length + 1.
    box = rt.Geometry.BoundingBox(c - rt.Geometry.Vector3d(reach, reach, reach), c + rt.Geometry.Vector3d(reach, reach, reach))
    faces = near_faces(rt, result, boxes, box)
    total = 0.
    for u, v, w in ellipse_nodes(a, b, spec.angle):
        q = to3d(c, x, y, (u, v))
        hits = line_hits(rt, faces, q - d * length, q + d * length)
        ok, _, thick = curved_crossings(hits or [], half, length) if hits is not None else (False, None, None)
        need(ok, hole['id'] + ': 孔内积分点处量不到筋板厚度')
        total += w * thick
    return total


def holes_clash(h1, h2, spec):
    """Two holes on one rib come within margin of each other (sampled margin ring of either inside the other)."""
    a, b = spec.radii
    for p, q in ((h1, h2), (h2, h1)):
        c, x, y, _ = p['frame']
        cq, xq, yq, _ = q['frame']
        for uv in outline(a, b, spec.angle, spec.margin):
            r = to3d(c, x, y, uv) - cq
            if in_ellipse(a, b, spec.angle, r * xq, r * yq):
                return True
    return False


def blocks(rt, web, webs):
    """Arc-length intervals of web's core occupied by crossing ribs (other webs on the same side)."""
    out = []
    for o in webs:
        if o is web or o['core'] is None or o['side'] != web['side']:
            continue
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(web['core'], o['core'], CAD_TOL, CAD_TOL)
        for i in range(hits.Count if hits is not None else 0):
            s = web['core'].GetLength(rt.Geometry.Interval(web['core'].Domain.Min, hits[i].ParameterA))
            ta, tb = web['core'].TangentAt(hits[i].ParameterA), o['core'].TangentAt(hits[i].ParameterB)
            sin = max(.2, rt.Geometry.Vector3d.CrossProduct(ta, tb).Length)
            reach = o['width'] / 2 / sin
            out.append((s - reach, s + reach))
    return out


def cutter(rt, hole, web, spec):
    a, b = spec.radii
    c, x, y, d = hole['frame']
    ang = math.radians(spec.angle)
    xa = x * math.cos(ang) + y * math.sin(ang)
    ya = rt.Geometry.Vector3d.CrossProduct(d, xa)
    ya.Unitize()
    reach = hole.get('reach', web['width'] / 2 + EXTRA)
    plane = rt.Geometry.Plane(c - d * reach, xa, ya)
    curve = (rt.Geometry.Circle(plane, a) if b == a else rt.Geometry.Ellipse(plane, a, b)).ToNurbsCurve()
    region = rt.Geometry.Brep.CreatePlanarBreps(curve, CAD_TOL)
    need(region is not None and len(region) == 1, hole['id'] + ': 孔截面构造失败')
    o = region[0].GetBoundingBox(True).Center
    solid = region[0].Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + d * (2 * reach)), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, hole['id'] + ': 孔刀具实体构造失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    return solid


def drill(rt, part, result, report, spec):
    """(drilled solid, hole report). part: the original solid the ribs were built on (curved ribs
    rebuild their core from its face); result / report: the rib build to drill."""
    need(isinstance(spec, HoleSpec), '孔参数类型错误')
    webs = rib_webs(rt, part, report)
    need(webs, '没有可以开孔的筋')
    targets = chosen(webs, spec.targets)
    need(targets, '没有可以开孔的筋（沿曲线的局部筋要用 2026-11-26 之后生成的结果）')
    a, b = spec.radii
    along_half, up_half = half_extent(a, b, spec.angle)
    holes, skipped = [], []
    t_start = time.time()
    boxes = [f.DuplicateFace(False).GetBoundingBox(True) for f in result.Faces]  # trimmed extent (a face's surface can be far larger)
    picked = {}
    if spec.picks:       # each point on the nearest rib, at the arc length of its foot (module docstring)
        direction = pick_direction(rt, targets)
        for k, no, s, dist in assign_picks(spec.picks, [(w['no'], samples(rt, w)) for w in targets], direction):
            picked.setdefault(no, []).append((s, k, dist))
        targets = [w for w in targets if w['no'] in picked]
    for w in targets:
        length = w['core'].GetLength()
        if spec.picks:
            places = [(s, s / length, k, dist) for s, k, dist in sorted(picked[w['no']])]
        elif spec.positions == 'auto':
            places = [(s, None, None, None) for s in auto_centres(length, blocks(rt, w, webs), along_half, spec.margin)]
        else:
            places = [(length * f, f, None, None) for f in spec.positions]
        mine = []
        for k, (s, f, pick, dist) in enumerate(places):
            hole = dict(id='筋{}孔{}'.format(w['no'], k + 1), rib_no=w['no'], rib=w['name'], s_mm=s, fraction=f,
                        frame=hole_frame(rt, w, s, spec), pick=pick, pick_mm=dist)
            bad, n = check_hole(rt, result, boxes, w, hole, spec)
            clash = next((m['id'] for m in mine if holes_clash(m, hole, spec)), None)
            reason = ('孔边 {:.2f} mm 内不全是筋板（{}/{} 个检查点碰到筋顶、面、筋端、交叉筋或墙{}）'.format(
                          spec.margin, bad, n, '；其中 {} 个点处筋板弯曲偏离超过 {:g} mm，这段筋弯得太急，请减小孔径或换位置'.format(
                              hole['bent'], BEND) if hole.get('bent') else '') if bad
                      else '与{}的距离小于孔边留量 {:.2f} mm'.format(clash, spec.margin) if clash else None)
            if reason:
                if pick is not None:
                    raise RibError('第 {} 个孔位点（第 {} 根筋沿筋长 {:.3g} 处）放不下：{}'.format(pick, w['no'], f, reason))
                if spec.positions != 'auto':
                    raise RibError('第 {} 根筋（{}）沿筋长 {:.3g} 处的孔放不下：{}'.format(w['no'], w['name'], f, reason))
                skipped.append(dict(id=hole['id'], rib_no=w['no'], s_mm=s, reason=reason))
                continue
            mine.append(hole)
        holes += mine
    need(holes, '没有放得下的孔（自动布孔的每一段都太短，或孔太大）')
    by_no = dict((w['no'], w) for w in webs)
    for h in holes:   # the expected removed volume of a curved web, measured before the cut
        if by_no[h['rib_no']].get('curved'):
            h['removed_mm3'] = curved_removed(rt, result, boxes, by_no[h['rib_no']], h, spec)
    t_checked = time.time()
    cutters = [cutter(rt, h, by_no[h['rib_no']], spec) for h in holes]
    out = rt.Geometry.Brep.CreateBooleanDifference([result], cutters, CAD_TOL)
    need(out is not None and len(out) == 1, '开孔布尔差没有得到单一实体（得到 {} 个）'.format(0 if out is None else len(out)))
    drilled = out[0]
    t_cut = time.time()
    from experiments.part_ribs import volume
    v0, v1 = volume(rt, result), volume(rt, drilled)
    width = dict((w['no'], w['width']) for w in webs if w['core'] is not None)
    removed = sum(h['removed_mm3'] if 'removed_mm3' in h else math.pi * a * b * width[h['rib_no']] for h in holes)
    after_bad = 0
    for h in holes:
        c, x, y, d = h['frame']
        after_bad += inside(rt, drilled, c)  # the hole is open
        after_bad += sum(not inside(rt, drilled, to3d(c, x, y, uv)) for uv in outline(a, b, spec.angle, spec.margin / 2 + .05, n=4))
    rows = [dict(id=h['id'], rib_no=h['rib_no'], rib=h['rib'], s_mm=h['s_mm'], fraction=h['fraction'],
                 centre=[h['frame'][0].X, h['frame'][0].Y, h['frame'][0].Z],
                 along=[h['frame'][1].X, h['frame'][1].Y, h['frame'][1].Z], up=[h['frame'][2].X, h['frame'][2].Y, h['frame'][2].Z],
                 through=[h['frame'][3].X, h['frame'][3].Y, h['frame'][3].Z], curved=bool(by_no[h['rib_no']].get('curved')),
                 bend_mm=h.get('bend_mm'), reach_mm=h.get('reach'), pick=h.get('pick'), pick_mm=h.get('pick_mm'))
            for h in holes]
    return drilled, dict(holes=len(holes), ribs_drilled=len(set(h['rib_no'] for h in holes)), skipped=skipped,
                         picks=len(spec.picks),
                         rib_count=len(webs), local_ribs=sum(1 for w in webs if w['core'] is None),
                         curved_ribs=sum(1 for w in webs if w.get('curved')),
                         curved_holes=sum(1 for h in holes if by_no[h['rib_no']].get('curved')),
                         spec=dict(spec.__dict__), volume_before_mm3=v0, volume_after_mm3=v1,
                         removed_expected_mm3=removed, removed_actual_mm3=v0 - v1,
                         volume_relative_error=abs((v0 - v1) - removed) / v1, after_probe_failures=after_bad,
                         result_is_solid=bool(drilled.IsSolid), result_valid=bool(drilled.IsValid),
                         naked_edges=sum(1 for e in drilled.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked),
                         seconds=dict(place_and_check=t_checked - t_start, boolean=t_cut - t_checked,
                                      verify=time.time() - t_cut),
                         rows=rows)


def rib_list(rt, part, report):
    """[(number, name, length mm)] of the ribs of a build, for the status panel."""
    return [(w['no'], w['name'], w['core'].GetLength() if w['core'] is not None else None) for w in rib_webs(rt, part, report)]
