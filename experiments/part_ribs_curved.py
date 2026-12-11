"""Generate solid ribs on curved Brep faces with section planes."""

from dataclasses import replace
import itertools
import math
import time

from experiments import part_ribs
from experiments.part_ribs import CAD_TOL, RibError, need, inside

ON_CURVE = .01  # mm, a point / piece lies on a section curve (BrepPlane results use CAD_TOL)
SAG_SAMPLES = 40
END_STEP = .1  # mm between face-boundary samples near an open rib end: a gap is short by at most END_STEP^2 / (8 clearance)
END_REFINE = 5  # rounds of end_shortfall per open end
END_REACH = 10.  # boundary points up to this many (width / 2 + clearance) along the rib from an open end count
TILT_WARN = 15.  # deg: ribs leaning more than this from the face normal are listed in the report and status (tilted)
END_TOL = .01  # mm: an open end that would go back less than this beyond the clearance stops at the clearance, as a


def spine_positions(s0, length, spacing, closed, keep_out):
    """Arc-length positions on the spine, centred on s0 (the face centre).

    Open spines keep `keep_out` clear of both ends; closed spines stop before wrapping
    onto ribs already placed from the other side.
    """
    need(length > 0 and spacing > 0, '截面线长度和间距必须为正')
    out = [s0]
    for sign in (1, -1):
        k = 1
        while True:
            s = s0 + sign * k * spacing
            if closed:
                if k * spacing > length / 2 - spacing / 2 + 1e-9:
                    break
                out.append(s % length)
            else:
                if not keep_out <= s <= length - keep_out:
                    break
                out.append(s)
            k += 1
    if not closed:
        out = [s for s in out if keep_out <= s <= length - keep_out]
    return sorted(out)


# ---------------- Rhino part (rt = Rhino module) ----------------

def is_planar(face):
    return bool(face.UnderlyingSurface().TryGetPlane(1e-6)[0])


POLE_STEPS = (1e-3, 1e-2)  # shares of the parameter domain stepped away from a degenerate point (normal_uv)
DEGENERATE = 1e-6  # |Du x Dv| below this x the larger derivative squared: at (or a hair from) a pole of the surface


def degenerate(face, u, v):
    """The surface parametrisation collapses at (u, v): a pole of a NURBS sphere (as read from STEP), where one first
    derivative vanishes and NormalAt is zero or points anywhere (2e-7 mm off the pole it gave the inward normal)."""
    ok, point, d = face.Evaluate(u, v, 1)
    if not ok or d is None or len(d) < 2:
        return True
    a, b = d[0], d[1]
    big = max(a.Length, b.Length)
    cross = ((a.Y * b.Z - a.Z * b.Y) ** 2 + (a.Z * b.X - a.X * b.Z) ** 2 + (a.X * b.Y - a.Y * b.X) ** 2) ** .5
    return big <= 0. or cross <= DEGENERATE * big * big


def normal_uv(face, u, v):
    n = face.NormalAt(u, v)
    if n.Length > 1e-9 and not degenerate(face, u, v):
        return n
    mean = None
    for share in POLE_STEPS:
        total, found = n * 0., 0
        for k in (0, 1):
            dom = face.Domain(k)
            for sign in (1., -1.):
                t = (u, v)[k] + sign * share * dom.Length
                if not dom.T0 <= t <= dom.T1:
                    continue
                uv = (t, v) if k == 0 else (u, t)
                m = face.NormalAt(*uv)
                if m.Length > 1e-9 and not degenerate(face, *uv):
                    m.Unitize()
                    total += m
                    found += 1
        if found and total.Unitize():
            mean = total
            break
    if mean is None:
        need(n.Length > 1e-9, '曲面在该点退化，法向无法确定')
        return n
    if n.Length > 1e-9:
        own = n * (1. / n.Length)
        if sum(a * b for a, b in zip((own.X, own.Y, own.Z), (mean.X, mean.Y, mean.Z))) > .99:
            return n
    return mean


def normal_at(face, point):
    ok, u, v = face.ClosestPoint(point)
    need(ok, '面上求最近点失败')
    return normal_uv(face, u, v)


def plane_cut(rt, brep, plane):
    ok, curves, points = rt.Geometry.Intersect.Intersection.BrepPlane(brep, plane, CAD_TOL)
    need(ok, '截面求交失败')
    curves = list(curves or [])
    return list(rt.Geometry.Curve.JoinCurves(curves, 2 * CAD_TOL)) if curves else []


def through(curves, point):
    best = None
    for c in curves:
        ok, t = c.ClosestPoint(point)
        d = c.PointAt(t).DistanceTo(point) if ok else float('inf')
        if d <= ON_CURVE and (best is None or d < best[0]):
            best = (d, c)
    return None if best is None else best[1]


SECTION_NUDGE = 1e-3  # mm: a section plane moved this far along its normal when the exact one gives nothing


def section_through(rt, brep, plane, p):
    line = through(plane_cut(rt, brep, plane), p)
    if line is not None:
        return line, 0.
    for s in (SECTION_NUDGE, -SECTION_NUDGE):
        moved = rt.Geometry.Plane(plane.Origin + plane.ZAxis * s, plane.ZAxis)
        line = through(plane_cut(rt, brep, moved), p)
        if line is not None:
            return line, s
    return None, 0.


def start_point(rt, face):
    dup = face.DuplicateFace(False)
    amp = rt.Geometry.AreaMassProperties.Compute(dup)
    c = amp.Centroid if amp is not None else dup.GetBoundingBox(True).Center
    p = dup.ClosestPoint(c)  # on the trimmed face, never in a hole
    return dup, p, normal_at(face, p)


def family_direction(rt, n, angle, second):
    ref = rt.Geometry.Vector3d.XAxis if abs(n.X) < .9 else rt.Geometry.Vector3d.YAxis
    x = ref - (ref * n) * n
    x.Unitize()
    x.Rotate(math.radians(angle + (90. if second else 0.)), n)
    return x


def in_plane_up(face, normal_d, point):
    """Face normal projected into the rib plane (unit) and its tilt out of that plane in degrees."""
    n = normal_at(face, point)
    u = n - (n * normal_d) * normal_d
    need(u.Unitize(), '面法向垂直于筋平面，无法确定筋高方向')
    return u, math.degrees(math.asin(min(1., abs(n * normal_d))))


def shifted_centre(s0, offset, spacing):
    """Spine position of the family's reference rib: s0 shifted by offset, reduced to within half a spacing."""
    return s0 + (offset + spacing / 2) % spacing - spacing / 2


def spine_targets(s0, length, closed, spec, second):
    """(arc positions to build, explicit positions left out) on a spine of `length`, face centre at s0.

    Explicit positions are signed arc lengths from s0 (+ family offset); without them the family
    spacing and offset are used.
    """
    keep_out = spec.width / 2
    spacing, offset = spec.family(second)
    wanted = spec.positions(second)
    if wanted:
        inside_, outside = [], []
        for p in wanted:
            s = s0 + offset + p
            if closed:
                inside_.append(s % length)
            elif keep_out <= s <= length - keep_out:
                inside_.append(s)
            else:
                outside.append(p)
        return inside_, outside
    need(length / spacing < 400, '截面线过长或间距过小（超过 400 根筋）')
    centre = shifted_centre(s0, offset, spacing)
    if closed:
        centre %= length
    return spine_positions(centre, length, spacing, closed, keep_out), []


def spine_through(rt, full, p0, rib_dir):
    """(spine, arc position of p0 on it, spine length): the section of the full surface through p0 across rib_dir."""
    spine, _ = section_through(rt, full, rt.Geometry.Plane(p0, rib_dir), p0)  # a nudge (<= 0.001 mm) moves no base point measurably
    need(spine is not None, '过面中心的横向截面线不存在')
    ok, t0 = spine.ClosestPoint(p0)
    s0 = spine.GetLength(rt.Geometry.Interval(spine.Domain.T0, t0)) if t0 > spine.Domain.T0 else 0.
    return spine, s0, spine.GetLength()


def spine_base(rt, face, spine, s):
    """(P, D) at arc position s of the spine: base point and rib-plane normal (spine tangent across the face normal)."""
    ok, t = spine.LengthParameter(s)
    need(ok, '截面线弧长定位失败')
    p = spine.PointAt(t)
    n = normal_at(face, p)
    d = spine.TangentAt(t)
    d = d - (d * n) * n
    need(d.Unitize(), '截面线切向与面法向重合')
    return p, d


def wrapped(offset, length, closed):
    """Distance along the spine from the face centre: on a closed spine the shorter way round."""
    a = abs(offset) % length if closed else abs(offset)
    return min(a, length - a) if closed else a


def base_points(rt, face, dup, full, p0, n0, rib_dir, spec, second=False):
    spine, s0, length = spine_through(rt, full, p0, rib_dir)
    box = dup.GetBoundingBox(True)
    box.Inflate(spec.width)
    found = []
    targets, outside = spine_targets(s0, length, spine.IsClosed, spec, second)
    for k, s in enumerate(targets):
        ok, t = spine.LengthParameter(s)
        need(ok, '截面线弧长定位失败')
        if not box.Contains(spine.PointAt(t)):
            if spec.positions(second):
                outside.append(s - s0 - spec.family(second)[1])
            continue
        p, d = spine_base(rt, face, spine, s)
        found.append((k, s - s0, p, d))
    closed, reach = spine.IsClosed, spec.family(second)[0] / 2
    lines, keep, covered = [], [], []
    for row in sorted(found, key=lambda r: wrapped(r[1], length, closed)):
        k, off, p, d = row
        near = [l for o, l in lines if wrapped(off - o, length, closed) > reach
                and l.ClosestPoint(p)[0] and l.PointAt(l.ClosestPoint(p)[1]).DistanceTo(p) < reach]
        if near:
            covered.append(off)
            continue
        line, _ = section_through(rt, full, rt.Geometry.Plane(p, d), p)
        if line is not None:
            lines.append((off, line))
        keep.append(row)
    found = sorted(keep)
    return [(off, p, d) for k, off, p, d in found], outside, sorted(covered)


def end_kind(rt, part, face, point, outward, normal_d, spec):
    up, _ = in_plane_up(face, normal_d, point)
    probe = point + outward * (spec.embed / 2) + up * min(spec.height / 2, 1.)
    return 'WALL' if inside(rt, part, probe) else 'OPEN'


spans = part_ribs.clearance_spans
merged = part_ribs.merge_intervals


def side_cut(samples, half, clearance):
    cut = clearance
    for lo, hi in spans(samples, half, clearance):
        if lo > cut:
            break
        cut = max(cut, hi)
    return cut


def end_shortfall(samples, half, clearance):
    """How much closer than clearance the nearest sample (ahead, across) comes to a rib body of half-width half with a
    planar end face; ahead: distance in front of that face (negative: beside the rib), across: from the rib plane.
    0 when every sample keeps the clearance."""
    worst = 0.
    for ahead, across in samples:
        worst = max(worst, clearance - math.hypot(max(0., abs(across) - half), max(0., ahead)))
    return worst


def boundary_near(rt, curve, a, radius, d, half):
    """Points every END_STEP along the part of a face-boundary curve within about `radius` (arc length either way of
    its closest point) of a, plus its crossings with the rib's two side planes (normal d, half each side of a)."""
    ok, t = curve.ClosestPoint(a)
    if not ok or curve.PointAt(t).DistanceTo(a) > radius:
        return []
    dom, total = curve.Domain, curve.GetLength()
    if 2 * radius >= total:
        sub = curve
    else:
        s = curve.GetLength(rt.Geometry.Interval(dom.T0, t)) if t > dom.T0 else 0.
        # window ends on multiples of END_STEP from the curve's start: the samples do not move with the end point
        # (the same part moved gives the same cut; robustness I8)
        lo, hi = math.floor((s - radius) / END_STEP) * END_STEP, math.ceil((s + radius) / END_STEP) * END_STEP
        if curve.IsClosed:
            lo, hi = lo % total, hi % total
        else:
            lo, hi = max(0., lo), min(total, hi)
        ok0, t0 = curve.LengthParameter(lo)
        ok1, t1 = curve.LengthParameter(hi)
        need(ok0 and ok1, '面边界弧长定位失败')
        sub = curve if (t0 <= dom.T0 and t1 >= dom.T1) else curve.Trim(t0, t1)  # a closed curve wraps when t0 > t1
        need(sub is not None, '面边界截取失败')
    ts = sub.DivideByCount(max(2, int(round(sub.GetLength() / END_STEP))), True)
    pts = [sub.PointAt(x) for x in ts] if ts is not None else []
    for side in (-half, half):
        hits = rt.Geometry.Intersect.Intersection.CurvePlane(sub, rt.Geometry.Plane(a + d * side, d), CAD_TOL)
        pts += [hits[i].PointA for i in range(hits.Count if hits is not None else 0)]
    return pts


_FREE = [None, None]  # (dup, its free edges) of the last face asked: rib_rows runs once per rib line on the same face


def free_edges(rt, part, face, dup, spec):
    if _FREE[0] is dup:
        return _FREE[1]
    out = part_ribs.free_edges(rt, part, dup, lambda m: normal_at(face, m), spec)
    _FREE[0], _FREE[1] = dup, out
    return out


def end_cut(rt, edges, piece, at_start, d, spec):
    half, c = spec.width / 2, spec.clearance
    a = piece.PointAtStart if at_start else piece.PointAtEnd
    inward = piece.TangentAtStart if at_start else -piece.TangentAtEnd
    length = piece.GetLength()
    reach = length / 2
    limit = min(reach, END_REACH * (half + c))
    while True:
        samples = []
        for e in edges:
            for q in boundary_near(rt, e, a, limit + half + c, d, half):
                v = q - a
                across = v * d
                if abs(across) - half >= c:
                    continue
                along = v * inward
                if along > 0:
                    ok, t = piece.ClosestPoint(q)
                    if not ok:
                        continue
                    s = piece.GetLength(rt.Geometry.Interval(piece.Domain.T0, t)) if t > piece.Domain.T0 else 0.
                    along = s if at_start else length - s
                if along <= limit:
                    samples.append((along, across, q))
        cut = side_cut([x[:2] for x in samples], half, c)
        if cut < limit or limit >= reach:
            break
        limit = min(reach, 2 * limit)
    for _ in range(END_REFINE):
        if cut >= length:
            break
        ok, t = piece.LengthParameter(cut if at_start else length - cut)
        need(ok, '筋端缩进定位失败')
        p, tan = piece.PointAt(t), piece.TangentAt(t) * (1. if at_start else -1.)
        joined = [x for x in samples if max(0., abs(x[1]) - half) >= c
                  or x[0] - math.sqrt(c * c - max(0., abs(x[1]) - half) ** 2) <= cut]
        short = end_shortfall([((p - q) * tan, across) for along, across, q in joined], half, c)
        if short <= 1e-9:
            break
        cut += short
    return c if cut - c <= END_TOL else cut


def side_spans(rt, edges, piece, d, spec):
    half, c = spec.width / 2, spec.clearance
    if c <= 0:
        return [], []
    o = piece.PointAtStart
    dom = piece.Domain
    planes = [rt.Geometry.Plane(o + d * side, d) for side in (-half, half)]
    out = []
    for e in edges:
        for q in part_ribs.edge_points_near(rt, e, piece, half + c, planes):
            across = (q - o) * d
            if abs(across) - half >= c:
                continue
            okp, tp = piece.ClosestPoint(q)
            if not okp or tp <= dom.T0 + 1e-9 or tp >= dom.T1 - 1e-9:
                continue  # beyond an end: end_cut
            out.append((piece.GetLength(rt.Geometry.Interval(dom.T0, tp)), across, q))
    return merged(spans([x[:2] for x in out], half, c)), out


def refined_end(rt, piece, pos, inward, samples, spec):
    """Arc length of a new open end at pos on piece, moved on (inward: +1 towards larger arc length, -1 towards
    smaller) until the rib's planar end face keeps the clearance from the samples (s, across, point) of the gap it
    faces (end_shortfall, END_REFINE rounds; as end_cut)."""
    half, c = spec.width / 2, spec.clearance
    gap = [x for x in samples if (x[0] - pos) * inward < 0]
    for _ in range(END_REFINE):
        ok, t = piece.LengthParameter(pos)
        need(ok, '筋端缩进定位失败')
        p, tan = piece.PointAt(t), piece.TangentAt(t) * inward
        short = end_shortfall([((p - q) * tan, across) for s, across, q in gap], half, c)
        if short <= 1e-9:
            break
        pos += short * inward
    return pos


def rib_rows(rt, part, face, dup, full, base, spec, label):
    """Trimmed-face pieces on the rib plane through one base point, with end treatment."""
    offset, p, d = base
    plane = rt.Geometry.Plane(p, d)
    line, nudge = section_through(rt, full, plane, p)
    need(line is not None, '{}：筋平面与曲面求交失败（过基点的截面线不存在）'.format(label))
    if nudge:  # the face is cut on the same moved plane as the full surface
        plane = rt.Geometry.Plane(p + d * nudge, d)
    rows = []
    for k, piece in enumerate(plane_cut(rt, dup, plane)):
        ok, t = line.ClosestPoint(piece.PointAtNormalizedLength(.5))
        if not ok or line.PointAt(t).DistanceTo(piece.PointAtNormalizedLength(.5)) > ON_CURVE:
            continue  # another branch of the same plane section (e.g. far side of a cylinder)
        name = '{}.s{}'.format(label, k)
        length = piece.GetLength()
        if piece.IsClosed:
            rows.append(dict(rib=name, ends=[], face_length_mm=length, exposed_length_mm=length, core=piece,
                             curve=piece, plane=plane, D=d, status='OK'))
            continue
        a, b = piece.PointAtStart, piece.PointAtEnd
        kinds = [end_kind(rt, part, face, a, -piece.TangentAtStart, d, spec),
                 end_kind(rt, part, face, b, piece.TangentAtEnd, d, spec)]
        free = free_edges(rt, part, face, dup, spec) if 'OPEN' in kinds else ()
        cut = [0. if kd == 'WALL' else end_cut(rt, free, piece, i == 0, d, spec) for i, kd in enumerate(kinds)]
        exposed = length - sum(cut)
        row = dict(rib=name, ends=kinds, face_length_mm=length, exposed_length_mm=exposed, plane=plane, D=d,
                   end_cut_mm=[round(x, 3) for x in cut])
        if exposed < spec.min_length:
            rows.append(dict(row, status='DROPPED_TOO_SHORT'))
            continue
        stretches, near = side_spans(rt, free_edges(rt, part, face, dup, spec), piece, d, spec)
        lo_end, hi_end = cut[0], length - cut[1]
        # a stretch joined to an end and reaching less than END_TOL past it is that end's (end_cut stopped it there)
        stretches = [(lo, hi) for lo, hi in stretches if not (lo <= lo_end and hi < lo_end + END_TOL)
                     and not (hi >= hi_end and lo > hi_end - END_TOL)]
        keep = part_ribs.subtract_intervals((lo_end, hi_end), stretches)
        if keep == [(cut[0], length - cut[1])]:
            rows.append(dict(row, status='OK', **trimmed(rt, piece, cut[0], length - cut[1], kinds, spec, name)))
            continue
        pieces = []
        for j, (a, b) in enumerate(keep):
            kd = [kinds[0] if a == cut[0] else 'OPEN', kinds[1] if b == length - cut[1] else 'OPEN']
            a = a if a == cut[0] else refined_end(rt, piece, a, 1, near, spec)
            b = b if b == length - cut[1] else refined_end(rt, piece, b, -1, near, spec)
            if b - a < spec.min_length:
                continue
            pieces.append(dict(row, rib='{}.h{}'.format(name, j), ends=kd, exposed_length_mm=b - a, status='OK',
                               end_cut_mm=[round(a, 3), round(length - b, 3)], **trimmed(rt, piece, a, b, kd, spec, name)))
        rows.append(dict(row, status='SPLIT_AT_EDGES' if pieces else 'DROPPED_TOO_SHORT',
                         side_stretches=[[round(lo, 3), round(hi, 3)] for lo, hi in stretches]))
        rows += pieces
    return rows


def trimmed(rt, piece, a, b, kinds, spec, name):
    """{'core': the piece from arc length a to b, 'curve': that extended by embed at its WALL ends}."""
    length = piece.GetLength()
    ok0, t0 = piece.LengthParameter(a)
    ok1, t1 = piece.LengthParameter(b)
    need(ok0 and ok1, name + ': 筋端缩进定位失败')
    core = piece.Trim(t0, t1) if a > 0 or b < length else piece.DuplicateCurve()
    need(core is not None, name + ': 筋端缩进失败')
    curve = core
    for end, kd in zip((rt.Geometry.CurveEnd.Start, rt.Geometry.CurveEnd.End), kinds):
        if kd == 'WALL':
            curve = curve.Extend(end, spec.embed, rt.Geometry.CurveExtensionStyle.Line)
            need(curve is not None, name + ': 筋端伸入墙体失败')
    return dict(core=core, curve=curve)


def samples(curve, n):
    return [curve.PointAtNormalizedLength((i + .5) / n) for i in range(n)]


def sag_and_tilt(rt, face, row, spec):
    """Largest drop of the face below the rib side lines, and the largest normal tilt out of the rib plane."""
    srf, d = face.UnderlyingSurface(), row['D']
    sag, tilt = 0., 0.
    for p in samples(row['core'], SAG_SAMPLES):
        up, t = in_plane_up(face, d, p)
        tilt = max(tilt, t)
        for j in (-.5, .5):
            q = p + d * (spec.width * j)
            reach = max(20., 5 * spec.width)
            probe = rt.Geometry.LineCurve(q + up * spec.height, q - up * reach)
            hits = rt.Geometry.Intersect.Intersection.CurveSurface(probe, srf, CAD_TOL, CAD_TOL)
            pts = [hits[i].PointA for i in range(hits.Count)] if hits is not None else []
            if pts:
                hit = min(pts, key=lambda h: h.DistanceTo(q))
                sag = max(sag, (q - hit) * up)
    return sag, tilt


def offset(rt, curve, plane, distance, up_hint):
    """Planar offset of curve by |distance| towards +up_hint (distance > 0) or -up_hint (< 0)."""
    mid = curve.PointAtNormalizedLength(.5)
    for signed in (distance, -distance):
        out = curve.Offset(plane, signed, CAD_TOL, rt.Geometry.CurveOffsetCornerStyle.Sharp)
        need(out is not None and len(out) == 1, '截面线偏移失败（曲率半径可能小于筋高或嵌入深度）')
        c = out[0]
        ok, t = c.ClosestPoint(mid)
        if ((c.PointAt(t) - mid) * up_hint) * distance > 0:
            return c
    raise RibError('截面线偏移方向无法确定')


def rib_solid(rt, face, row, spec):
    curve, plane, d = row['curve'], row['plane'], row['D']
    at = curve.PointAtNormalizedLength(.5) if curve.IsClosed else row['core'].PointAtNormalizedLength(.5)
    up, _ = in_plane_up(face, d, at)
    top = offset(rt, curve, plane, spec.height, up)
    bottom = offset(rt, curve, plane, -row['depth'], up)
    if curve.IsClosed:
        loops = [top, bottom]
    else:
        joined = rt.Geometry.Curve.JoinCurves([bottom, rt.Geometry.LineCurve(bottom.PointAtEnd, top.PointAtEnd), top,
                                               rt.Geometry.LineCurve(top.PointAtStart, bottom.PointAtStart)], 2 * CAD_TOL)
        need(joined is not None and len(joined) == 1 and joined[0].IsClosed, row['rib'] + ': 筋截面轮廓不闭合')
        loops = [joined[0]]
    for loop in loops:
        need(rt.Geometry.Intersect.Intersection.CurveSelf(loop, CAD_TOL).Count == 0,
             row['rib'] + ': 筋截面轮廓自交（曲率半径小于筋高或嵌入深度）')
    planar = rt.Geometry.Brep.CreatePlanarBreps(loops, CAD_TOL)
    need(planar is not None and len(planar) == 1 and planar[0].Faces.Count == 1, row['rib'] + ': 筋截面平面构造失败')
    profile = planar[0]
    profile.Translate(d * (-spec.width / 2))
    o = profile.GetBoundingBox(True).Center
    solid = profile.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + d * spec.width), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, row['rib'] + ': 筋实体拉伸失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    local = solid.DuplicateBrep()
    local.Transform(rt.Geometry.Transform.PlaneToPlane(plane, rt.Geometry.Plane.WorldXY))
    bb = local.GetBoundingBox(True)
    row['width_measured_mm'] = bb.Max.Z - bb.Min.Z
    need(abs(row['width_measured_mm'] - spec.width) < 1e-6, row['rib'] + ': 筋厚度不等于设定值')
    return solid


def check_seat(rt, part, face, row, spec):
    """Hidden bottom (depth - embed/2 below the centre curve, across the width) must lie in material."""
    d = row['D']
    bad, occupied, n = 0, 0, 0
    for p in samples(row['core'], 19):
        up, _ = in_plane_up(face, d, p)
        for j in (-.45, 0., .45):
            q = p + d * (spec.width * j)
            bad += not inside(rt, part, q - up * (row['depth'] - spec.embed / 2))
            occupied += inside(rt, part, q + up * (spec.height / 2))
            n += 1
    return dict(seat_points_outside_material=bad, body_points_inside_existing=occupied, samples=n)


def at_offset(face, p, up, distance):
    """The point on the ray p + t up (p on the face) whose distance from the face's surface is `distance` (bisection)."""
    srf = face.UnderlyingSurface()

    def away(t):
        q = p + up * t
        ok, u, v = srf.ClosestPoint(q)
        return srf.PointAt(u, v).DistanceTo(q)
    lo, hi = 0., 4. * distance + 1.
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if away(mid) < distance else (lo, mid)
    return p + up * ((lo + hi) / 2)


def top_probes(rt, result, face, kept, spec, part=None, solids=None):
    """Per rib at 1/4, 1/2, 3/4: 0.25 mm below the top is material, 0.25 mm above is not, unless (part given)
    that point was already material of the part (a wall the rib runs against, e.g. on a small concave fillet)
    or (solids given, one per kept rib) it lies in another rib (a taller rib crossing there)."""
    bad = []
    for k, r in enumerate(kept):
        h = r['spec'].height if 'spec' in r else spec.height
        for q in (.25, .5, .75):
            p = r['core'].PointAtNormalizedLength(q)
            up = in_plane_up(face, r['D'], p)[0]
            if r.get('common_top'):  # the top is the face offset by h; up the (possibly leaning) rib plane to it
                below_top, above = at_offset(face, p, up, h - .25), at_offset(face, p, up, h + .25)
            else:
                below_top, above = p + up * (h - .25), p + up * (h + .25)
            if not inside(rt, result, below_top) or (inside(rt, result, above) and not (
                    part is not None and inside(rt, part, above)) and not part_ribs.other_rib(rt, above, solids, k)):
                bad.append(dict(rib=r['rib'], q=q))
    return dict(checked=3 * len(kept), failures=bad)


def seat(rt, part, face, row, spec):
    """Sag, tilt, depth and seat check of a row for the given rib size (all depend on the width)."""
    row['sag_mm'], row['max_tilt_deg'] = sag_and_tilt(rt, face, row, spec)
    row['depth'] = spec.embed + max(0., row['sag_mm'])
    row['seat'] = check_seat(rt, part, face, row, spec)
    return row


def resize(rt, part, face, kept, spec, first_no=1):
    """Number the kept ribs from first_no and check again every rib with a size of its own (RibSpec.sizes)."""
    for i, r in enumerate(kept):
        r['no'] = first_no + i
        own = part_ribs.rib_spec(spec, r['line'][0] != 'A', r['no'])
        if (own.width, own.height) == (r['spec'].width, r['spec'].height):
            continue
        seat(rt, part, face, r, own)
        r.update(spec=own, resized=True)
        need(not r['seat']['seat_points_outside_material'],
             '第 {} 根筋（{}）改为筋厚 {:g}、筋高 {:g} 后悬空于孔或边缘之外，请减小筋厚'.format(r['no'], r['rib'], own.width, own.height))
    part_ribs.parallel_gaps(kept, '筋尺寸')


def united_ribs(rt, part, rows):
    """(part united with every row's solid, how): one Boolean first (as always); when Rhino returns nothing (seen where
    three section-plane ribs cross at one node of a triangle grid, and on a sphere read from STEP where ribs cross near
    its pole and seam), one rib at a time as united_deferred does: a step that fails retried with the two inputs
    swapped, a rib that still fails put back and added after the others. The operands are the same either way; the
    volume check that follows is independent of it."""
    t0 = time.time()
    first = rt.Geometry.Brep.CreateBooleanUnion([part] + [r['solid'] for r in rows], CAD_TOL)
    clock('union_all_at_once', t0)
    if good_union(rt, first):
        return single_solid(rt, first, '布尔并集'), 'ALL_AT_ONCE'
    try:
        return united_deferred(rt, part, rows, '', first=first, advice=UNION_ADVICE)
    except RibError:
        if first and any(b.IsSolid and b.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward for b in first):
            single_solid(rt, first, '布尔并集')  # an enclosed cavity is the cause: say so
        raise


_STAGES = []  # (stage, seconds) of the build running now, for its report ('stages_s'); the union and check helpers add theirs


def clock(name, t0):
    """Record a stage that began at t0 (time.time()); returns now, the next stage's start."""
    now = time.time()
    _STAGES.append((name, round(now - t0, 2)))
    return now


UNION_ADVICE = 'Rhino 在这些筋的交叉处合并失败，请换一个间距、偏移或夹角'


def good_union(rt, out):
    """One valid closed solid whose volume can be computed."""
    return (out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid
            and rt.Geometry.VolumeMassProperties.Compute(out[0], True, False, False, False) is not None)


def united_deferred(rt, base, rows, what='筋', first=None, advice='请换一个分区方向或间距'):
    """(base united with every row's solid, how), for a zoned layout on a curved face (part_ribs_zones_curved), where
    many rib ends meet ribs: one Boolean with all of them; else one at a time, a step that fails retried with the
    inputs swapped and, failing that, the rib put back and added after the others; ribs still left are united among
    themselves first (ribs_one_by_one) and those pieces added. Rhino's union is sensitive to order there; the operands
    and the meaning of the result are the same, and the volume check that follows is independent of it.
    first: the all-at-once union when the caller has already tried it; advice: the end of the error message."""
    if first is None:
        first = rt.Geometry.Brep.CreateBooleanUnion([base] + [r['solid'] for r in rows], CAD_TOL)
    if good_union(rt, first):
        return first[0], 'ALL_AT_ONCE'
    swapped = []

    def add(cur, solid, name=None):
        out = rt.Geometry.Brep.CreateBooleanUnion([cur, solid], CAD_TOL)
        if not good_union(rt, out):
            out = rt.Geometry.Brep.CreateBooleanUnion([solid, cur], CAD_TOL)
            if good_union(rt, out) and name:
                swapped.append(name)
        return out[0] if good_union(rt, out) else None
    cur, pending, deferred = base, list(rows), []
    t0 = time.time()
    while pending:
        left = []
        for r in pending:
            nxt = add(cur, r['solid'], r['rib'])
            if nxt is None:
                left.append(r)
            else:
                cur = nxt
        t0 = clock('union_one_by_one_pass (added {}, left {})'.format(len(pending) - len(left), len(left)), t0)
        if len(left) == len(pending):
            break
        deferred += [r['rib'] for r in left]
        pending = left
    note = 'ONE_BY_ONE' + (' (swapped: {})'.format(','.join(swapped)) if swapped else '') + (
        ' (deferred: {})'.format(','.join(deferred)) if deferred else '')
    if not pending:
        return cur, note
    pieces = ribs_one_by_one(rt, [r['solid'] for r in pending]) or []
    t0 = clock('union_left_ribs_among_themselves ({})'.format(len(pending)), t0)
    for piece in pieces:
        nxt = add(cur, piece)
        if nxt is None:
            raise RibError('{}布尔并集失败（{} 处 Rhino 返回的实体不合法）；{}'.format(
                what, '、'.join(r['rib'] for r in pending), advice))
        cur = nxt
    if not pieces:
        raise RibError('{}布尔并集失败（{} 处 Rhino 返回的实体不合法）；{}'.format(
            what, '、'.join(r['rib'] for r in pending), advice))
    return cur, note + ' (grouped: {})'.format(','.join(r['rib'] for r in pending))


def void_note(rt, voids):
    """'（最大的约 v mm³，在 (x, y, z) 附近）' for the largest cavity, so a user can find it (a cavity can be a sliver
    where several rib ends meet the face, e.g. 0.002 mm3 at the edge of a triangle grid); '' when not measurable."""
    sized = []
    for b in voids:
        props = rt.Geometry.VolumeMassProperties.Compute(b, True, False, False, False)
        if props is not None and hasattr(props, 'Volume'):
            sized.append((abs(props.Volume), b))
    if not sized:
        return ''
    v, b = max(sized, key=lambda x: x[0])
    c = b.GetBoundingBox(True).Center
    return '（最大的约 {:.3g} mm³，在 ({:.1f}, {:.1f}, {:.1f}) 附近）'.format(v, c.X, c.Y, c.Z)


def single_solid(rt, breps, what):
    """The one closed solid of a union. An inward shell (negative volume) is an enclosed cavity between
    ribs and existing structure: not machinable, so it is an error, never dropped silently."""
    need(breps is not None and len(breps) > 0, what + '失败')
    # Orientation, not volume: an inward shell is exactly a negative volume, and much cheaper to read.
    voids = [b for b in breps if b.IsSolid and b.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward]
    need(not voids, what + '：筋与零件已有结构围成 {} 个封闭空腔{}（无法加工），请降低筋高或调整间距/方向'.format(
        len(voids), void_note(rt, voids)))
    need(len(breps) == 1, what + '没有得到单一实体（得到 {} 个）'.format(len(breps)))
    parts = breps[0].GetConnectedComponents()
    need(parts is None or len(parts) <= 1, what + '：结果含 {} 个壳（内部空腔或分离体）'.format(len(parts)))
    return breps[0]


COMMON_TOP_MARGIN = .2  # the slab's surface patch: the face's trimmed parameter box widened by this share each way


def patch_window(lo, hi, dom_lo, dom_hi, periodic, margin=COMMON_TOP_MARGIN):
    """(a, b): the parameter span lo..hi widened by margin x its length each way, kept inside the surface domain;
    a periodic direction the face goes (nearly) all the way round takes the whole period."""
    m = margin * (hi - lo)
    if periodic and hi - lo + 2 * m >= dom_hi - dom_lo:
        return dom_lo, dom_hi
    if periodic:
        return lo - m, hi + m
    return max(dom_lo, lo - m), min(dom_hi, hi + m)


def face_patch(rt, face):
    """(patch, sign): the face's underlying surface over a window around the face (patch_window), and the sign that
    turns the bare surface's normal into the face's outward one (an offset by sign * d lies d out of the face)."""
    srf = face.UnderlyingSurface()
    box = rt.Geometry.BoundingBox.Empty
    for loop in face.Loops:
        box.Union(loop.To2dCurve().GetBoundingBox(True))
    spans = [rt.Geometry.Interval(*patch_window(lo, hi, srf.Domain(k).T0, srf.Domain(k).T1, srf.IsPeriodic(k)))
             for k, (lo, hi) in enumerate(((box.Min.X, box.Max.X), (box.Min.Y, box.Max.Y)))]
    patch = srf.Trim(spans[0], spans[1])
    need(patch is not None, '筋顶公共曲面：截取曲面片失败')
    u, v = box.Center.X, box.Center.Y
    return patch, (1. if face.NormalAt(u, v) * srf.NormalAt(u, v) > 0 else -1.)


def common_top_slab(rt, face, height, below):
    """The solid between the face's surface offset by -below and by +height, over a patch of that surface around the
    face (face_patch). Every rib clipped to it has its top on the same offset surface (height along the face
    normal), so crossing ribs share their top exactly. The whole surface is not used: on a closed sphere Rhino's
    intersection with it returns the unclipped rib as a second piece."""
    patch, sign = face_patch(rt, face)
    mid = patch.Offset(sign * (height - below) / 2, CAD_TOL)  # midway between the two offsets, then both ways
    need(mid is not None, '筋顶公共曲面：曲面偏移失败')
    slab = rt.Geometry.Brep.CreateFromOffsetFace(rt.Geometry.Brep.CreateFromSurface(mid).Faces[0], (height + below) / 2,
                                                 CAD_TOL, True, True)
    need(slab is not None and slab.IsValid and slab.IsSolid, '筋顶公共曲面：偏移实体构造失败（曲率半径可能小于筋高）')
    if slab.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        slab.Flip()
    return slab


TOP_SLIVER_MM = 1.


def top_slivers(rt, result, face, kept):
    """Edges of the united solid shorter than TOP_SLIVER_MM lying above half the lowest rib's height (rib tops, not roots
    or the part's own edges): [dict(length_mm, at, height_mm)], shortest first. A tet mesher seeded at 2 mm stops at
    0.2 mm (Abaqus minSizeFactor 0.1), but edges up to ~1 mm made it fail at 4 and 2 mm (TOP_SLIVER_MM)."""
    band = .5 * min(r['spec'].height for r in kept)
    out = []
    for e in result.Edges:
        length = e.GetLength()
        if length >= TOP_SLIVER_MM:
            continue
        m = e.PointAt(e.Domain.Mid)
        ok, u, v = face.ClosestPoint(m)
        if not ok:
            continue
        q = face.PointAt(u, v)
        h = (m - q) * normal_uv(face, u, v)
        if h > band:
            out.append(dict(length_mm=round(length, 6), at=[round(c, 4) for c in (m.X, m.Y, m.Z)], height_mm=round(h, 4)))
    return sorted(out, key=lambda d: d['length_mm'])


def clip_to_common_top(rt, face, row, spec, slabs, below):
    """The row's solid built 2 mm taller and clipped to the common-top slab of its height (slabs: cache by height);
    below: how far the slab reaches under the face (more than any rib's depth)."""
    key = spec.height
    if key not in slabs:
        slabs[key] = common_top_slab(rt, face, spec.height, below)
    tall = rib_solid(rt, face, dict(row), replace(spec, height=spec.height + 2.))
    out = rt.Geometry.Brep.CreateBooleanIntersection(tall, slabs[key], CAD_TOL)
    need(out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid,
         '{}：筋顶裁到公共曲面失败（得到 {} 块）'.format(row['rib'], 0 if out is None else len(out)))
    if out[0].SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        out[0].Flip()
    return out[0]


NETWORK_EXTRA = dict(A=(2., 1.), B=(5., 2.5), C=(8., 4.))  # mm above the height, below the depth, per family


def network_slab(rt, face, height, embed, slabs):
    """The slab for a network of ribs of this height (cached in slabs, which may hold the hole rings' slab: the same
    object, so ring tops and rib tops coincide exactly)."""
    if height not in slabs:
        slabs[height] = common_top_slab(rt, face, height, embed)
    return slabs[height]


def tall_rib(rt, face, row):
    """The row's rib built NETWORK_EXTRA taller and deeper (its family's amounts); the width is measured on it."""
    up, down = NETWORK_EXTRA.get(row['rib'][:1], NETWORK_EXTRA['A'])
    r = dict(row, depth=row['depth'] + down)
    solid = rib_solid(rt, face, r, replace(row['spec'], height=row['spec'].height + up))
    row['width_measured_mm'] = r['width_measured_mm']
    return solid


def tight_volume(rt, brep):
    """Volume with relative tolerance 1e-9 and absolute 1e-3 mm3 (the default leaves about 1e-6 relative on a large
    curved panel, as large as the check's limit); None when Rhino cannot compute it."""
    props = rt.Geometry.VolumeMassProperties.Compute(brep, True, False, False, False, 1e-9, 1e-3)
    return props.Volume if props is not None else None


def network_united(rt, part, face, kept, slabs):
    """(result, note, talls, per-rib clipped solids, steps): the network route described at NETWORK_EXTRA. steps: per
    rib height, (the solid before, the clipped network pieces of that height, the solid after) for the check. Raises
    RibError when a Boolean does not give clean solids (the caller then clips each rib, as before)."""
    t0 = time.time()
    talls = [tall_rib(rt, face, r) for r in kept]
    groups = {}
    for k, r in enumerate(kept):
        groups.setdefault(r['spec'].height, []).append(k)
    clipped, steps, cur, n = [None] * len(kept), [], part, 0
    for h, ks in sorted(groups.items()):
        slab = network_slab(rt, face, h, kept[ks[0]]['spec'].embed, slabs)
        for k in ks:
            out = rt.Geometry.Brep.CreateBooleanIntersection(talls[k], slab, CAD_TOL)
            need(out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid,
                 '{}：筋顶裁到公共曲面失败'.format(kept[k]['rib']))
            clipped[k] = out[0]
        t0 = clock('network_ribs_clipped (height {:g})'.format(h), t0)
        tall = [talls[k] for k in ks]
        u = tall if len(tall) == 1 else rt.Geometry.Brep.CreateBooleanUnion(tall, CAD_TOL)
        if not u or not all(b.IsValid and b.IsSolid for b in u):
            u = ribs_one_by_one(rt, tall)
        need(u and all(b.IsValid and b.IsSolid for b in u), '高筋合并失败（筋高 {:g}）'.format(h))
        t0 = clock('network_union_tall (height {:g}, {} pieces)'.format(h, len(u)), t0)
        nets = []
        for piece in u:
            out = rt.Geometry.Brep.CreateBooleanIntersection(piece, slab, CAD_TOL)
            need(out and all(b.IsValid and b.IsSolid for b in out), '筋网裁到公共筋顶失败（筋高 {:g}）'.format(h))
            nets += list(out)
        for b in nets:
            if b.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
                b.Flip()
        t0 = clock('network_clip (height {:g})'.format(h), t0)
        # the pieces of one height do not meet each other: all with the part at once, else one at a time
        out = rt.Geometry.Brep.CreateBooleanUnion([cur] + nets, CAD_TOL)
        if good_union(rt, out):
            after = single_solid(rt, out, '筋网与零件并集')
        else:
            after = cur
            for net in nets:
                out = rt.Geometry.Brep.CreateBooleanUnion([after, net], CAD_TOL)
                if not good_union(rt, out):
                    out = rt.Geometry.Brep.CreateBooleanUnion([net, after], CAD_TOL)
                need(good_union(rt, out), '筋网与零件合并失败（筋高 {:g}）'.format(h))
                after = single_solid(rt, out, '筋网与零件并集')
        steps.append((h, cur, nets, after))
        cur, n = after, n + len(nets)
        t0 = clock('network_union_part (height {:g}, {} pieces)'.format(h, len(nets)), t0)
    for b in clipped:
        if b.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
            b.Flip()
    return cur, 'NETWORK ({} heights, {} pieces)'.format(len(groups), n), talls, clipped, steps


NETWORK_PROBE_STEP = 20.  # mm between the probes along each rib's core (network_volume_check)


def solids_meet(rt, a, b):
    """Bounding boxes of the two solids overlap (a pair that does not really overlap adds 0)."""
    p, q = a.GetBoundingBox(True), b.GetBoundingBox(True)
    return all(p.Min[k] <= q.Max[k] + CAD_TOL and q.Min[k] <= p.Max[k] + CAD_TOL for k in range(3))


PROBE_END_INSET = .5  # mm: the probes at a rib's two ends go this far in (exactly at an end they lie on its end face)


def probe_runs(rt, face, row, solid):
    """Runs of consecutive probes [(point, mm along the core)] of a rib: every NETWORK_PROBE_STEP mm along its core
    (the two ends PROBE_END_INSET in), half way up, the points inside the rib's own solid."""
    core = row['core']
    length = core.GetLength()
    ts = list(core.DivideByCount(max(2, int(length / NETWORK_PROBE_STEP)), True))
    if length > 2 * PROBE_END_INSET:
        ts[0], ts[-1] = core.LengthParameter(PROBE_END_INSET)[1], core.LengthParameter(length - PROBE_END_INSET)[1]
    pts = []
    for t in ts:
        p = core.PointAt(t)
        pts.append((at_offset(face, p, in_plane_up(face, row['D'], p)[0], row['spec'].height / 2),
                    round(core.GetLength(rt.Geometry.Interval(core.Domain.T0, t)), 1)))
    if polyline_inside(rt, solid, [q for q, at in pts]):  # the usual case: every probe in the rib, one test
        return [pts]
    runs, cur = [], []
    for q, at in pts:
        if inside(rt, solid, q):
            cur.append((q, at))
        elif cur:
            runs.append(cur)
            cur = []
    return runs + ([cur] if cur else [])


def polyline_inside(rt, solid, points):
    """True when the first point is inside the solid and the polyline through all points never meets its boundary:
    then the whole line, every point on it included, is material. False when either cannot be shown (the caller then
    tests each point): one intersection of the polyline with the solid instead of a point test per probe (fairing:
    1.6 s instead of 73.5 s for 4694 probes, rhino_network_check_speed_diag.py)."""
    if not inside(rt, solid, points[0]):
        return False
    if len(points) == 1:
        return True
    ok, overlaps, hits = rt.Geometry.Intersect.Intersection.CurveBrep(rt.Geometry.PolylineCurve(points), solid, CAD_TOL)
    return bool(ok) and not (overlaps and len(overlaps)) and not (hits and len(hits))


def network_volume_check(rt, part, face, kept, talls, clipped, slabs, steps):
    """(note, relative error, failures) of the network route's result, three checks independent of its Booleans:
    1. each height's clipped network: V = sum V(clipped rib) - sum over overlapping pairs V(tall_i n tall_j n slab)
       + sum over triples (three ribs through one node, triangle grids), from small Booleans of the ribs only (a pair's
       piece as clipped_i n tall_j) - the network's union and clip are not used;
    2. each union with the part: V(after) = V(before) + V(network) - V(before n network) (one Boolean intersection);
    3. probes every NETWORK_PROBE_STEP mm along each rib's core, half way up: material of the rib must be material of
       the result (the old route's union dropped a 100 mm stretch of a rib that its volume check did not see); one
       polyline through a rib's probes (polyline_inside), each probe tested only where that cannot show it.
    (note, the largest relative error of 1. and 2. (None when a Boolean of 2. fails), failures: messages or the probes
    outside the result (rib, position along it), the result's expected volume by 2., its volume)."""
    worst, exp_after, v_after = 0., None, None

    def tv(b):
        v = tight_volume(rt, b)
        need(v is not None, '筋网校核：无法计算体积')
        return v
    t0 = time.time()
    for h, before, nets, after in steps:
        slab = slabs[h]
        ks = [k for k, r in enumerate(kept) if r['spec'].height == h]
        expected = sum(tv(clipped[k]) for k in ks)
        pairs = {}
        for x, i in enumerate(ks):
            for j in ks[x + 1:]:
                if not solids_meet(rt, clipped[i], clipped[j]):
                    continue
                # clipped_i n tall_j = tall_i n tall_j n slab: one Boolean of two rib-sized solids (tall_j's top and
                # bottom lie off the slab's, so no faces coincide)
                col = [c for c in (rt.Geometry.Brep.CreateBooleanIntersection(clipped[i], talls[j], CAD_TOL) or []) if c.IsSolid]
                if col:
                    pairs[(i, j)] = col
                    expected -= sum(tv(c) for c in col)
        for (i, j), col in pairs.items():
            for k in ks:
                if k > j and (i, k) in pairs and (j, k) in pairs:
                    for c in col:
                        expected += sum(tv(t) for t in (rt.Geometry.Brep.CreateBooleanIntersection(c, talls[k], CAD_TOL) or [])
                                        if t.IsSolid)
        actual = sum(tv(b) for b in nets)
        worst = max(worst, abs(actual - expected) / actual)
        t0 = clock('check_network_pieces (height {:g}, {} pairs)'.format(h, len(pairs)), t0)
        common = []  # piece by piece (the pieces do not meet): each Boolean only sees the part near its piece
        for net in nets:
            out = rt.Geometry.Brep.CreateBooleanIntersection(before, net, CAD_TOL)
            if out is None or not all(b.IsSolid for b in out):
                return 'NETWORK_PIECES', None, ['筋网与零件求交失败（筋高 {:g}）'.format(h)], None, None
            common += list(out)
        v_after, exp_after = tv(after), tv(before) + actual - sum(tv(b) for b in common)
        worst = max(worst, abs(v_after - exp_after) / v_after)
        t0 = clock('check_network_part_intersection (height {:g})'.format(h), t0)
    result, bad = steps[-1][3], []
    for k, r in enumerate(kept):
        for run in probe_runs(rt, face, r, clipped[k]):
            if not polyline_inside(rt, result, [q for q, at in run]):
                bad += [dict(rib=r['rib'], at_mm=at) for q, at in run if not inside(rt, result, q)]
    clock('check_network_probes', t0)
    return 'NETWORK_PIECES', worst, bad, exp_after, v_after


def material_missing(rt, face, kept, solids, result):
    bad = []
    for k, r in enumerate(kept):
        for run in probe_runs(rt, face, r, solids[k]):
            if not polyline_inside(rt, result, [q for q, at in run]):
                bad += [dict(rib=r['rib'], at_mm=at) for q, at in run if not inside(rt, result, q)]
    return bad


DENSE_PROBE_STEP = 5.  # mm between the dense probes of a rib a union lost material of (union_retry)
RETRY_TOLS = (1e-2, 1e-4)  # mm: the other tolerances of the second-opinion unions (union_retry)


def dense_missing(rt, face, row, solid, result):
    """Dense probes of one rib: every DENSE_PROBE_STEP mm along its core (0.2 mm in from the ends), at 1/4, 1/2 and 3/4
    of its height; [mm along] of those in the rib's own solid but not in the result."""
    core, h = row['core'], row['spec'].height
    length = core.GetLength()
    n = max(2, int(length / DENSE_PROBE_STEP))
    out = []
    for i in range(n + 1):
        at = min(max(i * length / n, .2), length - .2)
        p = core.PointAt(core.LengthParameter(at)[1])
        up = in_plane_up(face, row['D'], p)[0]
        for frac in (.25, .5, .75):
            q = at_offset(face, p, up, h * frac)
            if inside(rt, solid, q) and not inside(rt, result, q):
                out.append(round(at, 1))
    return out


def union_retry(rt, part, face, kept, solids, result, bad):
    lost = sorted({b['rib'] for b in bad})
    lost_rows = [(r, s) for r, s in zip(kept, solids) if r['rib'] in lost]
    v0 = part_ribs.volume(rt, result)
    bound = sum(part_ribs.volume(rt, s) for r, s in lost_rows)

    def all_at_once(order, tol):
        out = rt.Geometry.Brep.CreateBooleanUnion([part] + order, tol)
        return out[0] if good_union(rt, out) else None

    def ribs_first():
        pieces = ribs_one_by_one(rt, list(solids))
        return all_at_once(list(pieces), CAD_TOL) if pieces else None
    tries = [('REVERSED', CAD_TOL, lambda: all_at_once(list(solids)[::-1], CAD_TOL)), ('RIBS_FIRST', CAD_TOL, ribs_first)]
    tries += [('TOL_{:g}'.format(t), t, (lambda t=t: all_at_once(list(solids), t))) for t in RETRY_TOLS]
    tried, good = [], []
    for how, tol, make in tries:
        t0 = time.time()
        res = make()
        if res is None:
            tried.append(how + ': no single solid')
        elif material_missing(rt, face, kept, solids, res) or any(dense_missing(rt, face, r, s, res) for r, s in lost_rows):
            tried.append(how + ': material probes missing')
        else:
            v = part_ribs.volume(rt, res)
            if not v0 - 1e-6 * v <= v <= v0 + bound + 1e-6 * v:
                tried.append(how + ': volume out of range')
            else:
                good.append((how, tol, res, v))
        clock('union_retry ({})'.format(how), t0)
        for how_a, tol_a, res_a, v_a in good:
            if tol_a != CAD_TOL:
                continue
            for how_b, tol_b, res_b, v_b in good:
                if how_b != how_a and abs(v_a - v_b) <= 1e-6 * v_a:
                    return dict(result=res_a, how=how_a, check=how_b, expected_mm3=v_b, gained_mm3=v_a - v0,
                                lost_ribs=lost, tried=tried)
    if good:
        tried.append('{}: no second union agrees'.format('、'.join(g[0] for g in good)))
    return dict(result=None, lost_ribs=lost, tried=tried)


TRIED = {'REVERSED': '倒序合并', 'RIBS_FIRST': '先合并筋再并零件', 'TOL_0.01': '容差 0.01 合并', 'TOL_0.0001': '容差 0.0001 合并'}
WHY = {'no single solid': '没有得到单一实体', 'material probes missing': '仍缺材料', 'volume out of range': '体积不在合理范围',
       'no second union agrees': '没有第二种合并结果与之体积一致'}


def material_holds(bad, what='规则筋', tried=()):
    """Raise unless every material probe of material_missing is in the result; tried: union_retry's notes."""
    names = sorted({b['rib'] for b in bad})
    also = ''
    if tried:
        also = '（另试了{}）'.format('、'.join('{}：{}'.format(TRIED.get(t.split(': ')[0], t), WHY.get(t.split(': ', 1)[-1], t))
                                          for t in tried))
    need(not bad, '{}合并结果缺材料：{} 根筋（{}{}）共 {} 个探针不在结果里，第一个在 {} 的 {} mm 处。'
                  'Rhino 的布尔并集丢了筋的一段（体积校核也用布尔运算，查不出来）{}；请换一个夹角或间距'.format(
                      what, len(names), '、'.join(names[:4]), ' 等' if len(names) > 4 else '', len(bad), bad[0]['rib'] if bad else '',
                      bad[0]['at_mm'] if bad else '', also))


def keepout_regions(rt, curves, what='禁布区'):
    """[(region curve, its plane)] of keep-out regions on a curved face: planar closed curves, seen along their normal
    (as region densification, part_ribs_regions.planar_regions)."""
    out = []
    for k, c in enumerate(curves or ()):
        name = '第 {} 个{}'.format(k + 1, what)
        need(isinstance(c, rt.Geometry.Curve), name + '：不是曲线')
        need(c.IsClosed, name + '：必须是闭合曲线')
        ok, plane = c.TryGetPlane(1e-6)
        need(ok, name + '：曲面上的' + what + '须为平面曲线（例如在 Top 视图中绘制），按曲线所在平面的法向投到曲面上')
        need(rt.Geometry.Intersect.Intersection.CurveSelf(c, CAD_TOL).Count == 0, name + '：曲线自交')
        amp = rt.Geometry.AreaMassProperties.Compute(c)
        need(amp is not None and amp.Area > CAD_TOL, name + '：面积为 0')
        out.append((c, plane))
    return out


STOP_INTO = .05  # mm a rib ending on a zone rib runs past its wall into it (part_ribs_zones_curved.INTO)


def stop_cuts(rt, nc, cuts, stops):
    """(cuts, {parameter: zone rib}): part_ribs.stop_cuts on a curved face. Each keep-out stretch (parameters of nc) is
    shortened to the first and last zone rib core crossing it, so the rib runs on into the zone up to that zone rib; a
    stretch crossed by one zone rib only is dropped (the rib runs through the zone, part_ribs_zones_curved then cuts that
    zone rib at its walls); a stretch crossed by none, or lying on a zone rib's own line, stays (the rib stops at the zone
    boundary; that zone rib joins it there end to end). stops: dicts with the
    zone rib's name, core (its stretch inside the zone), o, d (its plane), half (half width) and height."""
    if not stops:
        return cuts, {}
    out, at = [], {}
    for a, b in cuts:
        hits, same_line = [], False
        for s in stops:
            x = rt.Geometry.Intersect.Intersection.CurveCurve(nc, s['core'], ON_CURVE, ON_CURVE)
            for i in range(x.Count if x is not None else 0):
                if x[i].IsOverlap:  # a zone rib on this rib's own line: the rib stops at the zone boundary
                    same_line |= x[i].OverlapA.Max > a + 1e-9 and x[i].OverlapA.Min < b - 1e-9
                elif a - 1e-9 <= x[i].ParameterA <= b + 1e-9:
                    hits.append((x[i].ParameterA, s))
        if same_line or not hits:
            out.append((a, b))
            continue
        first, last = min(hits, key=lambda h: h[0]), max(hits, key=lambda h: h[0])
        if last[0] - first[0] > 1e-6:
            out.append((first[0], last[0]))
            at[first[0]], at[last[0]] = first[1], last[1]
    return out, at


def split_keepout(rt, face, row, regs, spec, stops=()):
    """Pieces of a section-plane row outside the keep-out regions (on the side of the face facing them): a kept end
    keeps its kind, a new end is 'KEEPOUT' (square at the region boundary), or with stops (zoned layout, stop_cuts)
    'ZONE': on a zone rib, the solid then cut at that rib's near wall (its far wall when this rib is taller,
    part_ribs.TALLER), piece['cuts']. A closed ring is reopened at a region first (a piece across the seam is joined
    again). [row] when no region meets it."""
    from experiments.part_ribs_regions import curve_stretches, past, wall_cut
    nc = row['core'].ToNurbsCurve()  # an arc cannot take the planar projection; one parameterisation for all
    cuts = curve_stretches(rt, nc, regs, face)
    if not cuts:
        return [row]
    if nc.IsClosed:
        need(nc.ChangeClosedCurveSeam(cuts[0][0]), row['rib'] + '：闭合筋线在禁布区处断开失败')
        cuts = curve_stretches(rt, nc, regs, face)
    cuts, at = stop_cuts(rt, nc, cuts, stops)
    if not cuts:
        return [row]
    lo, hi = nc.Domain.T0, nc.Domain.T1
    own = row['ends'] or ['KEEPOUT', 'KEEPOUT']
    spans = part_ribs.subtract_intervals((lo, hi), cuts)
    # A stop can move the first cut off the seam: the first and last pieces are then one piece across it.
    wrap = bool(at) and nc.IsClosed and len(spans) > 1 and abs(spans[0][0] - lo) < 1e-9 and abs(spans[-1][1] - hi) < 1e-9
    pieces = spans[1:-1] + [(spans[-1][0], spans[0][1])] if wrap else spans
    out = []
    for k, (a, b) in enumerate(pieces):
        across = wrap and k == len(pieces) - 1
        keep_a = not across and abs(a - lo) < 1e-9 and bool(row['ends'])
        keep_b = not across and abs(b - hi) < 1e-9 and bool(row['ends'])
        ends = [own[0] if keep_a else ('ZONE' if a in at else 'KEEPOUT'), own[1] if keep_b else ('ZONE' if b in at else 'KEEPOUT')]
        far = [e == 'ZONE' and spec.height > at[t]['height'] + part_ribs.TALLER for e, t in zip(ends, (a, b))]
        ring, ta, tb = nc, a, b
        if across:  # the same ring with its seam at this piece's start, the piece then one plain interval
            ring = nc.DuplicateCurve()
            need(ring.ChangeClosedCurveSeam(a), row['rib'] + '：跨接缝的筋段换接缝失败')
            ta, tb = ring.Domain.T0, ring.ClosestPoint(nc.PointAt(b))[1]
            need(tb > ta, row['rib'] + '：跨接缝的筋段定位失败')
        mid = (ta + tb) / 2
        cut = [wall_cut(rt, ring, t, mid, at[s], f) if e == 'ZONE' else None for e, t, s, f in zip(ends, (ta, tb), (a, b), far)]
        cut = [dict(c, origin=c['origin'] + c['normal'] * STOP_INTO, into_mm=STOP_INTO) if c else None for c in cut]
        sub = ring.Trim(ta, tb)
        ea = past(rt, ring, ta, False, at[a]['half'] + 1.) if far[0] else ta  # a taller rib runs on to the zone rib's far wall
        eb = past(rt, ring, tb, True, at[b]['half'] + 1.) if far[1] else tb
        curve = ring.Trim(ea, eb)
        need(sub is not None and curve is not None, row['rib'] + '：在禁布区处截取失败')
        for end, kd in zip((rt.Geometry.CurveEnd.Start, rt.Geometry.CurveEnd.End), ends):
            if kd == 'WALL':
                curve = curve.Extend(end, spec.embed, rt.Geometry.CurveExtensionStyle.Line)
                need(curve is not None, row['rib'] + '：筋端伸入墙体失败')
        length = sub.GetLength()
        piece_row = dict(row, rib='{}.k{}'.format(row['rib'], k), ends=ends, core=sub, curve=curve, face_length_mm=length,
                         exposed_length_mm=length, status='OK' if length >= spec.min_length else 'DROPPED_TOO_SHORT')
        if any(cut):
            piece_row.update(cuts=cut, through=[s for s, f in zip(('start', 'end'), far) if f])
        out.append(piece_row)
    row['status'] = 'SPLIT_AT_KEEPOUT'
    return out


def local_reach(row):
    """Half size of the cutting patch at a rib end (part_ribs_surface_paths.cut_at_wall): well past the rib's section
    (2 mm extra for a common top), short of where a long curved rib (a hoop) meets the same wall plane again."""
    return 2 * (row['spec'].height + 2. + row['depth'] + row['spec'].width) + 5.


def build(rt, part, face_index, spec, keepout=(), preview=False, stops=(), rows_out=None, slabs=None):
    """Return (united Brep, report, rib solids) for a non-planar face. Raises RibError. Families at RibSpec.family_angles
    from the first; keepout: planar closed curves whose region (seen along their normal) gets no regular rib;
    ribs in RibSpec.removed are left out after numbering; preview: (None, preview report, centre curves).
    stops (zoned layout, part_ribs_zones_curved): zone ribs a rib cut by a keep-out region runs on to (split_keepout);
    rows_out: a list that receives the kept rows (their cores and planes); slabs: {height: (common-top slab, how far it
    reaches below the face)} already made (hole rings, part_rib_hole_rings_curved): the ribs' tops then go onto it too,
    so a rib running into a ring shares the ring's top exactly."""
    need(isinstance(part, rt.Geometry.Brep) and part.IsValid and part.IsSolid, '零件必须是有效的封闭实体')
    need(0 <= face_index < part.Faces.Count, '面编号超出范围')
    need(spec.count == 0, '曲面首版只支持按间距布筋')
    face = part.Faces[face_index]
    need(not is_planar(face), '平面请使用平面路线')
    del _STAGES[:]
    t0 = time.time()
    dup, p0, n0 = start_point(rt, face)
    # Work on a copy so the input part's own surface object is never shared with a new Brep.
    full = rt.Geometry.Brep.CreateFromSurface(face.UnderlyingSurface().Duplicate())
    need(full is not None, '无法取得面的完整曲面')
    rows, outside, covered = [], dict(A=[], B=[]), {}
    for fam, angle in sorted(spec.family_angles().items()):
        second = fam != 'A'
        ks = spec if fam != 'C' else replace(spec, positions_b=(), offset_b=0.)  # the third family: centred, the second's spacing
        rib_dir = family_direction(rt, n0, spec.angle + angle, False)
        bases, outside[fam], covered[fam] = base_points(rt, face, dup, full, p0, n0, rib_dir, ks, second)
        own = part_ribs.rib_spec(ks, second)
        for base in bases:
            for r in rib_rows(rt, part, face, dup, full, base, own, '{}[{:+.1f}]'.format(fam, base[0])):
                rows.append(dict(r, spec=own, line=(fam, base[0])))
    regs = keepout_regions(rt, keepout)
    cut_by_keepout = []
    if regs:
        new = []
        for r in rows:
            pieces = split_keepout(rt, face, r, regs, r['spec'], stops) if r['status'] == 'OK' else [r]
            if pieces != [r]:
                cut_by_keepout.append(r['rib'])
            new += pieces
        rows = new
    t0 = clock('rib_rows', t0)
    kept = [r for r in rows if r['status'] == 'OK']
    need(kept, part_ribs.no_ribs_message(rows, spec))
    for r in kept:
        seat(rt, part, face, r, r['spec'])
        if r['seat']['seat_points_outside_material']:
            r['status'] = 'REJECTED_OVERHANG'
    kept = [r for r in kept if r['status'] == 'OK']
    need(kept, '所有筋段都悬空于孔或边缘之外')
    resize(rt, part, face, kept, spec)
    t0 = clock('seat_and_sizes', t0)
    last_no = kept[-1]['no']
    kept, gone = part_ribs.drop_removed(kept, spec)
    if rows_out is not None:
        rows_out.extend(kept)
    common = dict(face_index=face_index, start_point=[p0.X, p0.Y, p0.Z], start_normal=[n0.X, n0.Y, n0.Z], last_no=last_no,
                  families=spec.family_angles(), positions_covered={f: c for f, c in covered.items() if c}, removed=[dict(no=r['no'], rib=r['rib']) for r in gone],
                  keepout=dict(regions=len(regs), ribs_cut=cut_by_keepout) if regs else None,
                  dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
                  rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'])
    if preview:
        return None, dict(common, route='PREVIEW', preview=True, spec=spec.__dict__, ribs_built=len(kept),
                          ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height, **core_location(r))
                                for r in kept]), [r['core'] for r in kept]
    from experiments import part_ribs_surface_paths
    given = slabs or {}
    # network slabs (network_united: from the face offset by -embed to +height), the hole rings' one among them, so ring
    # tops and rib tops coincide; deep: per-rib clipping (clip_to_common_top), reaching below every rib's bottom
    net_slabs, deep = {h: s for h, (s, reach) in given.items()}, {}
    # crossing at other than 90 degrees: tops on one offset surface (else Rhino's union fails); also with hole rings
    shared = spec.grid and not spec.classic() or bool(given)
    below = max(r['depth'] for r in kept) + 1.
    # the network route needs every rib whole (a zoned layout cuts rib ends at zone rib walls: per-rib clipping there)
    networkable = not stops and not any(c for r in kept for c in (r.get('cuts') or ()))
    network_failed = []

    def make(shared):
        out = []
        for r in kept:
            r['solid'] = rib_solid(rt, face, r, r['spec'])  # also measures the width
            r['common_top'] = False
            if shared:
                r['solid'], r['common_top'] = clip_to_common_top(rt, face, r, r['spec'], deep, below), True
            for cut in r.get('cuts') or ():  # an end on a zone rib: cut at its wall (split_keepout)
                if cut:
                    r['solid'] = part_ribs_surface_paths.cut_at_wall(rt, r['solid'], cut, r['rib'], local_reach(r))
            out.append(r['solid'])
        return out

    def network():
        """(result, union note, solids, expected volume, check note, actual volume); None when a Boolean fails or the
        check disagrees (the reason kept in network_failed; the caller then clips each rib, as before)."""
        try:
            res, note, talls, clipped, steps = network_united(rt, part, face, kept, net_slabs)
        except RibError as exc:
            network_failed.append(str(exc))
            return None
        t = time.time()
        try:
            check, err, bad, expected, actual = network_volume_check(rt, part, face, kept, talls, clipped, net_slabs, steps)
        except RibError as exc:
            err, bad = None, [str(exc)]
        clock('check_network (all)', t)
        if err is None or err > 1e-6 or bad:
            why = (bad[0] if err is None else '相对误差 {:.1e}'.format(err) if err > 1e-6 else
                   '{} 个探针不在结果里，第一个在 {} 的 {} mm 处'.format(len(bad), bad[0]['rib'], bad[0]['at_mm']))
            network_failed.append('筋网校核不通过（{}）'.format(why))
            return None
        for r, s in zip(kept, clipped):
            r['solid'], r['common_top'] = s, True
        return res, note, clipped, expected, check, actual

    unite = lambda: united_deferred(rt, part, kept, '主筋') if stops else united_ribs(rt, part, kept)
    top_fallback, slivers, top_slivers_kept = None, [], None
    done = network() if shared and networkable else None
    if done is None:
        t0 = time.time()
        solids = make(shared)
        t0 = clock('rib_solids', t0)
        try:
            result, union_note = unite()
        except RibError as exc:
            if shared or not spec.grid:
                raise
            top_fallback = str(exc)
            shared = True
            done = network() if networkable else None
            if done is None:
                t0 = time.time()
                solids = make(shared)
                clock('rib_solids_common_top', t0)
                result, union_note = unite()
        else:
            slivers = top_slivers(rt, result, face, kept) if spec.grid and not shared and TOP_SLIVER_MM > 0 else []
            if slivers and spec.mesh_ready:
                first = result, union_note
                try:
                    shared = True
                    done = network() if networkable else None
                    if done is None:
                        t0 = time.time()
                        solids = make(shared)
                        clock('rib_solids_common_top', t0)
                        result, union_note = unite()
                    top_fallback = '筋顶交叉处有极短边（{} 条，最短 {:.3g} mm），筋顶改用公共偏移面'.format(
                        len(slivers), slivers[0]['length_mm'])
                except RibError as exc:
                    shared, done = False, None
                    solids = make(False)
                    result, union_note = first
                    top_slivers_kept = '改用公共偏移面失败（{}），保留各自平面内的筋顶'.format(exc)
    vol = lambda b: part_ribs.volume(rt, b)
    v_part = vol(part)
    if done is not None:
        result, union_note, solids, expected, check_note, actual = done
    else:
        actual = vol(result)
        # Pieces of one rib line can overlap too (both run into the same thin wall from either side), so the check
        # is the planar route's: two Booleans first, else inclusion-exclusion over every touching pair.
        expected, check_note = checked_volume(rt, part, v_part, actual, kept, vol, same_family=True, family_first=shared)
    crossings = sum(curves_cross(rt, a, b) for i, a in enumerate(kept) for b in kept[i + 1:] if a['rib'][0] != b['rib'][0])
    error = abs(actual - expected) / actual
    need(error <= 1e-6, '体积校核不通过（相对误差 {:.1e}）：Rhino 的布尔并集结果不对{}'.format(
        error, '，请换一个夹角或间距'))
    retry = None
    if done is None:  # the network route ran the same check already (network_volume_check, 3.)
        t0 = time.time()
        bad = material_missing(rt, face, kept, solids, result)
        clock('check_material_probes', t0)
        if bad:  # the union lost a stretch of a rib: another order of the same solids, taken only when proven
            retry = union_retry(rt, part, face, kept, solids, result, bad)
            material_holds(bad if retry['result'] is None else [], tried=retry['tried'])
            result = retry.pop('result')
        if retry is not None:  # the first checks shared the union's loss: two unions built differently decide
            retry['first_expected_mm3'], retry['first_volume_check'] = expected, check_note
            actual, expected = vol(result), retry['expected_mm3']
            error = abs(actual - expected) / actual
            check_note = 'TWO_UNIONS_AGREE ({}, {})'.format(retry['how'], retry['check'])
            union_note += ' -> {} (ALL_AT_ONCE lost material of {})'.format(retry['how'], ','.join(retry['lost_ribs']))
    report = dict(common, route='CURVED_SECTION_PLANE', spec=spec.__dict__, positions_outside=outside, union=union_note,
                  top='COMMON_OFFSET_SURFACE' if shared else 'IN_RIB_PLANE', top_fallback=top_fallback,
                  top_slivers=slivers[:10], top_slivers_kept=top_slivers_kept,
                  network_fallback=network_failed[0] if network_failed else None, union_retry=retry,
        segments_total=len(rows), ribs_built=len(kept), crossings=crossings,
        ends={'WALL': sum(r['ends'].count('WALL') for r in kept), 'OPEN': sum(r['ends'].count('OPEN') for r in kept)},
        rings=sum(1 for r in kept if not r['ends']), part_volume_mm3=v_part, result_volume_mm3=actual,
        expected_volume_mm3=expected, volume_relative_error=error, volume_check=check_note,
        max_tilt_deg=max(r['max_tilt_deg'] for r in kept), max_sag_mm=max(r['sag_mm'] for r in kept),
        tilt_warn_deg=TILT_WARN, tilted=[dict(no=r['no'], rib=r['rib'], deg=round(r['max_tilt_deg'], 1))
                                         for r in kept if r['max_tilt_deg'] > TILT_WARN],
        split_at_edges=[r['rib'] for r in rows if r['status'] == 'SPLIT_AT_EDGES'],
        top_probes=top_probes(rt, result, face, kept, spec, part, solids),
        ribs_touching_existing_material=sum(r['seat']['body_points_inside_existing'] for r in kept),
        stages_s=list(_STAGES),
        result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
        naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked),
        resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height) for r in kept if r.get('resized')],
        ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height,
                   ends=r['ends'], end_cut_mm=r.get('end_cut_mm'), exposed_length_mm=r['exposed_length_mm'], depth_mm=r['depth'],
                   sag_mm=r['sag_mm'], max_tilt_deg=r['max_tilt_deg'], width_measured_mm=r['width_measured_mm'],
                   **core_location(r))
              for r in kept])
    part_ribs.probes_hold(report['top_probes'], '规则筋')
    return result, report, solids


def core_location(row):
    """Plain data locating a rib's core again (part_rib_holes): its rib plane normal and core end / mid points."""
    xyz = lambda p: [p.X, p.Y, p.Z]
    core, d = row['core'], row['D']
    return dict(plane_normal=[d.X, d.Y, d.Z], core_start=xyz(core.PointAtStart), core_mid=xyz(core.PointAtNormalizedLength(.5)),
                core_end=xyz(core.PointAtEnd))


def curves_cross(rt, a, b):
    hits = rt.Geometry.Intersect.Intersection.CurveCurve(a['core'], b['core'], CAD_TOL, CAD_TOL)
    return 0 if hits is None else hits.Count


def boxes_touch(rt, a, b):
    """Rib solids whose bounding boxes overlap. A pair that does not really overlap adds 0 below."""
    p, q = a['solid'].GetBoundingBox(True), b['solid'].GetBoundingBox(True)
    return int(all(p.Min[k] <= q.Max[k] + CAD_TOL and q.Min[k] <= p.Max[k] + CAD_TOL for k in range(3)))


def volume_check(rt, part, v_part, kept, vol, crosses=curves_cross, same_family=False):
    """Expected united volume by inclusion-exclusion, from unions only (Rhino's BooleanIntersection of
    two crossing ribs can return an open piece): each rib's exposed volume from its own union with the
    part, each crossing's exposed overlap from the union of the part with both ribs. Independent of the
    single final union."""
    def exposed(*ribs):
        # Rhino's union is input-order sensitive on nearly tangent rib tops: the same union in another order
        # (or one whose volume Rhino cannot compute: seen on a sphere read from STEP).
        u = None
        for order in itertools.permutations([part] + [r['solid'] for r in ribs]):
            u = rt.Geometry.Brep.CreateBooleanUnion(list(order), CAD_TOL)
            if u is not None and len(u) > 0 and all(
                    rt.Geometry.VolumeMassProperties.Compute(b, True, False, False, False) is not None for b in u):
                break
        return vol(single_solid(rt, u, '+'.join(r['rib'] for r in ribs) + ' 校核并集')) - v_part
    for r in kept:
        r['exposed_mm3'] = exposed(r)
    overlap, crossings = 0., 0
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            if a['rib'][0] == b['rib'][0] and not same_family:
                continue
            n = crosses(rt, a, b)
            if not n:
                continue
            crossings += n
            overlap += a['exposed_mm3'] + b['exposed_mm3'] - exposed(a, b)
    return v_part + sum(r['exposed_mm3'] for r in kept) - overlap, crossings, 'UNION_INCLUSION_EXCLUSION'


def ribs_one_by_one(rt, solids):
    """The union of the solids alone, adding one at a time (the pieces so far may be several bodies; a failed step is
    retried with the inputs swapped); None when a step fails both ways."""
    def touch(a, b):
        p, q = a.GetBoundingBox(True), b.GetBoundingBox(True)
        return all(p.Min[k] <= q.Max[k] + CAD_TOL and q.Min[k] <= p.Max[k] + CAD_TOL for k in range(3))
    cur = [solids[0]] if solids else []
    for s in solids[1:]:
        near = [c for c in cur if touch(c, s)]
        if not near:
            cur.append(s)
            continue
        out = rt.Geometry.Brep.CreateBooleanUnion(near + [s], CAD_TOL)
        if out is None or len(out) == 0:
            out = rt.Geometry.Brep.CreateBooleanUnion([s] + near, CAD_TOL)
        if out is None or len(out) == 0:
            return None
        cur = [c for c in cur if not any(c is n for n in near)] + list(out)
    return cur


def quick_volume_check(rt, part, v_part, solids, vol):
    """Expected volume of part + solids from two Booleans, independent of the final union:
    V(part) + V(R) - V(R n part), R = the union of the solids alone. None when either Boolean does not
    give clean solids; the caller then runs the per-solid inclusion-exclusion check."""
    ribs = list(solids) if len(solids) == 1 else rt.Geometry.Brep.CreateBooleanUnion(solids, CAD_TOL)
    if not ribs or not all(b.IsSolid for b in ribs):
        ribs = ribs_one_by_one(rt, solids)  # Rhino sometimes unites them only one at a time (e.g. ribs of two heights crossing)
    if not ribs or not all(b.IsSolid for b in ribs):
        return None
    common = rt.Geometry.Brep.CreateBooleanIntersection(ribs, [part], CAD_TOL)
    if common is None or not all(b.IsSolid for b in common):
        return None
    return v_part + sum(vol(b) for b in ribs) - sum(vol(b) for b in common)


def family_volume_check(rt, part, rows, vol):
    """Expected volume of part + rib solids from the part united with the first family alone, plus each other rib's
    piece outside that (Boolean differences: small solids whose volumes are measured directly). Independent of the
    final union. None unless both families are there and every Boolean gives clean solids. Ribs of the other family
    overlapping each other would be counted twice: then the check disagrees and the next one decides."""
    first = [r['solid'] for r in rows if r['rib'][:1] == 'A']
    groups = [[r['solid'] for r in rows if r['rib'][:1] == f] for f in ('B', 'C')]
    groups = [g for g in groups if g]
    if not first or not groups or len(first) + sum(len(g) for g in groups) != len(rows):
        return None
    base = rt.Geometry.Brep.CreateBooleanUnion([part] + first, CAD_TOL)
    if base is None or len(base) != 1 or not base[0].IsSolid:
        return None
    base = base[0]
    total = vol(base)
    for k, group in enumerate(groups):  # a third family: its pieces outside the part, the first and the second family
        v_base = None
        for s in group:
            out = rt.Geometry.Brep.CreateBooleanDifference(s, base, CAD_TOL)
            if out is not None and all(b.IsSolid for b in out):
                total += sum(vol(b) for b in out)
                continue
            # The difference can leave an open sliver where three families cross at one node (triangle grid on a
            # dome): the rib's part outside the base from the union of the two instead (still one small Boolean).
            u = rt.Geometry.Brep.CreateBooleanUnion([base, s], CAD_TOL)
            if not good_union(rt, u):  # input-order sensitive near a STEP sphere's pole and seam
                u = rt.Geometry.Brep.CreateBooleanUnion([s, base], CAD_TOL)
            if not good_union(rt, u):
                return None
            v_base = vol(base) if v_base is None else v_base
            total += vol(u[0]) - v_base
        if k + 1 < len(groups):
            nxt = rt.Geometry.Brep.CreateBooleanUnion([base] + group, CAD_TOL)
            if nxt is None or len(nxt) != 1 or not nxt[0].IsSolid:
                return None
            base = nxt[0]
    return total


def checked_volume(rt, part, v_part, actual, rows, vol, same_family=False, family_first=False):
    t0 = time.time()
    checks = [('UNION_MINUS_INTERSECTION', 'check_union_minus_intersection',
               lambda: quick_volume_check(rt, part, v_part, [r['solid'] for r in rows], vol)),
              ('FAMILY_UNION_PLUS_DIFFERENCES', 'check_family_union_plus_differences',
               lambda: family_volume_check(rt, part, rows, vol))]
    for note, stage, check in (checks[::-1] if family_first else checks):
        expected = check()
        t0 = clock(stage, t0)
        if expected is not None and abs(actual - expected) / actual <= 1e-6:
            return expected, note
    expected, _, note = volume_check(rt, part, v_part, rows, vol, boxes_touch, same_family=same_family)
    clock('check_inclusion_exclusion ({} ribs)'.format(len(rows)), t0)
    return expected, note


def rib_face(rt, part, face_index, spec):
    """(face to rib, merged face indices): the index itself, or with merge_coplanar the region of connected
    coplanar faces as one BrepFace (None when the face has no such neighbour)."""
    if not spec.merge_coplanar:
        return face_index, None
    face, region = part_ribs.coplanar_region(rt, part, face_index)
    return (face_index, None) if len(region) == 1 else (face, region)


def capped(spec, walls):
    """cap_to_wall: the family heights capped like the height always was; a per-rib height above the wall is an error."""
    need(walls.get('samples'), '所选面周围没有外壁，无法按外壁限制筋高')  # before walls['min_mm'], absent then
    limit = walls['min_mm'] - spec.wall_gap
    high = [(n, h) for n, w, h in spec.sizes if h > limit + 1e-9]
    need(not high, '“筋高不超过外壁”已打开：{} 的筋高超过外壁限高 {:.2f} mm'.format(
        '、'.join('第 {} 根筋 {:g} mm'.format(n, h) for n, h in high), limit))
    return replace(spec, height=part_ribs.capped_height(spec, walls), height_b=min(spec.height_b, limit) if spec.height_b else 0.)


def planar(rt, part, face_index, spec, frame=None, lines=None, first_no=1, mirror=False, keepout=(), preview=False, stops=()):
    chosen = face_index
    face_index, merged = rib_face(rt, part, face_index, spec)
    walls = part_ribs.measure_walls(rt, part, face_index, spec)
    requested = spec.height
    if spec.cap_to_wall:  # before the rings, so rings and ribs share the capped height
        spec = capped(spec, walls)
    rings, ring_solids = None, []
    if spec.hole_rings:  # rings first: the ribs then run into them like into any wall
        bare = part
        part, face_index, rings, ring_solids = part_ribs.add_hole_rings(rt, part, face_index, spec)
        if ring_solids:
            face_index = rib_face(rt, part, face_index, spec)[0]  # the region again, on the part with rings
            # Independent check (the area x height one assumes a ring touches nothing, e.g. no wall).
            vol = lambda b: part_ribs.volume(rt, b)
            rows = [dict(rib='R{}'.format(k), solid=s) for k, s in enumerate(ring_solids)]
            expected, note = checked_volume(rt, bare, vol(bare), rings['result_volume_mm3'], rows, vol, same_family=True)
            rings.update(volume_check=note, expected_volume_mm3_analytic=rings['expected_volume_mm3'],
                         volume_relative_error_analytic=rings['volume_relative_error'], expected_volume_mm3=expected,
                         volume_relative_error=abs(rings['result_volume_mm3'] - expected) / rings['result_volume_mm3'])
    result, report, solids = part_ribs.build(rt, part, face_index, spec, frame, lines, first_no, mirror, keepout, preview, stops)
    if preview:
        report.update(face_index=chosen, merged_faces=merged, hole_rings=rings,
                      walls=dict(walls, height_requested=requested, height_used=spec.height))
        return None, report, solids
    vol = lambda b: part_ribs.volume(rt, b)
    rows = [dict(rib=r['rib'], solid=s) for r, s in zip(report['ribs'], solids)]
    expected, note = checked_volume(rt, part, report['part_volume_mm3'], report['result_volume_mm3'], rows, vol)
    report.update(route='PLANAR', volume_check=note, face_index=chosen, merged_faces=merged, expected_volume_mm3_analytic=report['expected_volume_mm3'],
                  volume_relative_error_analytic=report['volume_relative_error'], expected_volume_mm3=expected,
                  volume_relative_error=abs(report['result_volume_mm3'] - expected) / report['result_volume_mm3'],
                  hole_rings=rings,
                  walls=dict(walls, height_requested=requested, height_used=spec.height,
                             rib_top_above_wall_mm=spec.height - walls['min_mm'] if walls.get('samples') else None))
    return result, report, list(ring_solids) + list(solids)


def interior_point(rt, face, frame, margin=2.):
    """A point inside the face, at least `margin` mm (along the frame axes) from its boundary, nearest
    the face's area centroid. The centroid itself may fall in a hole (e.g. a ring-shaped web)."""
    dup = face.DuplicateFace(False)
    amp = rt.Geometry.AreaMassProperties.Compute(dup)
    c = amp.Centroid if amp is not None else dup.GetBoundingBox(True).Center
    du, dv = face.Domain(0), face.Domain(1)
    is_in = lambda p: face.IsPointOnFace(*face.ClosestPoint(p)[1:]) == rt.Geometry.PointFaceRelation.Interior
    best = None
    for i in range(41):
        for j in range(41):
            p = face.PointAt(du.ParameterAt(i / 40.), dv.ParameterAt(j / 40.))
            if (best is None or p.DistanceTo(c) < best.DistanceTo(c)) and is_in(p) and all(
                    is_in(p + axis * (sign * margin)) for axis in (frame.XAxis, frame.YAxis) for sign in (1, -1)):
                best = p
    need(best is not None, '双面：所选面上找不到离边界足够远的内部点')
    return best


def opposite_face(rt, part, point, normal):
    """(face index, distance): where a ray from a point on the face, into the part, leaves it again.
    It must be a planar face facing exactly the other way."""
    ray = rt.Geometry.LineCurve(point - normal * (10 * CAD_TOL), point - normal * 1e5)
    ok, overlaps, hits = rt.Geometry.Intersect.Intersection.CurveBrep(ray, part, CAD_TOL)
    need(ok and hits is not None and len(hits) > 0, '双面：从所选面向零件内部找不到对面的面')
    exit_point = min(hits, key=lambda h: h.DistanceTo(point))
    ok, cp, ci, s, t, n = part.ClosestPoint(exit_point, 1.)
    need(ok and ci.ComponentIndexType == rt.Geometry.ComponentIndexType.BrepFace, '双面：对面的交点不在某个面内部')
    face = part.Faces[ci.Index]
    need(is_planar(face) and normal_at(face, cp) * normal < -1 + 1e-9, '双面：对面不是与所选面平行、朝向相反的平面')
    return ci.Index, exit_point.DistanceTo(point)


def build_double(rt, part, face_index, spec, keepout=(), preview=False):
    """Ribs on a planar face and, on the same lines, on the parallel face opposite it (a web's other
    side). The opposite frame is the first one moved through the thickness with its y axis (and so
    its normal) reversed; first-family lines are mirrored accordingly, second-family lines kept (the plain grid), the
    lines of turned families mirrored too (part_ribs.family_layout). Rib numbers continue on side 2."""
    first, r1, s1 = planar(rt, part, face_index, spec, keepout=keepout, preview=preview)
    face = part.Faces[face_index]
    f1 = part_ribs.face_frame(rt, part, face_index, spec.angle)[1]  # the frame r1 was built in
    normal = f1.ZAxis
    on = part if preview else first  # a preview has no result; the opposite face is the part's
    fi2, thickness = opposite_face(rt, on, interior_point(rt, face, f1), normal)
    frame = rt.Geometry.Plane(f1.Origin - normal * thickness, f1.XAxis, -f1.YAxis)
    lines = dict((k, list(v) if (k == 'B' and spec.classic()) else [-x for x in v]) for k, v in r1['lines'].items())
    result, r2, s2 = planar(rt, on, fi2, spec, frame, lines, first_no=part_ribs.rib_count(r1) + 1, mirror=True, keepout=keepout,
                            preview=preview)
    sides = [r1, r2]
    if preview:
        return None, dict(r2, route='PREVIEW', sides=sides, ribs_built=sum(r['ribs_built'] for r in sides), opposite_face=fi2,
                          dropped=r1['dropped'] + r2['dropped'], rejected=r1['rejected'] + r2['rejected'],
                          removed=r1['removed'] + r2['removed']), list(s1) + list(s2)
    report = dict(r2, route='PLANAR_DOUBLE', opposite_face=fi2, web_thickness_mm=thickness, sides=sides,
                  part_volume_mm3=r1['part_volume_mm3'], removed=r1['removed'] + r2['removed'],
                  ribs_built=sum(r['ribs_built'] for r in sides), crossings=sum(r['crossings'] for r in sides),
                  ends={k: sum(r['ends'][k] for r in sides) for k in ('WALL', 'OPEN')},
                  dropped=r1['dropped'] + r2['dropped'], rejected=r1['rejected'] + r2['rejected'],
                  volume_relative_error=max(r['volume_relative_error'] for r in sides),
                  positions_outside=r1['positions_outside'],
                  hole_rings=[r['hole_rings'] for r in sides] if spec.hole_rings else None,
                  hole_avoid=r1.get('hole_avoid'), wall_layout=r1.get('wall_layout'),
                  wall_ends_fitted=sum(r.get('wall_ends_fitted', 0) for r in sides),
                  wall_ends_square_fallback=sum(r.get('wall_ends_square_fallback', 0) for r in sides),
                  merged_faces=[r.get('merged_faces') for r in sides] if spec.merge_coplanar else None,
                  walls=[r['walls'] for r in sides])  # the opposite side uses the same (moved) lines
    return result, report, list(s1) + list(s2)


def resolved_angle(rt, part, face_index, spec):
    """(spec with the angle fixed, report row): with auto_angle the first family follows the face's longest
    straight boundary edge (or its smallest bounding rectangle), plus spec.angle; measured in the frame the
    route itself uses at angle 0 (the planar face frame, or the tangent frame at the curved face's start point)."""
    if not spec.auto_angle:
        return spec, None
    face = part.Faces[face_index]
    if is_planar(face):
        face = rib_face(rt, part, face_index, spec)[0]  # with merge_coplanar, the whole region's boundary
        face = part.Faces[face] if isinstance(face, int) else face
        frame = part_ribs.face_frame(rt, part, face, 0.)[1]
        origin, x, y = frame.Origin, frame.XAxis, frame.YAxis
    else:
        dup, origin, n0 = start_point(rt, face)
        x = family_direction(rt, n0, 0., False)
        y = rt.Geometry.Vector3d.CrossProduct(n0, x)
    detected = part_ribs.boundary_angle(rt, face, origin, x, y)
    need(detected is not None, '自动方向：面边界上找不到可以对齐的方向')
    return replace(spec, angle=detected + spec.angle, auto_angle=False), dict(detected_deg=detected, added_deg=spec.angle,
                                                                               used_deg=detected + spec.angle)


def build_any(rt, part, face_index, spec, keepout=(), preview=False, stops=(), rows_out=None):
    """Planar faces use part_ribs (both sides when spec.double_sided), any other face the
    section-plane route. keepout: closed curves where no regular rib is built (planar face: projected onto it; curved
    face: planar curves seen along their normal). preview: (None, report, rib centre lines), nothing united."""
    need(0 <= face_index < part.Faces.Count, '面编号超出范围')
    spec, auto = resolved_angle(rt, part, face_index, spec)
    result, report, solids = routed(rt, part, face_index, spec, keepout, preview, stops, rows_out)
    report['angle_auto'] = auto
    return result, report, solids


def routed(rt, part, face_index, spec, keepout=(), preview=False, stops=(), rows_out=None):
    if not is_planar(part.Faces[face_index]):
        need(not spec.double_sided, '双面加筋目前只支持平面')
        need(not spec.avoid_holes, '筋线让开孔目前只支持平面')
        need(not (spec.cap_to_wall or spec.wall_layout), '筋高不超过外壁 / 贴墙处理目前只支持平面')
        need(not spec.merge_coplanar, '相连共面面合并只适用于平面')
        zoned = dict(stops=stops, rows_out=rows_out) if stops or rows_out is not None else {}  # zoned layout only
        if not spec.hole_rings:
            return build(rt, part, face_index, spec, keepout, preview, **zoned)
        from experiments import part_rib_hole_rings_curved
        bare = part
        slabs = {}
        part, ring_face, rings, ring_solids = part_rib_hole_rings_curved.add_hole_rings(rt, part, face_index, spec, slabs)
        if ring_solids:
            # The rings stand on the face outside the part and never meet: the volumes add (no Boolean involved; a
            # check made of part + ring unions fails exactly where the rings had to be joined).
            vs = [tight_volume(rt, b) for b in [bare, part] + list(ring_solids)]
            need(None not in vs, '孔边环：无法计算体积')
            expected, actual = vs[0] + sum(vs[2:]), vs[1]
            error = abs(actual - expected) / actual
            need(error <= 1e-6, '孔边环体积校核不通过（相对误差 {:.1e}）'.format(error))
            rings.update(volume_check='PART_PLUS_RINGS', result_volume_mm3=actual, expected_volume_mm3=expected,
                         volume_relative_error=error)
        result, report, solids = build(rt, part, ring_face, spec, keepout, preview, slabs=slabs if ring_solids else None, **zoned)
        report.update(hole_rings=rings, face_index=face_index, face_index_with_rings=ring_face)
        return result, report, (solids if preview else list(ring_solids) + list(solids))
    if spec.double_sided:
        need(not stops, '分区布局暂不能与双面同时使用')
        return build_double(rt, part, face_index, spec, keepout, preview)
    return planar(rt, part, face_index, spec, keepout=keepout, preview=preview, stops=stops)
