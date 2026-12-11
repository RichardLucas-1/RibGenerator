"""Build stiffeners along user-specified paths on curved Brep faces."""

from dataclasses import replace
import math

from experiments import part_ribs, part_ribs_curved
from experiments.part_ribs import CAD_TOL, need, inside

PULL_STEP = .5
RIB_STEP = .5
SPLIT_STEP = .25
LATERAL = .01
MIN_SAMPLES, MAX_SAMPLES = 24, 1000


def sample_count(length, step, lo=MIN_SAMPLES, hi=MAX_SAMPLES):
    return int(min(hi, max(lo, math.ceil(length / step) + 1)))


def runs(flags):
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def end_cut(kind, clearance):
    need(kind in ('WALL', 'OPEN', 'FREE', 'RIB'), '未知的筋端类型：' + str(kind))
    return clearance if kind == 'OPEN' else 0.



def normal_at(face, u, v):
    return part_ribs_curved.normal_uv(face, u, v)


def on_face(rt, face, srf, p):
    ok, u, v = srf.ClosestPoint(p)
    need(ok, '曲面求最近点失败')
    s = srf.PointAt(u, v)
    d = p - s
    n = normal_at(face, u, v)
    lateral = (d - n * (d * n)).Length
    return face.IsPointOnFace(u, v) != rt.Geometry.PointFaceRelation.Exterior and lateral <= LATERAL, s, (u, v)


def pulled_pieces(rt, face, curve, name):
    need(isinstance(curve, rt.Geometry.Curve) and curve.IsValid, name + '：不是有效曲线')
    need(not curve.IsClosed, name + '：闭合曲线暂不支持')
    srf = face.UnderlyingSurface()
    n = sample_count(curve.GetLength(), PULL_STEP, 50, 4000)
    ts = [curve.Domain.ParameterAt(i / (n - 1.)) for i in range(n)]
    hits = [on_face(rt, face, srf, curve.PointAt(t)) for t in ts]
    pieces = []
    for i0, i1 in runs([h[0] for h in hits]):
        pts = [h[1] for h in hits[i0:i1 + 1]]
        own = [i0 == 0, i1 == n - 1]
        for side, (inner, outer) in enumerate(((i0, i0 - 1), (i1, i1 + 1))):
            if own[side]:
                continue
            a, b = ts[inner], ts[outer]
            for _ in range(40):
                m = (a + b) / 2
                if on_face(rt, face, srf, curve.PointAt(m))[0]:
                    a = m
                else:
                    b = m
            p = on_face(rt, face, srf, curve.PointAt(a))[1]
            if side == 0:
                pts.insert(0, p)
            else:
                pts.append(p)
        clean = [pts[0]]
        for p in pts[1:]:
            if p.DistanceTo(clean[-1]) > 1e-4:
                clean.append(p)
        if len(clean) >= 2:
            pieces.append(dict(points=clean, own=own))
    return pieces


def end_kind(rt, part, face, p, outward, spec):
    ok, u, v = face.UnderlyingSurface().ClosestPoint(p)
    n = normal_at(face, u, v)
    probe = p + outward * (spec.embed / 2) + n * min(spec.height / 2, 1.)
    return 'WALL' if inside(rt, part, probe) else 'OPEN'


def trimmed_core(crv, kinds, spec, name):
    length = crv.GetLength()
    cut = [end_cut(kd, spec.clearance) for kd in kinds]
    exposed = length - sum(cut)
    if exposed < spec.min_length:
        return None, exposed
    ok0, t0 = crv.LengthParameter(cut[0])
    ok1, t1 = crv.LengthParameter(length - cut[1])
    need(ok0 and ok1, name + '：筋端缩进定位失败')
    core = crv.Trim(t0, t1) if cut[0] or cut[1] else crv
    need(core is not None, name + '：筋端缩进失败')
    return core, exposed


def plate_plane(rt, face, a, b):
    srf = face.UnderlyingSurface()
    on = []
    for q in (a, b):
        ok, u, v = srf.ClosestPoint(q)
        need(ok, '曲面求最近点失败')
        on.append(srf.PointAt(u, v))
    t = on[1] - on[0]
    need(t.Length > CAD_TOL, '平板筋的两个端点落到面上后重合')
    mid = (on[0] + on[1]) / 2
    ok, u, v = srf.ClosestPoint(mid)
    n = normal_at(face, u, v)
    d = rt.Geometry.Vector3d.CrossProduct(t, n)
    need(d.Unitize(), '平板筋方向与面法向平行，无法确定筋板平面')
    return rt.Geometry.Plane(on[0], d), d, on, srf.PointAt(u, v)


def plate_pieces(rt, sec, ends, mid, on_curve, ideal=None):
    if not sec.IsClosed and sec.PointAtStart.DistanceTo(sec.PointAtEnd) <= on_curve:
        sec.MakeClosed(on_curve)
    ts, hit = [], []
    for q in ends:
        ok, t = sec.ClosestPoint(q)
        ts.append(t)
        hit.append(ok and sec.PointAt(t).DistanceTo(q) <= on_curve)
    if sec.IsClosed:
        if not all(hit):
            return []
        need(sec.ChangeClosedCurveSeam(ts[0]), '平板筋：闭合截面线在端点处断开失败')
        ok, t1 = sec.ClosestPoint(ends[1])
        arcs = [sec.Trim(sec.Domain.T0, t1), sec.Trim(t1, sec.Domain.T1)]
        arcs = [a for a in arcs if a is not None]
        return [min(arcs, key=lambda a: a.PointAtNormalizedLength(.5).DistanceTo(mid))] if arcs else []
    if not any(hit):
        if ideal is None:
            return []
        ok, t = ideal.ClosestPoint(sec.PointAtNormalizedLength(.5))
        return [sec] if ok and ideal.PointAt(t).DistanceTo(sec.PointAtNormalizedLength(.5)) <= on_curve else []
    lo, hi = sorted(ts)
    piece = sec.Trim(lo, hi) if hi - lo > 1e-9 else None
    return [piece] if piece is not None else []


def flat_frame(chord, up):
    c = [float(v) for v in chord]
    u = [float(v) for v in up]
    cl = math.sqrt(sum(x * x for x in c))
    need(cl > 0, '平板筋弦线长度为零')
    c = [x / cl for x in c]
    k = sum(a * b for a, b in zip(u, c))
    u = [a - k * b for a, b in zip(u, c)]
    ul = math.sqrt(sum(x * x for x in u))
    need(ul > 1e-9, '平板筋：面法向与弦线平行，无法确定平顶的向上方向')
    return tuple(c), tuple(x / ul for x in u)


def flat_heights(levels, s_max, height):
    return [s_max + height - s for s in levels]


def plate_rows(rt, part, face, curve, label, spec, flat=False):
    need(isinstance(curve, rt.Geometry.Curve) and curve.IsValid, label + '：不是有效曲线')
    need(curve.IsLinear(CAD_TOL), label + '：平板筋只接受直线（曲线做不成一块平板），请画直线，或关闭“平板筋”')
    plane, d, ends, mid = plate_plane(rt, face, curve.PointAtStart, curve.PointAtEnd)
    chord = ends[1] - ends[0]
    on_curve = part_ribs_curved.ON_CURVE
    full = rt.Geometry.Brep.CreateFromSurface(face.UnderlyingSurface().Duplicate())
    line = part_ribs_curved.through(part_ribs_curved.plane_cut(rt, full, plane), ends[0])
    ideal = plate_pieces(rt, line, ends, mid, on_curve) if line is not None else []
    need(ideal, label + '：平板筋两端不在曲面的同一条截面线上（曲面在两端之间断开），请缩短直线')
    pieces = [pc for sec in part_ribs_curved.plane_cut(rt, face.DuplicateFace(False), plane)
              for pc in plate_pieces(rt, sec, ends, mid, on_curve, ideal[0])]
    joined = list(rt.Geometry.Curve.JoinCurves(pieces, on_curve)) if len(pieces) > 1 else pieces
    rows = []
    for k, piece in enumerate(joined):
        if (piece.PointAtStart - ends[0]) * chord > (piece.PointAtEnd - ends[0]) * chord:
            piece.Reverse()
        name = '{}.s{}'.format(label, k)
        own = [piece.PointAtStart.DistanceTo(ends[0]) <= on_curve, piece.PointAtEnd.DistanceTo(ends[1]) <= on_curve]
        kinds = [('FREE' if mine else end_kind(rt, part, face, pt, outward, spec))
                 for mine, pt, outward in ((own[0], piece.PointAtStart, -piece.TangentAtStart),
                                           (own[1], piece.PointAtEnd, piece.TangentAtEnd))]
        core, exposed = trimmed_core(piece, kinds, spec, name)
        row = dict(rib=name, ends=kinds, face_length_mm=piece.GetLength(), exposed_length_mm=exposed, status='OK', cuts=[None, None],
                   plate=True, plane=plane, D=d)
        rows.append(dict(row, status='DROPPED_TOO_SHORT') if core is None else dict(row, core=core))
    built = [r['core'] for r in rows if 'core' in r]
    if flat and built:
        n = part_ribs_curved.in_plane_up(face, d, mid)[0]
        c, u = flat_frame((chord.X, chord.Y, chord.Z), (n.X, n.Y, n.Z))
        up = rt.Geometry.Vector3d(*u)
        top = dict(origin=ends[0], chord=rt.Geometry.Vector3d(*c), up=up,
                   s_max=max((pc.PointAtNormalizedLength(i / 200.) - ends[0]) * up for pc in built for i in range(201)))
        for r in rows:
            r['flat'] = top
    return rows


def piece_rows(rt, part, face, curve, label, spec):
    rows = []
    for k, pc in enumerate(pulled_pieces(rt, face, curve, label)):
        name = '{}.s{}'.format(label, k)
        crv = rt.Geometry.Curve.CreateInterpolatedCurve(pc['points'], 3, rt.Geometry.CurveKnotStyle.Chord)
        need(crv is not None and crv.IsValid, name + '：曲面上的中心线插值失败')
        kinds = [('FREE' if own else end_kind(rt, part, face, p, outward, spec))
                 for own, p, outward in ((pc['own'][0], crv.PointAtStart, -crv.TangentAtStart),
                                         (pc['own'][1], crv.PointAtEnd, crv.TangentAtEnd))]
        core, exposed = trimmed_core(crv, kinds, spec, name)
        row = dict(rib=name, ends=kinds, face_length_mm=crv.GetLength(), exposed_length_mm=exposed, status='OK', cuts=[None, None])
        if core is None:
            rows.append(dict(row, status='DROPPED_TOO_SHORT'))
            continue
        row['core'] = core
        rows.append(row)
    return rows



def blockers(rt, report, solids, spec, through=True):
    if not report or report.get('route') != 'CURVED_SECTION_PLANE':
        return []
    out = []
    for r, s in zip(report['ribs'], solids):
        d = rt.Geometry.Vector3d(*r['plane_normal'])
        d.Unitize()
        box = s.GetBoundingBox(True)
        box.Inflate(CAD_TOL)
        out.append(dict(name=r['rib'], o=rt.Geometry.Point3d(*r['core_mid']), d=d, half=r['width_measured_mm'] / 2, solid=s, box=box,
                        height=r.get('height_mm', spec.height) if through else float('inf')))
    return out


def dist(b, p):
    return (p - b['o']) * b['d']


def blocked_by(rt, blks, body, n, spec, height=None):
    h = spec.height if height is None else height
    for k, b in enumerate(blks):
        if h > b['height'] + part_ribs.TALLER:
            continue
        for p in body:
            q = p + n * (spec.height / 2)
            if abs(dist(b, p)) < b['half'] and b['box'].Contains(q) and b['solid'].IsPointInside(q, CAD_TOL, False):
                return k
    return None


def flat_height_at(row, p, height):
    f = row['flat']
    return f['s_max'] + height - (p - f['origin']) * f['up']


def flat_crossings(touched, heights, rib_heights, taller=None, node_gap=None):
    taller = part_ribs.TALLER if taller is None else taller
    k = len(touched)
    hit, passes, nodes, i = list(touched), set(), set(), 0
    while i < k:
        x = touched[i]
        if x is None:
            i += 1
            continue
        j = i
        while j + 1 < k and touched[j + 1] == x:
            j += 1
        near = node_gap is not None and any(y is not None and y != x
                                            for y in touched[max(0, i - node_gap):i] + touched[j + 1:j + 1 + node_gap])
        if near:
            nodes.update(range(i, j + 1))
        elif max(heights[max(0, i - 1):min(k, j + 2)]) > rib_heights[x] + taller:
            hit[i:j + 1] = [None] * (j + 1 - i)
            passes.add(x)
        i = j + 1
    return hit, passes, nodes


def split_at_ribs(rt, face, row, blks, spec, node_gap_mm=None):
    core = row['core']
    srf = face.UnderlyingSurface()
    k = sample_count(core.GetLength(), SPLIT_STEP, 50, 20000)
    ts = [core.LengthParameter(core.GetLength() * i / (k - 1.))[1] for i in range(k)]
    pts = [core.PointAt(t) for t in ts]

    def body(t):
        p = core.PointAt(t)
        ok, u, v = srf.ClosestPoint(p)
        n = normal_at(face, u, v)
        tangent = core.TangentAt(t)
        tangent = tangent - n * (tangent * n)
        tangent.Unitize()
        side = rt.Geometry.Vector3d.CrossProduct(n, tangent)
        side.Unitize()
        return [p, p + side * (spec.width / 2), p - side * (spec.width / 2)], n

    flat = row.get('flat')
    if flat:
        touched = [blocked_by(rt, blks, *body(t), spec=spec, height=float('-inf')) for t in ts]
        gap = None if node_gap_mm is None else int(math.ceil(node_gap_mm / (core.GetLength() / (k - 1.))))
        hit, passes, nodes = flat_crossings(touched, [flat_height_at(row, p, spec.height) for p in pts], [b['height'] for b in blks],
                                            node_gap=gap)
        passes = {blks[x]['name'] for x in passes}
        row = dict(row, passes=sorted(passes))
    else:
        hit = [blocked_by(rt, blks, *body(t), spec=spec) for t in ts]
    if all(h is None for h in hit):
        return [row]
    out = []

    def crossing(b, t_in, t_out):
        for _ in range(50):
            m = (t_in + t_out) / 2
            if any(abs(dist(b, q)) < b['half'] for q in body(m)[0]):
                t_in = m
            else:
                t_out = m
        return t_out

    def into(b, i, step):
        s0 = math.copysign(1., dist(b, pts[i]))
        j = i
        while 0 <= j + step < k and hit[j + step] is not None and blks[hit[j + step]] is b:
            if math.copysign(1., dist(b, pts[j + step])) != s0:
                a, c = ts[j], ts[j + step]
                for _ in range(50):
                    m = (a + c) / 2
                    if math.copysign(1., dist(b, core.PointAt(m))) == s0:
                        a = m
                    else:
                        c = m
                return a
            j += step
        return ts[j]

    for n_piece, (i0, i1) in enumerate(runs([h is None for h in hit])):
        ends, cuts, lim = list(row['ends']), [None, None], [ts[i0], ts[i1]]
        span = [ts[i0], ts[i1]]
        for side, (i, nb, step) in enumerate(((i0, i0 - 1, -1), (i1, i1 + 1, 1))):
            if 0 <= nb < k:
                b = blks[hit[nb]]
                t_wall = crossing(b, ts[nb], ts[i])
                lim[side] = t_wall
                span[side] = into(b, nb, step)
                s = math.copysign(1., dist(b, core.PointAt(t_wall)))
                wall = rt.Geometry.Plane(b['o'] + b['d'] * (s * b['half']), b['d'])
                cuts[side] = dict(rib=b['name'], origin=wall.ClosestPoint(core.PointAt(t_wall)), normal=-b['d'] * s)
                if flat and b['height'] != float('inf'):
                    cuts[side]['step_mm'] = flat_height_at(row, core.PointAt(t_wall), spec.height) - b['height']
                    cuts[side]['node'] = nb in nodes
                ends[side] = 'RIB'
        a, c = sorted(span)
        piece = core.Trim(a, c)
        need(piece is not None, row['rib'] + '：在规则筋处截断失败')
        exposed = core.GetLength(rt.Geometry.Interval(*sorted(lim)))
        name = '{}.r{}'.format(row['rib'], n_piece)
        if exposed < spec.min_length:
            out.append(dict(row, rib=name, status='DROPPED_TOO_SHORT', exposed_length_mm=exposed))
            continue
        out.append(dict(row, rib=name, core=piece, ends=ends, cuts=cuts, exposed_length_mm=exposed,
                        exposed_core=core.Trim(*sorted(lim))))
    return out



def frames(rt, face, core, kinds, spec, name):
    srf = face.UnderlyingSurface()
    k = sample_count(core.GetLength(), RIB_STEP)
    out, tight = [], 0.
    for i in range(k):
        ok, t = core.NormalizedLengthParameter(i / (k - 1.))
        need(ok, name + '：筋中心线采样失败')
        ok, u, v = srf.ClosestPoint(core.PointAt(t))
        p, tangent = srf.PointAt(u, v), core.TangentAt(t)
        n = normal_at(face, u, v)
        tangent = tangent - n * (tangent * n)
        need(tangent.Unitize(), name + '：筋中心线切向与面法向平行')
        b = rt.Geometry.Vector3d.CrossProduct(n, tangent)
        b.Unitize()
        kv = core.CurvatureAt(t)
        tight = max(tight, abs(kv * b))
        out.append((p, tangent, n, b))
    need(tight * spec.width / 2 < 1., name + '：曲线在面内拐弯半径 {:.2f} mm 小于筋宽的一半，筋两侧会自交'.format(1. / tight if tight else float('inf')))
    if kinds[0] == 'WALL':
        p, tangent, n, b = out[0]
        out.insert(0, (p - tangent * spec.embed, tangent, n, b))
    if kinds[1] == 'WALL':
        p, tangent, n, b = out[-1]
        out.append((p + tangent * spec.embed, tangent, n, b))
    return out


def sag_and_check(rt, part, face, fr, spec):
    srf = face.UnderlyingSurface()
    sag = 0.
    for p, t, n, b in fr:
        for s in (-.5, .5):
            q = p + b * (spec.width * s)
            ok, u, v = srf.ClosestPoint(q)
            sag = max(sag, (q - srf.PointAt(u, v)) * n)
    depth = spec.embed + max(0., sag)
    bad = busy = 0
    step = max(1, len(fr) // 19)
    for p, t, n, b in fr[::step]:
        for j in (-.45, 0., .45):
            q = p + b * (spec.width * j)
            bad += not inside(rt, part, q - n * (depth - spec.embed / 2))
            busy += inside(rt, part, q + n * (spec.height / 2))
    return sag, depth, bad, busy


def rib_solid(rt, fr, depth, spec, name):
    h, w2 = spec.height, spec.width / 2
    corners = dict(lb=[p - b * w2 - n * depth for p, t, n, b in fr], rb=[p + b * w2 - n * depth for p, t, n, b in fr],
                   rt_=[p + b * w2 + n * h for p, t, n, b in fr], lt=[p - b * w2 + n * h for p, t, n, b in fr])
    edges = {}
    for key, pts in corners.items():
        c = rt.Geometry.Curve.CreateInterpolatedCurve(pts, 3, rt.Geometry.CurveKnotStyle.Uniform)
        need(c is not None and c.IsValid, name + '：筋棱线插值失败')
        need(rt.Geometry.Intersect.Intersection.CurveSelf(c, CAD_TOL).Count == 0,
             name + '：筋棱线自交（曲线拐弯太急，或曲面曲率半径小于筋高）')
        edges[key] = c
    faces = []
    for a, b in (('lb', 'lt'), ('rb', 'rt_'), ('lb', 'rb'), ('lt', 'rt_')):
        s = rt.Geometry.NurbsSurface.CreateRuledSurface(edges[a], edges[b])
        need(s is not None and s.IsValid, name + '：筋侧壁直纹面构造失败')
        faces.append(rt.Geometry.Brep.CreateFromSurface(s))
    for i in (0, -1):
        quad = [corners['lb'][i], corners['rb'][i], corners['rt_'][i], corners['lt'][i], corners['lb'][i]]
        cap = rt.Geometry.Brep.CreatePlanarBreps(rt.Geometry.PolylineCurve(quad), CAD_TOL)
        need(cap is not None and len(cap) == 1, name + '：筋端面构造失败')
        faces.append(cap[0])
    joined = rt.Geometry.Brep.JoinBreps(faces, CAD_TOL)
    need(joined is not None and len(joined) == 1 and joined[0].IsSolid and joined[0].IsValid, name + '：筋各面没有拼成封闭实体')
    solid = joined[0]
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    worst = 0.
    for key_l, key_r in (('lb', 'rb'), ('lt', 'rt_')):
        dl, dr = edges[key_l].Domain, edges[key_r].Domain
        for i in range(len(fr) - 1):
            f = (i + .5) / (len(fr) - 1.)
            worst = max(worst, abs(edges[key_l].PointAt(dl.ParameterAt(f)).DistanceTo(edges[key_r].PointAt(dr.ParameterAt(f))) - spec.width))
    return solid, worst


def cut_at_wall(rt, solid, cut, name, reach=None):
    plane = rt.Geometry.Plane(cut['origin'], cut['normal'])
    size = reach if reach is not None else solid.GetBoundingBox(True).Diagonal.Length + 10.
    cutter = rt.Geometry.Brep.CreateFromSurface(rt.Geometry.PlaneSurface(plane, rt.Geometry.Interval(-size, size),
                                                                         rt.Geometry.Interval(-size, size)))
    pieces = solid.Trim(cutter, CAD_TOL)
    need(pieces is not None and len(pieces) == 1, name + '：在规则筋侧壁处裁切失败（得到 {} 块）'.format(0 if pieces is None else len(pieces)))
    capped = pieces[0].CapPlanarHoles(CAD_TOL)
    need(capped is not None and capped.IsSolid and capped.IsValid, name + '：裁切后封口失败')
    if capped.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        capped.Flip()
    return capped


def surface_ribs(rt, part, face_index, curves, spec, blks=(), tag='S', plate=False, node_gap_mm=None):
    face = part.Faces[face_index]
    need(not part_ribs_curved.is_planar(face), '平面请使用平面局部筋')
    rows = []
    for k, curve in enumerate(curves):
        label = '{}{}'.format(tag, k + 1)
        found = (plate_rows(rt, part, face, curve, label, spec, flat=plate == 'flat') if plate
                 else piece_rows(rt, part, face, curve, label, spec))
        rows += found or [dict(rib=label, ends=[], status='OFF_FACE')]
    if blks:
        rows = [p for r in rows for p in (split_at_ribs(rt, face, r, blks, spec, node_gap_mm) if r['status'] == 'OK' else [r])]
    for r in rows:
        if r['status'] != 'OK':
            continue
        seat(rt, part, face, r, spec)
        if r['seat']['seat_points_outside_material']:
            r['status'] = 'REJECTED_OVERHANG'
            continue
        r.setdefault('exposed_core', r['core'])
    return rows


def seat(rt, part, face, row, spec):
    if row.get('plate'):
        curve = row['core']
        for end, kd in zip((rt.Geometry.CurveEnd.Start, rt.Geometry.CurveEnd.End), row['ends']):
            if kd == 'WALL':
                curve = curve.Extend(end, spec.embed, rt.Geometry.CurveExtensionStyle.Line)
                need(curve is not None, row['rib'] + '：筋端伸入墙体失败')
        row.update(curve=curve, face=face, frames=None)
        part_ribs_curved.seat(rt, part, face, row, spec)
        seated = row['seat']
        row['depth_mm'] = row['depth']
        row['seat'] = dict(seat_points_outside_material=seated['seat_points_outside_material'],
                           body_points_inside_existing=seated['body_points_inside_existing'])
        row['spec'] = spec
        return row
    row['frames'] = frames(rt, face, row['core'], row['ends'], spec, row['rib'])
    row['sag_mm'], row['depth_mm'], bad, busy = sag_and_check(rt, part, face, row['frames'], spec)
    row['seat'] = dict(seat_points_outside_material=bad, body_points_inside_existing=busy)
    row['spec'] = spec
    return row


def flat_solid(rt, row, spec):
    f, curve, plane, d = row['flat'], row['curve'], row['plane'], row['D']
    o, up = f['origin'], f['up']
    level = f['s_max'] + spec.height
    bottom = part_ribs_curved.offset(rt, curve, plane, -row['depth'], up)
    ends = [bottom.PointAtStart, bottom.PointAtEnd]
    tops = [p + up * (level - (p - o) * up) for p in ends]
    joined = rt.Geometry.Curve.JoinCurves([bottom, rt.Geometry.LineCurve(ends[1], tops[1]), rt.Geometry.LineCurve(tops[1], tops[0]),
                                           rt.Geometry.LineCurve(tops[0], ends[0])], 2 * CAD_TOL)
    need(joined is not None and len(joined) == 1 and joined[0].IsClosed, row['rib'] + '：平顶筋截面轮廓不闭合')
    loop = joined[0]
    need(rt.Geometry.Intersect.Intersection.CurveSelf(loop, CAD_TOL).Count == 0,
         row['rib'] + '：平顶筋截面轮廓自交（筋根伸进墙的部分高过了平顶）')
    planar = rt.Geometry.Brep.CreatePlanarBreps([loop], CAD_TOL)
    need(planar is not None and len(planar) == 1 and planar[0].Faces.Count == 1, row['rib'] + '：平顶筋截面平面构造失败')
    profile = planar[0]
    profile.Translate(d * (-spec.width / 2))
    c = profile.GetBoundingBox(True).Center
    solid = profile.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(c, c + d * spec.width), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, row['rib'] + '：平顶筋实体拉伸失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    core = row.get('exposed_core') or row['core']
    hs = flat_heights([(core.PointAtNormalizedLength(i / 100.) - o) * up for i in range(101)], f['s_max'], spec.height)
    row['flat_height_mm'] = [min(hs), max(hs)]
    return solid


def solid_of(rt, row):
    if row.get('plate'):
        solid = (flat_solid(rt, row, row['spec']) if row.get('flat')
                 else part_ribs_curved.rib_solid(rt, row['face'], row, row['spec']))
        row['width_error_between_samples_mm'] = 0.
        for cut in row['cuts']:
            if cut:
                solid = cut_at_wall(rt, solid, cut, row['rib'])
        row['solid'], row['samples'] = solid, 0
        return solid
    solid, row['width_error_between_samples_mm'] = rib_solid(rt, row['frames'], row['depth_mm'], row['spec'], row['rib'])
    for cut in row['cuts']:
        if cut:
            solid = cut_at_wall(rt, solid, cut, row['rib'])
    row['solid'] = solid
    row['samples'] = len(row['frames'])
    return solid


def top_probes(rt, part, result, face, kept, spec, others=None):
    srf, bad = face.UnderlyingSurface(), []
    for r in kept:
        h = r['spec'].height if 'spec' in r else spec.height
        for q in (.25, .5, .75):
            p = r['exposed_core'].PointAtNormalizedLength(q)
            ok, u, v = srf.ClosestPoint(p)
            n = part_ribs_curved.in_plane_up(face, r['D'], p)[0] if r.get('plate') else normal_at(face, u, v)
            t = h
            if r.get('flat'):
                f = r['flat']
                n, t = f['up'], f['s_max'] + h - (p - f['origin']) * f['up']
            above = p + n * (t + .25)
            if not inside(rt, result, p + n * (t - .25)) or (inside(rt, result, above) and not inside(rt, part, above) and
                                                              not part_ribs.other_rib(rt, above, [x for x in (others or ()) if x is not r.get('solid')], -1)):
                bad.append(dict(rib=r['rib'], q=q))
    return dict(checked=3 * len(kept), failures=bad)


def curve_ribs_crossing(rt, kept, spec):
    pairs = curve_rib_pairs(rt, kept, spec)
    return pairs[0] if pairs else None


def curve_rib_pairs(rt, kept, spec):
    out = []
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            if a['rib'].split('.')[0] == b['rib'].split('.')[0]:
                continue
            ok, pa, pb = a['core'].ClosestPoints(b['core'])
            if ok and pa.DistanceTo(pb) < spec.width:
                out.append((a['rib'], b['rib']))
    return out


def usable(rt, breps):
    if breps is None or len(breps) != 1:
        return None
    b = breps[0]
    if not (b.IsValid and b.IsSolid) or rt.Geometry.VolumeMassProperties.Compute(b, True, False, False, False) is None:
        return None
    return b


def pockets_fillable(volumes, limit):
    return limit is not None and len(volumes) > 0 and all(v <= limit for v in volumes)


def fill_pockets(rt, breps, limit, filled):
    if breps is None or limit is None or len(breps) < 2:
        return None
    inward = rt.Geometry.BrepSolidOrientation.Inward
    voids = [b for b in breps if b.IsSolid and b.SolidOrientation == inward]
    outer = [b for b in breps if not (b.IsSolid and b.SolidOrientation == inward)]
    if len(outer) != 1:
        return None
    rows = []
    for b in voids:
        props = rt.Geometry.VolumeMassProperties.Compute(b, True, False, False, False)
        if props is None:
            return None
        c = b.GetBoundingBox(True).Center
        rows.append(dict(volume_mm3=abs(props.Volume), at=[round(c.X, 2), round(c.Y, 2), round(c.Z, 2)]))
    if not pockets_fillable([r['volume_mm3'] for r in rows], limit):
        return None
    out = usable(rt, outer)
    if out is not None:
        filled.extend(rows)
    return out


def united(rt, part, base, regular, curve_ribs, fill_mm3=None, filled=None):
    filled = [] if filled is None else filled
    first = rt.Geometry.Brep.CreateBooleanUnion([base] + list(curve_ribs), CAD_TOL)
    out = usable(rt, first)
    if out is not None:
        return out, 'BUILD_THEN_CURVE_RIBS'
    out = fill_pockets(rt, first, fill_mm3, filled)
    if out is not None:
        return out, 'BUILD_THEN_CURVE_RIBS (FILLED)'
    if regular:
        every = rt.Geometry.Brep.CreateBooleanUnion([part] + list(regular) + list(curve_ribs), CAD_TOL)
        out = usable(rt, every)
        if out is not None:
            return out, 'ALL_AT_ONCE'
        out = fill_pockets(rt, every, fill_mm3, filled)
        if out is not None:
            return out, 'ALL_AT_ONCE (FILLED)'
    cur, swapped = base, []
    for k, s in enumerate(curve_ribs):
        out = usable(rt, rt.Geometry.Brep.CreateBooleanUnion([cur, s], CAD_TOL))
        if out is None:
            out = usable(rt, rt.Geometry.Brep.CreateBooleanUnion([s, cur], CAD_TOL))
            swapped.append(k)
        if out is None:
            break
        cur = out
    else:
        return cur, 'ONE_BY_ONE' + (' (swapped: {})'.format(','.join(str(k) for k in swapped)) if swapped else '')
    part_ribs_curved.single_solid(rt, first, '曲面曲线筋布尔并集')
    raise part_ribs.RibError('曲面曲线筋布尔并集结果无效（Rhino 返回的实体不合法）：曲线筋顶面与规则筋顶面几乎是同一张曲面'
                             '（例如圆柱面上的环筋），无法可靠合并；请打开“仅局部筋”，或改变规则筋方向')


def clip_to_common_top(rt, face, kept, only=None):
    if any(r.get('plate') for r in kept):
        return False
    below = max(r['depth_mm'] for r in kept) + 1.
    slabs = {}
    for r in kept:
        if only is not None and r['rib'] not in only:
            continue
        h = r['spec'].height
        if h not in slabs:
            slabs[h] = part_ribs_curved.common_top_slab(rt, face, h, below)
        tall, _ = rib_solid(rt, r['frames'], r['depth_mm'], replace(r['spec'], height=h + 2.), r['rib'])
        for cut in r['cuts']:
            if cut:
                tall = cut_at_wall(rt, tall, cut, r['rib'])
        out = rt.Geometry.Brep.CreateBooleanIntersection(tall, slabs[h], CAD_TOL)
        need(out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid,
             '{}：筋顶裁到公共曲面失败（得到 {} 块）'.format(r['rib'], 0 if out is None else len(out)))
        if out[0].SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
            out[0].Flip()
        r['solid'], r['common_top'] = out[0], True
    return True


def build_surface_paths(rt, part, face_index, curves, spec, regular=True, keepout=(), plate=False, prebuilt=None):
    need(isinstance(part, rt.Geometry.Brep) and part.IsValid and part.IsSolid, '零件必须是有效的封闭实体')
    need(0 <= face_index < part.Faces.Count, '面编号超出范围')
    need(not part_ribs_curved.is_planar(part.Faces[face_index]), '平面请使用平面局部筋')
    curves = [c for c in (curves or []) if c is not None]
    need(curves, '曲面曲线筋：没有曲线')
    need(not spec.double_sided, '双面加筋目前只支持平面')
    if prebuilt is not None:
        base, report, solids = prebuilt
        need(report.get('route') == 'CURVED_SECTION_PLANE' and len(report['ribs']) == len(solids),
             '曲面曲线筋：已有的布筋结果与筋实体数不一致')
    elif regular:
        base, report, solids = part_ribs_curved.build_any(rt, part, face_index, spec, keepout)
    else:
        base, report, solids = part, None, []
    own = part_ribs.rib_spec(spec, False)
    face = part.Faces[face_index]

    def curve_ribs(through, node_gap_mm=None):
        rows = surface_ribs(rt, part, face_index, curves, own, blockers(rt, report, solids, spec, through), plate=plate,
                            node_gap_mm=node_gap_mm)
        kept = [r for r in rows if r['status'] == 'OK']
        need(kept, '曲面曲线筋：没有可生成的筋段（全部过短、悬空或不在面上）')
        first = part_ribs.rib_count(report) + 1
        for i, r in enumerate(kept):
            r['no'] = first + i
            mine = part_ribs.rib_spec(spec, False, r['no'])
            if (mine.width, mine.height) != (own.width, own.height):
                seat(rt, part, face, r, mine)
                r['resized'] = True
                need(not r['seat']['seat_points_outside_material'], '第 {} 根筋（{}）改为筋厚 {:g}、筋高 {:g} 后悬空于孔或边缘之外，请减小筋厚'.format(
                    r['no'], r['rib'], mine.width, mine.height))
        last = kept[-1]['no']
        kept, gone = part_ribs.drop_removed(kept, spec, '曲面曲线筋')
        for r in kept:
            solid_of(rt, r)
        rows_last[:] = [last, gone]
        crossed[:] = curve_rib_pairs(rt, kept, spec)
        if crossed and not plate:
            need(clip_to_common_top(rt, face, kept, only={n for pair in crossed for n in pair}), '曲面曲线筋相交：筋顶裁到公共曲面失败')
        return rows, kept

    crossed = []

    rows_last = [None, []]
    rows, kept = curve_ribs(True)
    vol = lambda b: part_ribs.volume(rt, b)
    v_base = vol(base)
    lower = [b['name'] for b in blockers(rt, report, solids, spec) if own.height > b['height'] + part_ribs.TALLER]
    lower += sorted({n for r in rows for n in r.get('passes', ()) if n not in lower})
    through_fallback, failed = None, None
    fill, filled = (spec.width ** 3 if plate == 'flat' else None), []
    try:
        result, grouping = united(rt, part, base, solids, [r['solid'] for r in kept], fill, filled)
    except part_ribs.RibError as exc:
        failed = exc
    if failed is not None and crossed:
        a, b = crossed[0]
        raise part_ribs.RibError('曲面曲线筋 {} 与 {} 相交处无法可靠合并（{}）；请让曲线换个位置相交或不相交'.format(
            a, b, '平板筋' if plate else '筋顶已裁到公共曲面'))
    if failed is not None and regular:
        try:
            if clip_to_common_top(rt, face, kept):
                result, grouping = united(rt, part, base, solids, [r['solid'] for r in kept])
                grouping, failed = grouping + ' (COMMON_TOP)', None
        except part_ribs.RibError:
            pass
    if failed is not None and plate == 'flat' and lower:
        try:
            rows, kept = curve_ribs(True, node_gap_mm=spec.width)
            del filled[:]
            result, grouping = united(rt, part, base, solids, [r['solid'] for r in kept], fill, filled)
            through_fallback, failed = 'NODES: ' + str(failed), None
        except part_ribs.RibError:
            pass
    if failed is not None:
        if not lower:
            raise failed
        through_fallback = str(failed)
        rows, kept = curve_ribs(False)
        del filled[:]
        try:
            result, grouping = united(rt, part, base, solids, [r['solid'] for r in kept])
        except part_ribs.RibError:
            raise part_ribs.RibError('曲面曲线筋比 {} 根规则筋高，在这些矮筋与其他筋的交叉点附近无法可靠合并（跨过矮筋、在矮筋处截断都失败）；'
                                     '请让曲线避开网格交叉点，或让曲线筋与规则筋等高'.format(len(lower)))
    actual = vol(result)
    v_filled = sum(f['volume_mm3'] for f in filled)
    expected, note = part_ribs_curved.checked_volume(rt, base, v_base, actual - v_filled, kept, vol, same_family=True)
    expected += v_filled
    paths = dict(curves=len(curves), faces=[face_index], height_mm=spec.height, ribs_built=len(kept), route='SURFACE', plate=bool(plate),
                 flat_top=plate == 'flat',
                 curve_crossings=[list(p) for p in crossed], common_top=any(r.get('common_top') for r in kept),
                 max_tilt_deg=max(r.get('max_tilt_deg', 0.) for r in kept),
                 last_no=rows_last[0], removed=[dict(no=r['no'], rib=r['rib']) for r in rows_last[1]],
                 segments_total=sum(1 for r in rows if r['status'] != 'OFF_FACE'),
                 off_face=[r['rib'] for r in rows if r['status'] == 'OFF_FACE'],
                 dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
                 rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'],
                 ends=dict((k, sum(r['ends'].count(k) for r in kept)) for k in ('WALL', 'OPEN', 'FREE', 'RIB')),
                 wall_ends_fitted=0, wall_ends_square_fallback=sum(r['ends'].count('WALL') for r in kept),
                 base_volume_mm3=v_base, result_volume_mm3=actual, expected_volume_mm3=expected, volume_check=note,
                 volume_relative_error=abs(actual - expected) / actual,
                 top_probes=top_probes(rt, part, result, face, kept, spec, list(solids) + [r['solid'] for r in kept]),
                 resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height) for r in kept if r.get('resized')],
                 width_error_between_samples_mm=max(r['width_error_between_samples_mm'] for r in kept),
                 max_sag_mm=max(r['sag_mm'] for r in kept), union_grouping=grouping,
                 lower_regular_ribs=lower, through_fallback=through_fallback, filled_pockets=list(filled),
                 ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height,
                            ends=r['ends'], exposed_length_mm=r['exposed_length_mm'], samples=r['samples'],
                            depth_mm=r['depth_mm'], sag_mm=r['sag_mm'], cut_at=[c and c['rib'] for c in r['cuts']],
                            plate=bool(r.get('plate')), max_tilt_deg=r.get('max_tilt_deg', 0.),
                            flat_height_mm=r.get('flat_height_mm'), passes=r.get('passes'),
                            steps_mm=[c['step_mm'] for c in r['cuts'] if c and 'step_mm' in c],
                            node_cuts=sum(1 for c in r['cuts'] if c and c.get('node')),
                            flat_top=(dict(origin=list(r['flat']['origin']), up=list(r['flat']['up']),
                                           level_mm=r['flat']['s_max'] + r['spec'].height) if r.get('flat') else None),
                            plane_normal=[r['D'].X, r['D'].Y, r['D'].Z] if r.get('plate') else None,
                            start=[r['exposed_core'].PointAtStart.X, r['exposed_core'].PointAtStart.Y, r['exposed_core'].PointAtStart.Z],
                            end=[r['exposed_core'].PointAtEnd.X, r['exposed_core'].PointAtEnd.Y, r['exposed_core'].PointAtEnd.Z],
                            core_points=part_ribs.centre_points(r['exposed_core']))
                       for r in kept])
    common = dict(result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
                  naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked))
    if report is None:
        report = dict(route='PATHS', face_index=face_index, spec=spec.__dict__, part_volume_mm3=vol(part), ribs_built=0, crossings=0,
                      ends=dict(WALL=0, OPEN=0), dropped=[], rejected=[], volume_relative_error=0.)
    else:
        report = dict(report, route=report['route'] + '+PATHS')
    report.update(common, paths=paths, result_volume_mm3=actual,
                  volume_relative_error=max(report['volume_relative_error'], paths['volume_relative_error']))
    part_ribs.probes_hold(paths['top_probes'], '曲线筋')
    return result, report, list(solids) + [r['solid'] for r in kept]
