import math

from experiments.part_ribs import CAD_TOL, RibError, need, inside

NEAR, FAR = .3, .55   # x r along the corner bisector: inside the fillet / beyond it
CHAMFER_NEAR, CHAMFER_FAR = .5, .9   # the same for a chamfer (crossing at 0.707 r)
KINDS = {'fillet': ('圆角', 'R'), 'chamfer': ('倒角', 'C')}  # name, size prefix
TRY_SMALLER = (.9, .75, .5, .25)  # fractions of r tried after a failure, to suggest a radius that works


def check_radius(r):
    need(isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r >= 0, '筋根圆角半径 / 倒角尺寸须为 ≥ 0 的有限数值')
    return float(r)


def check_kind(kind):
    need(kind in KINDS, '筋根处理方式须为 fillet（圆角）或 chamfer（倒角），收到 {!r}'.format(kind))
    return kind


def size_label(kind, r):
    return '{}{:g}'.format(KINDS[kind][1], r)


def corner_offsets(r, kind='fillet'):
    """Distances along the corner bisector (from the old corner line) that must be material / empty."""
    near, far = (NEAR, FAR) if check_kind(kind) == 'fillet' else (CHAMFER_NEAR, CHAMFER_FAR)
    return near * r, far * r


def straight_estimate(r, length, kind='fillet'):
    """Volume a right-angled straight root edge of this length gains."""
    return ((1 - math.pi / 4) if check_kind(kind) == 'fillet' else .5) * r * r * length


# ---------------- Rhino part (rt = Rhino module) ----------------

def face_centre(rt, f):
    amp = rt.Geometry.AreaMassProperties.Compute(f.DuplicateFace(False))
    ok, u, v = f.ClosestPoint(amp.Centroid if amp is not None else f.PointAt(f.Domain(0).Mid, f.Domain(1).Mid))
    return f.PointAt(u, v), f.NormalAt(u, v)


def base_tests(rt, part, face_index, report):
    """Predicates telling whether a point / normal lies on a ribbed face: the planes of a planar build (each side
    of a double-sided one) or the chosen curved face's surface."""
    route = report['route'].split('+')[0]
    if route.startswith('PLANAR'):
        sides = report['sides'] if route == 'PLANAR_DOUBLE' else [report]
        planes = [rt.Geometry.Plane(rt.Geometry.Point3d(*s['frame_origin']), rt.Geometry.Vector3d(*s['normal'])) for s in sides]
        return [lambda p, n, pl=pl: abs(pl.DistanceTo(p)) < 1e-6 and n * pl.ZAxis > 1 - 1e-9 for pl in planes]
    if route == 'PATHS':  # local ribs only, on the chosen face
        face = part.Faces[face_index]
    else:
        face = part.Faces[report['face_index']]
    srf = face.UnderlyingSurface()

    def on_curved(p, n):
        ok, u, v = srf.ClosestPoint(p)
        return ok and p.DistanceTo(srf.PointAt(u, v)) < 1e-6 and n * face.NormalAt(u, v) > 1 - 1e-6
    return [on_curved]


def root_edges(rt, part, face_index, result, report):
    """Indices of the root edges of result: between a face on the ribbed face(s) and a face not on the part."""
    tests = base_tests(rt, part, face_index, report)
    on_base, new = [], []
    for f in result.Faces:
        p, n = face_centre(rt, f)
        on_base.append(any(t(p, n) for t in tests))
        new.append(p.DistanceTo(part.ClosestPoint(p)) > 1e-6)
    out = []
    for e in result.Edges:
        fs = list(e.AdjacentFaces())
        if len(fs) == 2 and ((on_base[fs[0]] and new[fs[1]]) or (on_base[fs[1]] and new[fs[0]])):
            out.append(e.EdgeIndex)
    return out


def fillet_edges(rt, brep, edges, r, kind='fillet'):
    blend = rt.Geometry.BlendType.Fillet if kind == 'fillet' else rt.Geometry.BlendType.Chamfer
    out = rt.Geometry.Brep.CreateFilletEdges(brep, edges, [r] * len(edges), [r] * len(edges), blend,
                                            rt.Geometry.RailType.RollingBall, CAD_TOL)
    if out is None or len(out) != 1 or not (out[0].IsValid and out[0].IsSolid):
        return None
    if out[0].SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        out[0].Flip()
    return out[0]


def probe_positions(length, r):
    """Arc lengths along a root edge where the fillet is probed: 1/4, 1/2, 3/4 of it, only those at least 2 r from
    both ends (near an end the fillet blends into a crossing rib's or a wall's); none on an edge shorter than 4 r
    except its middle when it is at least 2 r long."""
    out = [length * q for q in (.25, .5, .75) if min(length * q, length * (1 - q)) >= 2 * r]
    if not out and length >= 2 * r:
        out = [length / 2]
    return out


def bisector_probes(rt, result, edges, r, kind='fillet'):
    """(point that must be material, point that must be empty) on the corner bisector between the two faces' normals,
    at probe_positions."""
    near, far = corner_offsets(r, kind)
    rows = []
    for k in edges:
        e = result.Edges[k]
        f0, f1 = [result.Faces[i] for i in e.AdjacentFaces()]
        for s_mm in probe_positions(e.GetLength(), r):
            ok, t = e.LengthParameter(s_mm)
            if not ok:
                continue
            p = e.PointAt(t)
            n0 = f0.NormalAt(*f0.ClosestPoint(p)[1:])
            n1 = f1.NormalAt(*f1.ClosestPoint(p)[1:])
            d = n0 + n1
            if not d.Unitize():
                continue
            rows.append((p + d * near, p + d * far))
    return rows


def fillet(rt, part, face_index, result, report, r, kind='fillet'):
    """(filleted / chamfered solid, report). r = 0 returns the result unchanged."""
    r, kind = check_radius(r), check_kind(kind)
    if r == 0:
        return result, None
    name = KINDS[kind][0]
    found = root_edges(rt, part, face_index, result, report)
    need(found, '筋根{}：没有找到筋根边'.format(name))
    short = [k for k in found if result.Edges[k].GetLength() < r]
    edges = found
    out = fillet_edges(rt, result, edges, r, kind)
    if out is None and short and len(short) < len(found):
        edges = [k for k in found if k not in short]
        out = fillet_edges(rt, result, edges, r, kind)
    if out is None:
        works = next((round(r * f, 3) for f in TRY_SMALLER if fillet_edges(rt, result, found, r * f, kind) is not None), None)
        raise RibError('筋根{0} {1} mm 生成失败（Rhino {0}在某些筋端或拐角处无法生成）{2}'.format(
            name, size_label(kind, r), '；{} mm 可以生成'.format(size_label(kind, works)) if works else '；更小的尺寸也不行'))
    short = [k for k in found if k not in edges]
    probes = bisector_probes(rt, result, edges, r, kind)
    from experiments.part_ribs import volume
    v0, v1 = volume(rt, result), volume(rt, out)
    filled = sum(1 for a, b in probes if inside(rt, out, a))
    empty = sum(1 for a, b in probes if not inside(rt, out, b))
    report_row = dict(kind=kind, radius_mm=r, root_edges=len(edges), root_length_mm=sum(result.Edges[k].GetLength() for k in edges),
                      volume_before_mm3=v0, volume_after_mm3=v1, added_mm3=v1 - v0,
                      added_straight_estimate_mm3=straight_estimate(r, sum(result.Edges[k].GetLength() for k in edges), kind),
                      probes=len(probes), probes_filled=filled, probes_empty_beyond=empty,
                      short_edges_left_sharp=[dict(length_mm=result.Edges[k].GetLength(),
                                                   at=[round(v, 3) for v in (lambda p: (p.X, p.Y, p.Z))(result.Edges[k].PointAt(result.Edges[k].Domain.Mid))])
                                              for k in short],
                      result_is_solid=bool(out.IsSolid), result_valid=bool(out.IsValid),
                      naked_edges=sum(1 for e in out.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked))
    need(v1 > v0, '筋根{}后体积没有增加'.format(name))
    return out, report_row
