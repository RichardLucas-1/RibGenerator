"""Local densification of a planar rib layout inside user regions (closed curves on the face).

Inside each region every gap between neighbouring rib lines of a family is divided into `factor`
equal parts: extra rib lines at a + k (b - a) / factor, k = 1 .. factor - 1 (beyond the outermost
line, steps of the family spacing / factor). So the extra ribs stay parallel to and evenly spaced
with the regular ribs. An extra line runs where it lies inside a region; each such stretch is then
extended to the nearest regular rib line of the other family beyond it (when the layout has one),
so the extra rib ends on a regular rib and joins it instead of stopping free in a pocket.

On a planar face the extra ribs are built as local ribs (part_ribs_paths.add_local) on top of the regular
result: clipped to the face, into walls, clearance at holes and free edges, the same width and height,
one more Boolean union with a volume check.

On a curved face (section-plane route, part_ribs_curved) "rib lines" are arc-length positions on the family's spine.
The extra positions divide each gap between neighbouring spine positions the same way (on a closed spine, e.g. hoops
of a cylinder, the gap across the seam too); each gives one more section-plane rib (plane through the spine point,
normal = spine tangent), cut from the trimmed face with the regular route's end treatment. A region curve must be
planar: it marks the part of the face seen through it along its plane normal (draw it in the Top view over a dome).
Each section piece keeps its stretches inside a region, extended to the nearest regular rib of the other family
beyond (else to the piece end), and is built as a section-plane solid exactly like the regular ribs. Where it ends on
a regular rib the solid is cut at that rib's wall plane and capped (part_ribs_surface_paths.cut_at_wall): its end face
lies on the wall, so no rib top is nearly coincident with the regular rib's top (Rhino's union fails there). Then it is
united with the regular result (one Boolean, volume checked independently).
"""
from dataclasses import replace
import math

from experiments import part_ribs, part_ribs_curved, part_ribs_paths, part_ribs_surface_paths
from experiments.part_ribs import CAD_TOL, RibError, need

FAMILIES = {0: ('A', 'B'), 1: ('A',), 2: ('B',)}


def extra_positions(lines, factor, spacing, lo, hi):
    """Extra line positions (sorted) dividing each gap of the sorted regular `lines` into `factor`
    parts, and beyond the outermost lines steps of spacing / factor, all strictly inside (lo, hi)."""
    need(isinstance(factor, int) and not isinstance(factor, bool) and factor >= 2, '加密倍数须为 ≥ 2 的整数')
    lines = sorted(lines)
    out = []
    for a, b in zip(lines, lines[1:]):
        out += [a + (b - a) * k / factor for k in range(1, factor)]
    step = spacing / factor
    if lines:
        k = 1
        while lines[0] - k * step > lo:
            out.append(lines[0] - k * step)
            k += 1
        k = 1
        while lines[-1] + k * step < hi:
            out.append(lines[-1] + k * step)
            k += 1
    return sorted(v for v in out if lo < v < hi)


def min_gap(lines, extra):
    """Smallest distance between neighbouring lines of the regular and extra positions together."""
    allv = sorted(list(lines) + list(extra))
    return min((b - a for a, b in zip(allv, allv[1:])), default=float('inf'))


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def extra_positions_closed(lines, factor, length):
    """Extra positions dividing each gap of the regular positions on a closed spine of `length` (the gap across the
    seam too) into `factor` parts; positions relative to the same origin as `lines`, not reduced modulo length."""
    need(isinstance(factor, int) and not isinstance(factor, bool) and factor >= 2, '加密倍数须为 ≥ 2 的整数')
    lines = sorted(lines)
    if not lines:
        return []
    ring = lines + [lines[0] + length]
    return [a + (b - a) * k / factor for a, b in zip(ring, ring[1:]) for k in range(1, factor)]


def extend_to_cross(interval, cross, lo, hi):
    """The stretch (a, b) extended to the nearest cross-family line at or beyond each end; to just past
    the face extent (lo, hi) when there is none on that side (the face boundary then ends the rib)."""
    a, b = interval
    below = [c for c in cross if c <= a + 1e-9]
    above = [c for c in cross if c >= b - 1e-9]
    return (max(below) if below else lo - 1., min(above) if above else hi + 1.)


# ---------------- Rhino part (rt = Rhino module) ----------------

def layout(rt, part, face_index, spec, report):
    """(face, frame, lines) of the regular planar build: the face (or merged region), its frame at the
    angle actually used and the rib line positions {'A': [...], 'B': [...]} in that frame."""
    side = report['sides'][0] if report['route'].startswith('PLANAR_DOUBLE') else report
    need(report['route'].startswith('PLANAR'), '分区域加密目前只支持平面')
    face = part_ribs_curved.rib_face(rt, part, face_index, spec)[0]
    angle = report['angle_auto']['used_deg'] if report.get('angle_auto') else spec.angle
    face, frame = part_ribs.face_frame(rt, part, face, angle)
    origin = rt.Geometry.Point3d(*side['frame_origin'])
    need(origin.DistanceTo(frame.Origin) < 1e-6, '分区域加密：重建的面坐标系与布筋时不一致')
    return face, frame, dict(A=list(side['lines']['A']), B=list(side['lines']['B']))


def region_curves(rt, curves, frame):
    """Closed region curves projected onto the face plane."""
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    out = []
    for k, c in enumerate(curves):
        name = '第 {} 个加密区域'.format(k + 1)
        need(isinstance(c, rt.Geometry.Curve), name + '：不是曲线')
        p = rt.Geometry.Curve.ProjectToPlane(c, plane)
        need(p is not None and p.IsValid, name + '：投影到面上失败')
        need(p.IsClosed, name + '：必须是闭合曲线（区域边界）')
        need(rt.Geometry.Intersect.Intersection.CurveSelf(p, CAD_TOL).Count == 0, name + '：曲线自交')
        amp = rt.Geometry.AreaMassProperties.Compute(p)
        need(amp is not None and amp.Area > CAD_TOL, name + '：面积为 0')
        out.append(p)
    return out


def inside_stretches(rt, plane, regions, origin, along, reach):
    """Along-coordinates (from origin) of the stretches of the line origin + t along that lie inside any region."""
    line = rt.Geometry.LineCurve(origin - along * reach, origin + along * reach)
    out = []
    for c in regions:
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(line, c, CAD_TOL, CAD_TOL)
        ts = sorted(set(round((hits[i].PointA - origin) * along, 9) for i in range(hits.Count if hits is not None else 0)))
        for a, b in zip(ts, ts[1:]):
            mid = origin + along * ((a + b) / 2)
            if c.Contains(mid, plane, CAD_TOL) == rt.Geometry.PointContainment.Inside:
                out.append((a, b))
    return merge(out)


def cross_sizes(report, fam):
    """{line position: (half width, height)} of the regular ribs on each line of family fam (planar report, first side):
    the widest and lowest rib on the line."""
    side = report['sides'][0] if report['route'].startswith('PLANAR_DOUBLE') else report
    out = {}
    for r in side['ribs']:
        line = r.get('line')
        if not line or line[0] != fam:
            continue
        w, h = out.get(round(line[1], 9), (0., float('inf')))
        out[round(line[1], 9)] = (max(w, r['width_mm'] / 2), min(h, r['height_mm']))
    return out


def through_taller(interval, sizes, height):
    """The stretch (a, b), each end that stops on a cross rib line moved on to that rib's far side when the extra rib is
    taller than it (part_ribs.TALLER): the extra rib then runs across the lower rib as two crossing ribs do, instead of
    stopping at its centre plane with its upper part."""
    a, b = interval
    lo, hi = sizes.get(round(a, 9)), sizes.get(round(b, 9))
    if lo and height > lo[1] + part_ribs.TALLER:
        a -= lo[0]
    if hi and height > hi[1] + part_ribs.TALLER:
        b += hi[0]
    return a, b


def densify_curves(rt, part, face_index, spec, report, regions, factor, families=0):
    """(line curves of the extra ribs, labels, report row, per curve: a rib of the second family) for a regular planar
    build. Each family's extra ribs have that family's size (RibSpec.size)."""
    need(families in FAMILIES, '加密方向须为 0（两个方向）/ 1（第一方向）/ 2（第二方向）')
    face, frame, lines = layout(rt, part, face_index, spec, report)
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    regs = region_curves(rt, regions, frame)
    x0, x1, y0, y1 = part_ribs.local_extent(rt, face, frame)
    reach = 2 * (x1 - x0 + y1 - y0) + 10.
    curves, labels, fams, seconds = [], [], {}, []
    for fam in FAMILIES[families]:
        second = fam == 'B'
        if second and not spec.grid:
            continue
        base = lines[fam]
        lo, hi = (x0, x1) if second else (y0, y1)
        extra = extra_positions(base, factor, spec.family(second)[0], lo, hi)
        width, height = spec.size(second)
        need(min_gap(base, extra) >= width, '加密后筋间距 {:.2f} mm 小于筋宽 {:.2f} mm，请减小加密倍数'.format(
            min_gap(base, extra), width))
        along, across = (frame.YAxis, frame.XAxis) if second else (frame.XAxis, frame.YAxis)
        sizes = cross_sizes(report, 'A' if second else 'B')
        cross = sorted(v for v in lines['A' if second else 'B'] if round(v, 9) in sizes)  # lines with a rib left on them
        clo, chi = (y0, y1) if second else (x0, x1)
        made = 0
        for v in extra:
            o = frame.Origin + across * v
            # Two stretches of one line (a concave region) can reach the same cross line: merge after extending.
            for a, b in merge([extend_to_cross(st, cross, clo, chi) for st in inside_stretches(rt, plane, regs, o, along, reach)]):
                a, b = through_taller((a, b), sizes, height)
                curves.append(rt.Geometry.LineCurve(o + along * a, o + along * b))
                made += 1
                labels.append('D{}'.format(len(curves)))
                seconds.append(second)
        fams[fam] = dict(extra_positions=extra, stretches=made)
    need(curves, '加密区域内没有可以加的筋（区域太小，或不在面上）')
    return curves, labels, dict(regions=len(regs), factor=factor, families=fams), seconds


# ---------------- curved faces (section-plane route) ----------------

ON_FACE = .01  # mm, two section curves of the same face meet within this
REGION_STEP = .5      # mm between the samples of a spatial region curve pulled onto the face
FACING_MIN = .2       # a spatial region: every pulled sample's face normal within acos(0.2) = 78 deg of the mean normal
UNION_RETRY_TOL = (1e-4, 1e-5)   # mm, the extra ribs' union again at a tighter tolerance when CAD_TOL gives no valid solid


def mean_direction(vectors):
    """Unit mean of the vectors (x, y, z), or None when they cancel out."""
    s = [sum(v[i] for v in vectors) for i in range(3)]
    n = math.sqrt(sum(c * c for c in s))
    return None if n < 1e-9 else tuple(c / n for c in s)


def facing_cos(normals, axis):
    """Smallest cosine between the unit normals and the unit axis (how far the face turns away from the view)."""
    return min(sum(a * b for a, b in zip(n, axis)) for n in normals)


def spatial_region(rt, face, c, name):
    """(planar curve, its plane) for a closed curve that is not planar: the curve pulled onto the face along the face
    normal (part_ribs_surface_paths.on_face, every sample must land on the face) and seen along the mean face normal
    of those samples: the pulled curve projected onto a plane with that normal, above the whole face, so that the
    planar route (curve_stretches with its side test `toward`) marks the part of the face it encloses. Refused when the
    face along the curve turns more than acos(FACING_MIN) from the mean normal (seen along one direction it would fold)."""
    from experiments import part_ribs_surface_paths as sp
    srf = face.UnderlyingSurface()
    n = sp.sample_count(c.GetLength(), REGION_STEP, 50, 4000)
    pts, normals = [], []
    for i in range(n - 1):        # closed: the last sample is the first
        ok, s, (u, v) = sp.on_face(rt, face, srf, c.PointAtNormalizedLength(i / (n - 1.)))
        need(ok, name + '：有一段不在所选面上（空间曲线沿面法向拉到面上，须整条落在面内）')
        nv = sp.normal_at(face, u, v)
        pts.append(s)
        normals.append((nv.X, nv.Y, nv.Z))
    axis = mean_direction(normals)
    need(axis is not None, name + '：面法向沿曲线互相抵消，无法确定观察方向')
    cos = facing_cos(normals, axis)
    need(cos >= FACING_MIN, name + '：曲面在区域内转过太多（沿曲线的面法向与平均法向最大夹角 {:.0f}°，上限 {:.0f}°），'
                                 '请把区域画小一些或拆成几个'.format(math.degrees(math.acos(max(-1., min(1., cos)))),
                                                             math.degrees(math.acos(FACING_MIN))))
    z = rt.Geometry.Vector3d(*axis)
    box = face.DuplicateFace(False).GetBoundingBox(True)
    centre = rt.Geometry.Point3d(sum(p.X for p in pts) / len(pts), sum(p.Y for p in pts) / len(pts), sum(p.Z for p in pts) / len(pts))
    plane = rt.Geometry.Plane(centre + z * (box.Diagonal.Length + 10.), z)   # above every face point: `toward` holds
    flat = rt.Geometry.PolylineCurve([plane.ClosestPoint(p) for p in pts + pts[:1]])
    need(rt.Geometry.Intersect.Intersection.CurveSelf(flat, CAD_TOL).Count == 0, name + '：拉到面上后沿平均法向看自交')
    amp = rt.Geometry.AreaMassProperties.Compute(flat)
    need(amp is not None and amp.Area > CAD_TOL, name + '：面积为 0')
    return flat, plane, dict(kind='spatial', samples=len(pts), max_turn_deg=math.degrees(math.acos(max(-1., min(1., cos)))),
                             axis=list(axis))


def planar_regions(rt, curves, face=None, kinds=None):
    out = []
    for k, c in enumerate(curves):
        name = '第 {} 个加密区域'.format(k + 1)
        need(isinstance(c, rt.Geometry.Curve), name + '：不是曲线')
        need(c.IsClosed, name + '：必须是闭合曲线（区域边界）')
        ok, plane = c.TryGetPlane(1e-6)
        if not ok and face is not None:
            need(rt.Geometry.Intersect.Intersection.CurveSelf(c, CAD_TOL).Count == 0, name + '：曲线自交')
            flat, plane, row = spatial_region(rt, face, c, name)
            out.append((flat, plane))
            if kinds is not None:
                kinds.append(row)
            continue
        need(ok, name + '：曲面上的加密区域须为平面曲线（例如在 Top 视图中绘制），按曲线所在平面的法向投到曲面上')
        need(rt.Geometry.Intersect.Intersection.CurveSelf(c, CAD_TOL).Count == 0, name + '：曲线自交')
        amp = rt.Geometry.AreaMassProperties.Compute(c)
        need(amp is not None and amp.Area > CAD_TOL, name + '：面积为 0')
        out.append((c, plane))
        if kinds is not None:
            kinds.append(dict(kind='planar'))
    return out


def toward(normal, point, plane):
    """A face point belongs to a region only on the side of the face that faces the region curve's plane
    (on a cylinder the projection along the plane normal also passes the far side)."""
    side = plane.ZAxis * (plane.Origin - point)  # > 0: the plane lies on the +ZAxis side of the point
    return (normal * plane.ZAxis) * side > 0


def curve_stretches(rt, curve, regions, face=None):
    """Parameter intervals of `curve` whose projection along a region's plane normal lies inside that region (and,
    with face given, whose face normal there points towards the region's plane)."""
    lo, hi = curve.Domain.T0, curve.Domain.T1
    out = []
    for region, plane in regions:
        flat = curve.DuplicateCurve()
        need(flat.Transform(rt.Geometry.Transform.PlanarProjection(plane)), '加密筋线投影到区域平面失败')
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(flat, region, CAD_TOL, CAD_TOL)
        ts = sorted(set([lo, hi] + [hits[i].ParameterA for i in range(hits.Count if hits is not None else 0)]))
        for a, b in zip(ts, ts[1:]):
            m = (a + b) / 2
            if b - a > 1e-9 and region.Contains(flat.PointAt(m), plane, CAD_TOL) == rt.Geometry.PointContainment.Inside:
                q = curve.PointAt(m)
                if face is None or toward(part_ribs_curved.normal_at(face, q), q, plane):
                    out.append((a, b))
    return merge(out)


def cross_params(rt, curve, cores):
    """{parameter on `curve`: regular rib} where it crosses one of the regular cores (both lie on the face)."""
    out = {}
    for c in cores:
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(curve, c['core'], ON_FACE, ON_FACE)
        for i in range(hits.Count if hits is not None else 0):
            out[hits[i].ParameterA] = c
    return out


def wall_cut(rt, curve, t_end, t_inside, rib, far=False):
    """The cut (part_ribs_surface_paths.cut_at_wall) at the wall of regular rib `rib` that the extra rib reaches from
    the side of curve(t_inside): wall plane through the point nearest curve(t_end), normal into the regular rib.
    far: at the rib's far wall instead (an extra rib taller than the regular rib runs across it)."""
    s = math.copysign(1., (curve.PointAt(t_inside) - rib['o']) * rib['d'])
    wall = rt.Geometry.Plane(rib['o'] + rib['d'] * ((-s if far else s) * rib['half']), rib['d'])
    return dict(rib=rib['name'], origin=wall.ClosestPoint(curve.PointAt(t_end)), normal=-rib['d'] * s, far=far)


def past(rt, curve, t, toward_end, distance):
    """Parameter `distance` further along the curve from t (towards its end, or its start), clamped to the domain."""
    length = curve.GetLength()
    s = curve.GetLength(rt.Geometry.Interval(curve.Domain.T0, t)) if t > curve.Domain.T0 else 0.
    s = min(length, s + distance) if toward_end else max(0., s - distance)
    ok, out = curve.LengthParameter(s)
    return out if ok else t


def on_any(core, cores):
    """The piece lies on one of `cores` already (its 1/4, 1/2 and 3/4 points within ON_FACE of the same core)."""
    pts = [core.PointAtNormalizedLength(q) for q in (.25, .5, .75)]
    for c in cores:
        if all(c.PointAt(c.ClosestPoint(q)[1]).DistanceTo(q) < ON_FACE for q in pts):
            return True
    return False


def curved_family(rt, part, face, dup, full, p0, n0, spec, second, built):
    """(regular spine bases, regular cores built, spine, s0, length) of one family of the regular curved build.
    built: {rib name: report row} of the regular ribs (their own half width and height)."""
    cv = part_ribs_curved
    fam = 'B' if second else 'A'
    rib_dir = cv.family_direction(rt, n0, spec.angle, second)
    bases = cv.base_points(rt, face, dup, full, p0, n0, rib_dir, spec, second)[0]
    cores = []
    for b in bases:
        for r in cv.rib_rows(rt, part, face, dup, full, b, spec, '{}[{:+.1f}]'.format(fam, b[0])):
            if r['status'] == 'OK' and r['rib'] in built:
                d = rt.Geometry.Vector3d(r['D'])
                d.Unitize()
                row = built[r['rib']]
                cores.append(dict(name=r['rib'], core=r['core'], o=r['plane'].Origin, d=d, half=row['width_measured_mm'] / 2,
                                  height=row.get('height_mm', spec.height)))
    spine, s0, length = cv.spine_through(rt, full, p0, rib_dir)
    return bases, cores, spine, s0, length


def extra_rows(rt, face, curve, core, piece, d, cross, regs, spec, start):
    """Rows of the extra rib stretches of one section piece: inside a region, extended to the nearest crossing regular
    rib beyond each end (else to the piece end, keeping its WALL / OPEN treatment). spec: the extra ribs' own size; one
    taller than the regular rib it reaches (part_ribs.TALLER) runs on to that rib's far wall and is cut there."""
    curve = curve.ToNurbsCurve()  # an arc (hoop of a cylinder) cannot take the planar projection; one parameterisation for all
    lo, hi = curve.Domain.T0, curve.Domain.T1
    xs = cross_params(rt, curve, cross)
    rows = []
    for st in merge([extend_to_cross(st, sorted(xs), lo, hi) for st in curve_stretches(rt, curve, regs, face)]):
        a, b = max(st[0], lo), min(st[1], hi)
        own = piece['ends'] or ['RING', 'RING']
        kinds = ['RIB' if a > lo + 1e-9 else own[0], 'RIB' if b < hi - 1e-9 else own[1]]
        mid = (a + b) / 2
        far = [kinds[0] == 'RIB' and spec.height > xs[a]['height'] + part_ribs.TALLER,
               kinds[1] == 'RIB' and spec.height > xs[b]['height'] + part_ribs.TALLER]
        cuts = [wall_cut(rt, curve, a, mid, xs[a], far[0]) if kinds[0] == 'RIB' else None,
                wall_cut(rt, curve, b, mid, xs[b], far[1]) if kinds[1] == 'RIB' else None]
        half = [xs[a]['half'] if kinds[0] == 'RIB' else 0., xs[b]['half'] if kinds[1] == 'RIB' else 0.]
        a_core, b_core = a, b  # the core (exposed length) still ends at the regular ribs' centres
        if far[0]:
            a = past(rt, curve, a, False, half[0] + 1.)
        if far[1]:
            b = past(rt, curve, b, True, half[1] + 1.)
        sub = curve.Trim(a, b) if (a > lo + 1e-9 or b < hi - 1e-9) else curve.DuplicateCurve()
        need(sub is not None, '加密筋截取失败')
        if curve.IsClosed and a_core <= lo + 1e-9 and b_core >= hi - 1e-9:
            core_sub, kinds = core.DuplicateCurve(), []
        else:
            ca, cb = core.ClosestPoint(curve.PointAt(a_core))[1], core.ClosestPoint(curve.PointAt(b_core))[1]
            if cb - ca < 1e-9:
                continue
            whole = ca <= core.Domain.T0 + 1e-9 and cb >= core.Domain.T1 - 1e-9
            core_sub = core.DuplicateCurve() if whole else core.Trim(ca, cb)
            need(core_sub is not None, '加密筋截取失败')
        clear = core_sub.GetLength() - half[0] - half[1]  # between the regular ribs' (near) walls
        rows.append(dict(rib='D{}'.format(start + len(rows) + 1), ends=kinds, face_length_mm=sub.GetLength(),
                         exposed_length_mm=core_sub.GetLength(), clear_length_mm=clear, plane=piece['plane'], D=d, core=core_sub,
                         curve=sub, cuts=cuts, through=[k for k, f in zip(('start', 'end'), far) if f],
                         status='OK' if clear >= spec.min_length else 'DROPPED_TOO_SHORT'))
    return rows


def plan_curved(rt, part, face_index, spec, report, regions, factor, families=0):
    """(spec at the angle used, face, regions, extra rib rows, per-family row, pieces skipped as already there) of a
    curved face's densification."""
    cv = part_ribs_curved
    need(families in FAMILIES, '加密方向须为 0（两个方向）/ 1（第一方向）/ 2（第二方向）')
    angle = report['angle_auto']['used_deg'] if report.get('angle_auto') else spec.angle
    spec = replace(spec, angle=angle, auto_angle=False)
    face = part.Faces[face_index]
    dup, p0, n0 = cv.start_point(rt, face)
    need(p0.DistanceTo(rt.Geometry.Point3d(*report['start_point'])) < 1e-6, '分区域加密：重建的面中心与布筋时不一致')
    full = rt.Geometry.Brep.CreateFromSurface(face.UnderlyingSurface().Duplicate())
    kinds = []
    regs = planar_regions(rt, regions, face, kinds)
    built = dict((r['rib'], r) for r in report['ribs'])
    layout_ = dict((second, curved_family(rt, part, face, dup, full, p0, n0, spec, second, built))
                   for second in ((False, True) if spec.grid else (False,)))
    box = dup.GetBoundingBox(True)
    box.Inflate(spec.width)
    rows, fams, duplicates = [], {}, 0
    for fam in FAMILIES[families]:
        second = fam == 'B'
        if second and not spec.grid:
            continue
        bases, _, spine, s0, length = layout_[second]
        offsets = [b[0] for b in bases]
        if spine.IsClosed:
            extra = extra_positions_closed(offsets, factor, length)
            gap = min_gap(offsets + [offsets[0] + length] if offsets else [], extra)
        else:
            keep = spec.width / 2
            extra = extra_positions(offsets, factor, spec.family(second)[0], keep - s0, length - s0 - keep)
            gap = min_gap(offsets, extra)
        width = spec.size(second)[0]
        need(gap >= width, '加密后筋间距 {:.2f} mm 小于筋宽 {:.2f} mm，请减小加密倍数'.format(gap, width))
        cross = layout_[not second][1] if spec.grid else []
        same = [c['core'] for c in layout_[second][1]]  # a plane through a cone's axis cuts both sides: skip a piece already there
        before = len(rows)
        for v in extra:
            s = (s0 + v) % length if spine.IsClosed else s0 + v
            ok, t = spine.LengthParameter(s)
            if not ok or not box.Contains(spine.PointAt(t)):  # the spine runs on over the untrimmed surface
                continue
            p, d = cv.spine_base(rt, face, spine, s)
            for piece in cv.rib_rows(rt, part, face, dup, full, (v, p, d), spec, 'x'):
                if piece['status'] != 'OK':
                    continue
                if on_any(piece['core'], same):
                    duplicates += 1
                    continue
                same.append(piece['core'])
                more = extra_rows(rt, face, piece['curve'], piece['core'], piece, d, cross, regs, part_ribs.rib_spec(spec, second),
                                  len(rows))
                for r in more:
                    r.update(second=second, line=(fam, v))
                rows += more
        fams[fam] = dict(extra_positions=extra, stretches=len(rows) - before)
    fams['region_kinds'] = kinds
    return spec, face, regs, rows, fams, duplicates


def united(rt, base, rows):
    cv = part_ribs_curved

    def good(out):
        return out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid

    out = rt.Geometry.Brep.CreateBooleanUnion([base] + [r['solid'] for r in rows], CAD_TOL)
    if good(out):
        return cv.single_solid(rt, out, '加密筋布尔并集'), 'ALL_AT_ONCE'
    first = 'ALL_AT_ONCE_INVALID' if out is not None and len(out) > 0 else None
    # The same union at a tighter tolerance (never looser): the pole square above came out valid at 1e-4 while no
    # order of one-at-a-time unions at CAD_TOL did (one of its ribs would not unite with the regular result at all).
    for tol in UNION_RETRY_TOL:
        out = rt.Geometry.Brep.CreateBooleanUnion([base] + [r['solid'] for r in rows], tol)
        if good(out):
            return out[0], 'ALL_AT_ONCE_TOL_{:g}'.format(tol) + (' after ' + first if first else '')
    cur, swapped = base, []
    for r in rows:
        out = rt.Geometry.Brep.CreateBooleanUnion([cur, r['solid']], CAD_TOL)
        if not good(out):
            out = rt.Geometry.Brep.CreateBooleanUnion([r['solid'], cur], CAD_TOL)
            swapped.append(r['rib'])
        need(good(out), '{} 加密筋布尔并集没有得到合法的封闭实体，请换一个间距、方向或区域'.format(r['rib']))
        cur = out[0]
    note = 'ONE_BY_ONE' + (' (swapped: {})'.format(','.join(swapped)) if swapped else '')
    return cur, note + (' after ' + first if first else '')


def densify_curved(rt, part, face_index, spec, base, report, regions, factor, families=0):
    """(united Brep, report, extra solids): extra section-plane ribs inside the regions on a curved face."""
    cv = part_ribs_curved
    spec, face, regs, rows, fams, duplicates = plan_curved(rt, part, face_index, spec, report, regions, factor, families)
    kinds = fams.pop('region_kinds')
    kept = [r for r in rows if r['status'] == 'OK']
    need(kept, '加密区域内没有可以加的筋（区域太小，或不在面上）')
    for r in kept:
        r['spec'] = part_ribs.rib_spec(spec, r['second'])
        cv.seat(rt, part, face, r, r['spec'])
        if r['seat']['seat_points_outside_material']:
            r['status'] = 'REJECTED_OVERHANG'
    kept = [r for r in kept if r['status'] == 'OK']
    need(kept, '加密筋全部悬空于孔或边缘之外')
    cv.resize(rt, part, face, kept, spec, first_no=part_ribs.rib_count(report) + 1)
    last_no = kept[-1]['no']
    kept, gone = part_ribs.drop_removed(kept, spec, '加密筋')
    solids = []
    for r in kept:
        solid = cv.rib_solid(rt, face, r, r['spec'])
        for cut in r['cuts']:
            if cut:
                solid = part_ribs_surface_paths.cut_at_wall(rt, solid, cut, r['rib'])
        r['solid'] = solid
        solids.append(solid)
    result, union_note = united(rt, base, kept)
    vol = lambda b: part_ribs.volume(rt, b)
    v_base, actual = vol(base), vol(result)
    expected, note = cv.checked_volume(rt, base, v_base, actual, kept, vol, same_family=True)
    report = dict(report, last_no=last_no, removed=list(report.get('removed') or []) + [dict(no=r['no'], rib=r['rib']) for r in gone])
    report['ribs'] = list(report['ribs']) + [
        dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height, ends=r['ends'],
             exposed_length_mm=r['exposed_length_mm'], depth_mm=r['depth'], sag_mm=r['sag_mm'], through=r['through'],
             max_tilt_deg=r['max_tilt_deg'], width_measured_mm=r['width_measured_mm'], **cv.core_location(r)) for r in kept]
    report.update(result_volume_mm3=actual, result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
                  naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked))
    ends = [k for r in kept for k in r['ends']]
    err = abs(actual - expected) / actual
    report['regions'] = dict(regions=len(regs), factor=factor, families=fams, route='CURVED_SECTION_PLANE', user_paths=0,
                             duplicates_skipped=duplicates, region_kinds=kinds,
                             ribs_built=len(kept), free_ends=ends.count('RIB'), wall_ends=ends.count('WALL'), open_ends=ends.count('OPEN'),
                             dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
                             rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'],
                             base_volume_mm3=v_base, result_volume_mm3=actual, expected_volume_mm3=expected,
                             volume_relative_error=err, volume_check=note, union=union_note,
                             top_probes=cv.top_probes(rt, result, face, kept, spec, base, solids),
                             through_ends=sum(len(r['through']) for r in kept),
                             resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height)
                                      for r in kept if r.get('resized')],
                             max_tilt_deg=max(r['max_tilt_deg'] for r in kept))
    need(err <= 1e-6, '加密后体积校核不通过（相对误差 {:.2e}）'.format(err))
    part_ribs.probes_hold(report['regions']['top_probes'], '加密筋')
    return result, report, solids


def build_regions(rt, part, face_index, spec, regions, factor, families=0, paths=(), keepout=(), plate=False):
    need(regions, '没有加密区域曲线')
    need(spec.classic(), '分区域加密目前只支持平行筋或正交网格（斜交 / 三角形网格暂不支持）')
    base, report, solids = part_ribs_curved.build_any(rt, part, face_index, spec, keepout)
    if report['route'] == 'CURVED_SECTION_PLANE':
        result, report, extra = densify_curved(rt, part, face_index, spec, base, report, regions, factor, families)
        user = [c for c in (paths or []) if c is not None]
        if not user:
            return result, report, list(solids) + list(extra)
        result, report, all_solids = part_ribs_surface_paths.build_surface_paths(
            rt, part, face_index, user, spec, plate=plate, prebuilt=(result, report, list(solids) + list(extra)))
        report['regions'] = dict(report['regions'], user_paths=len(user))
        return result, report, all_solids
    curves, labels, row, seconds = densify_curves(rt, part, face_index, spec, report, regions, factor, families)
    paths = [c for c in (paths or []) if c is not None]
    result, report, solids = part_ribs_paths.add_local(rt, part, face_index, list(paths) + curves, spec, base, report, solids,
                                                       labels=['P{}'.format(k + 1) for k in range(len(paths))] + labels,
                                                       seconds=[False] * len(paths) + seconds)
    kept = [r for r in report['paths']['ribs'] if r['rib'].startswith('D')]
    row.update(user_paths=len(paths), ribs_built=len(kept), free_ends=sum(r['ends'].count('FREE') for r in kept),
               wall_ends=sum(r['ends'].count('WALL') for r in kept), open_ends=sum(r['ends'].count('OPEN') for r in kept),
               dropped=[r for r in report['paths']['dropped'] if r.startswith('D')],
               rejected=[r for r in report['paths']['rejected'] if r.startswith('D')])
    report['regions'] = row
    return result, report, solids
