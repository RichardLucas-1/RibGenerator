"""Local ribs along given curves on a planar face of a real solid part.

Each curve (a line, polyline or any open planar-ish curve) is projected onto the face plane and
clipped to the face's material region. Every piece becomes one rib of width w standing on the
face along the curve: its two long sides are the curve offset by w/2 each way (so the thickness
is w everywhere), extruded along the face normal from -embed to height, as the straight ribs.
Piece ends:
  * the curve's own end inside the face (FREE): the rib stops exactly there (a local rib);
  * on the face boundary with a wall beyond (WALL): the rib runs embed into the wall, its end
    following the wall foot (part_ribs.fitted_end), else a square end embed into the wall;
  * on a hole / free edge (OPEN): the rib stops `clearance` short of it.
Too-short pieces are dropped and pieces whose bottom overhangs are rejected, both reported.

build_paths adds these ribs to the regular layout (part_ribs_curved.build_any) or builds them
alone; the local ribs are judged against the original part and united in one more Boolean.
"""
from dataclasses import replace

from experiments import part_ribs, part_ribs_curved
from experiments.part_ribs import CAD_TOL, need, inside

ON_BOUNDARY = .01  # mm, a piece end this close to a face loop lies on the face boundary


def end_cut(kind, clearance):
    """Length trimmed off a piece end before the rib is built: clearance at a hole / free edge only."""
    need(kind in ('WALL', 'OPEN', 'FREE'), '未知的筋端类型：' + str(kind))
    return clearance if kind == 'OPEN' else 0.


def piece_end_kind(on_boundary, curve_end, wall):
    """FREE at the curve's own end inside the face; on the boundary WALL or OPEN."""
    if on_boundary:
        return 'WALL' if wall else 'OPEN'
    need(curve_end, '曲线在面内部被截断（不在面边界，也不是曲线端点）')
    return 'FREE'


# ---------------- Rhino part (rt = Rhino module) ----------------

def face_plane(rt, part, face_index):
    """(face, frame) of a planar face; the frame's Z is the face's outward normal."""
    face = part.Faces[face_index]
    need(part_ribs_curved.is_planar(face), '局部筋目前只支持平面')
    return part_ribs.face_frame(rt, part, face_index, 0.)


def projected(rt, curve, frame, name):
    need(isinstance(curve, rt.Geometry.Curve), name + '：不是曲线')
    c = rt.Geometry.Curve.ProjectToPlane(curve, rt.Geometry.Plane(frame.Origin, frame.ZAxis))
    need(c is not None and c.IsValid and c.GetLength() > CAD_TOL, name + '：投影到面上失败或长度为 0')
    need(not c.IsClosed, name + '：闭合曲线暂不支持（孔边环请用“遇孔方式 1”）')
    need(rt.Geometry.Intersect.Intersection.CurveSelf(c, CAD_TOL).Count == 0, name + '：曲线自交')
    return c


def near_loops(loops, point):
    for c in loops:
        ok, t = c.ClosestPoint(point)
        if ok and c.PointAt(t).DistanceTo(point) <= ON_BOUNDARY:
            return True
    return False


def path_rows(rt, part, face, frame, loops, curve, label, spec):
    """Pieces of one projected curve on the face, ends classified and trimmed."""
    ok, overlaps, points = rt.Geometry.Intersect.Intersection.CurveBrepFace(curve, face, CAD_TOL)
    need(ok, label + '：CurveBrepFace 求交失败')
    rows = []
    # The face splits a polyline at its kinks: join touching pieces back into one rib per stretch on the face.
    pieces = rt.Geometry.Curve.JoinCurves(list(overlaps), 2 * CAD_TOL) if overlaps else []
    for k, piece in enumerate(pieces):
        piece = piece.DuplicateCurve()
        t_a, t_b = curve.ClosestPoint(piece.PointAtStart)[1], curve.ClosestPoint(piece.PointAtEnd)[1]
        if t_a > t_b:
            piece.Reverse()  # same direction as the curve, so ribs keep the curve's start / end
        name = '{}.s{}'.format(label, k)
        a, b = piece.PointAtStart, piece.PointAtEnd
        kinds = []
        for p, outward, own in ((a, -piece.TangentAtStart, curve.PointAtStart), (b, piece.TangentAtEnd, curve.PointAtEnd)):
            boundary = near_loops(loops, p)
            wall = boundary and part_ribs.end_kind(rt, part, frame, p, outward, spec) == 'WALL'
            kinds.append(piece_end_kind(boundary, p.DistanceTo(own) <= ON_BOUNDARY, wall))
        length = piece.GetLength()
        cut = [end_cut(kd, spec.clearance) for kd in kinds]
        exposed = length - sum(cut)
        row = dict(rib=name, ends=kinds, face_length_mm=length, exposed_length_mm=exposed, status='OK')
        if exposed < spec.min_length:
            rows.append(dict(row, status='DROPPED_TOO_SHORT'))
            continue
        ok0, t0 = piece.LengthParameter(cut[0])
        ok1, t1 = piece.LengthParameter(length - cut[1])
        need(ok0 and ok1, name + '：筋端缩进定位失败')
        core = piece.Trim(t0, t1) if cut[0] or cut[1] else piece
        need(core is not None, name + '：筋端缩进失败')
        row['core'] = core
        row['caps'] = [end_cap(rt, part, frame, loops, core, kinds[0], -1, spec),
                       end_cap(rt, part, frame, loops, core, kinds[1], 1, spec)]
        row['end_fit'] = [c['fit'] for c in row['caps']]
        row['body'] = side_body(core, row['caps'], name)
        rows.append(row)
    return rows


def side_body(core, caps, name):
    """The core shortened so that the long sides stop where the end caps begin: at an oblique wall the
    near side meets the wall before the centre line does, so its cap point lies back along the rib."""
    back_start = max(0., max(caps[0]['t']))   # start cap: t <= 0 lies beyond the start
    back_end = max(0., -min(caps[1]['t']))    # end cap: t >= 0 lies beyond the end
    if not back_start and not back_end:
        return core
    length = core.GetLength()
    need(length - back_start - back_end > CAD_TOL, name + '：筋太短，两端贴墙后没有剩余长度')
    ok0, t0 = core.LengthParameter(back_start)
    ok1, t1 = core.LengthParameter(length - back_end)
    body = core.Trim(t0, t1) if ok0 and ok1 else None
    need(body is not None, name + '：筋侧边按贴墙端截短失败')
    return body


def end_cap(rt, part, frame, loops, core, kind, direction, spec):
    """End of the rib at the core's start (direction -1) or end (+1): the along-coordinates (from the
    core end, along its end tangent) of the END_SAMPLES points across the width."""
    o = core.PointAtEnd if direction > 0 else core.PointAtStart
    along = core.TangentAtEnd if direction > 0 else core.TangentAtStart
    across = rt.Geometry.Vector3d.CrossProduct(frame.ZAxis, along)
    need(across.Unitize(), '曲线切向与面法向平行')
    ts, fit = (0.,) * part_ribs.END_SAMPLES, 'FREE' if kind == 'FREE' else 'CLEARANCE'
    if kind == 'WALL':
        fitted = part_ribs.fitted_end(rt, part, frame, loops, o, along, across, 0., direction, spec)
        ts, fit = (fitted, 'FITTED') if fitted else ((direction * spec.embed,) * part_ribs.END_SAMPLES, 'FALLBACK_SQUARE')
    return dict(o=o, along=along, across=across, sides=part_ribs.end_sides(spec), t=ts, fit=fit)


def cap_points(cap):
    return [cap['o'] + cap['along'] * t + cap['across'] * s for t, s in zip(cap['t'], cap['sides'])]


def side_offset(rt, core, frame, sign, spec, name):
    """The core offset by width/2 towards across * sign (across = normal x tangent)."""
    plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
    across = rt.Geometry.Vector3d.CrossProduct(frame.ZAxis, core.TangentAtStart)
    across.Unitize()
    want = core.PointAtStart + across * (sign * spec.width / 2)
    best = None
    for d in (spec.width / 2, -spec.width / 2):
        out = core.Offset(plane, d, CAD_TOL, rt.Geometry.CurveOffsetCornerStyle.Sharp)
        if out is None or len(out) != 1:
            continue
        gap = out[0].PointAtStart.DistanceTo(want)
        if best is None or gap < best[0]:
            best = (gap, out[0])
    need(best is not None and best[0] < 10 * CAD_TOL, name + '：筋侧边偏移失败（曲线拐弯半径可能小于筋宽的一半）')
    return best[1]


def polyline(rt, pts):
    clean = [pts[0]]
    for p in pts[1:]:
        if p.DistanceTo(clean[-1]) > 1e-6:  # a cap point at the shortened side's end is that end
            clean.append(p)
    # Points in line with their neighbours (a square or clearance end) would only split the end face
    # into coplanar strips: keep the corners, the shape is the same.
    clean = [p for i, p in enumerate(clean) if i in (0, len(clean) - 1) or not collinear(clean[i - 1], p, clean[i + 1])]
    return rt.Geometry.PolylineCurve(clean) if len(clean) > 2 else rt.Geometry.LineCurve(clean[0], clean[-1])


def collinear(a, b, c, tol=1e-9):
    """b lies on the segment a-c (within tol)."""
    ab, ac = b - a, c - a
    length = ac.Length
    if length < 1e-12:
        return True
    t = (ab * ac) / (length * length)
    return -tol <= t <= 1 + tol and (a + ac * t).DistanceTo(b) <= tol


def path_solid(rt, frame, row, spec):
    """Footprint: right side, end cap, left side back, start cap (sides along the shortened body);
    extruded along the face normal."""
    body, (start, end), name = row['body'], row['caps'], row['rib']
    right = side_offset(rt, body, frame, -1, spec, name)
    left = side_offset(rt, body, frame, 1, spec, name)
    left_back = left.DuplicateCurve()
    left_back.Reverse()
    pieces = [right, polyline(rt, [right.PointAtEnd] + cap_points(end) + [left.PointAtEnd]), left_back,
              polyline(rt, [left.PointAtStart] + list(reversed(cap_points(start))) + [right.PointAtStart])]
    joined = rt.Geometry.Curve.JoinCurves(pieces, 2 * CAD_TOL)
    need(joined is not None and len(joined) == 1 and joined[0].IsClosed, name + '：筋底轮廓不闭合')
    loop = joined[0]
    need(rt.Geometry.Intersect.Intersection.CurveSelf(loop, CAD_TOL).Count == 0, name + '：筋底轮廓自交（曲线拐弯太急或筋端贴墙异常）')
    profile = rt.Geometry.Brep.CreatePlanarBreps(loop, CAD_TOL)
    need(profile is not None and len(profile) == 1, name + '：筋底轮廓构造失败')
    base = profile[0]
    n = frame.ZAxis
    base.Translate(n * -spec.embed)
    o = base.GetBoundingBox(True).Center
    solid = base.Faces[0].CreateExtrusion(rt.Geometry.LineCurve(o, o + n * (spec.embed + spec.height)), True)
    need(solid is not None and solid.IsValid and solid.IsSolid, name + '：筋实体构造失败')
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    return solid


def along_core(rt, frame, core, q, j, spec):
    """Point at normalized length q of the core, j * width across it."""
    ok, t = core.NormalizedLengthParameter(q)
    need(ok, '筋中心线定位失败')
    across = rt.Geometry.Vector3d.CrossProduct(frame.ZAxis, core.TangentAt(t))
    across.Unitize()
    return core.PointAt(t) + across * (spec.width * j)


def check_seat(rt, part, frame, row, spec):
    """19 x 3 samples along the core: hidden bottom in material; body above the face counted if occupied."""
    bad, occupied = 0, 0
    for i in range(1, 20):
        for j in (-.45, 0., .45):
            p = along_core(rt, frame, row['core'], i / 20., j, spec)
            bad += not inside(rt, part, p - frame.ZAxis * (spec.embed / 2))
            occupied += inside(rt, part, p + frame.ZAxis * (spec.height / 2))
    return dict(seat_points_outside_material=bad, body_points_inside_existing=occupied, samples=57)


def top_probes(rt, result, frame, kept, spec, others=None):
    """Per rib at 1/4, 1/2, 3/4: 0.25 mm below its top is material, 0.25 mm above is not, unless (others: solids of the
    other ribs) that point lies in another rib (a taller rib crossing there)."""
    bad = []
    for r in kept:
        h = r['spec'].height if 'spec' in r else spec.height
        for q in (.25, .5, .75):
            p = along_core(rt, frame, r['core'], q, 0., spec)
            above = p + frame.ZAxis * (h + .25)
            if not inside(rt, result, p + frame.ZAxis * (h - .25)) or inside(rt, result, above) and not part_ribs.other_rib(
                    rt, above, [x for x in (others or ()) if x is not r.get('solid')], -1):
                bad.append(dict(rib=r['rib'], q=q))
    return dict(checked=3 * len(kept), failures=bad)


def local_ribs(rt, part, face_index, curves, spec, tag='P', labels=None, seconds=None, built=None, sizes=None):
    """(frame, rows) of the local ribs along curves on one planar face of the original part. Rib names
    are tag + curve number, or labels[k] + tag when labels are given. seconds[k]: curve k is a rib of the second
    family (its size, RibSpec.size); default the first family's size. The solids are built by add_local."""
    face, frame = face_plane(rt, part, face_index)
    if spec.merge_coplanar:  # the same region the regular ribs use
        face = part_ribs.coplanar_region(rt, part, face_index)[0]
    loops = [l.To3dCurve() for l in face.Loops]
    rows = []
    for k, curve in enumerate(curves):
        label = '{}{}'.format(tag, k + 1) if labels is None else labels[k] + tag
        second = bool(seconds[k]) if seconds else False
        own = part_ribs.rib_spec(spec, second)
        if sizes and sizes[k]:  # a size of this curve's own (a zone's rib size)
            own = replace(own, width=float(sizes[k][0]), height=float(sizes[k][1]))
        found = path_rows(rt, part, face, frame, loops, projected(rt, curve, frame, '第 {} 条局部筋曲线'.format(k + 1)), label, own)
        for r in found:
            r.update(spec=own, second=second, loops=loops)
        rows += found or [dict(rib=label, ends=[], status='OFF_FACE')]  # reported, never skipped silently
    holes = None
    for r in list(rows):
        if r['status'] != 'OK':
            continue
        r['seat'] = check_seat(rt, part, frame, r, r['spec'])
        if not r['seat']['seat_points_outside_material']:
            continue
        r['status'] = 'REJECTED_OVERHANG'
        if not r['core'].IsLinear(1e-6):
            continue
        if holes is None:
            plane = rt.Geometry.Plane(frame.Origin, frame.ZAxis)
            holes = [(c, hole_clearance(rt, built, c, plane, spec)) for c in part_ribs.inner_loops(rt, face)
                     if part_ribs.is_through_hole(rt, part, c, plane, spec)]
        good = []
        for piece in split_line_at_holes(rt, part, face, frame, loops, r, holes):
            piece.update(spec=r['spec'], second=r['second'], loops=loops)
            piece['seat'] = check_seat(rt, part, frame, piece, piece['spec'])
            if not piece['seat']['seat_points_outside_material']:
                good.append(piece)
        if good:
            r['status'] = 'SPLIT_AT_HOLES'
            rows += good
    return frame, rows


def hole_clearance(rt, built, curve, plane, spec, samples=8):
    if built is None:
        return spec.clearance
    w = spec.ring_width or spec.width
    d = curve.Domain
    ring = all(part_ribs.inside(rt, built, part_ribs.beside(rt, curve, plane, d.ParameterAt((i + .5) / samples), w / 2, False)
                                + plane.ZAxis * (spec.height / 2)) for i in range(samples))
    return w - spec.embed if ring else spec.clearance


def split_line_at_holes(rt, part, face, frame, loops, row, holes):
    """Rows of a straight local rib grazing a through-hole (its side over the hole, its centre line not; robustness
    test F6: such a densification rib was dropped whole), broken there as the regular ribs are (part_ribs.split_at_holes):
    each piece keeps its body clearance away from the hole (part_ribs.hole_cut); its ends are classified again
    (path_rows): a kept end as before, the end at the hole a square free end."""
    core, spec = row['core'], row['spec']
    o = core.PointAtStart
    along = core.PointAtEnd - o
    length = along.Length
    along.Unitize()
    across = rt.Geometry.Vector3d.CrossProduct(frame.ZAxis, along)
    cuts = [c for c in (part_ribs.hole_cut(rt, h, o, along, across, spec.width / 2, gap) for h, gap in holes) if c is not None]
    out = []
    for k, (a, b) in enumerate(part_ribs.subtract_intervals((0., length), cuts)):
        if a < 1e-9 and b > length - 1e-9:
            continue  # no hole meets this rib: splitting cannot help
        if b - a < spec.min_length:
            continue
        out += path_rows(rt, part, face, frame, loops, rt.Geometry.LineCurve(o + along * a, o + along * b),
                         '{}.h{}'.format(row['rib'], k), spec)
    return [r for r in out if r['status'] == 'OK']


def resized_row(rt, part, frame, row, spec):
    """The row with its end caps (the wall fit samples the width), body and seat redone for another rib size."""
    core = row['core']
    row['caps'] = [end_cap(rt, part, frame, row['loops'], core, row['ends'][0], -1, spec),
                   end_cap(rt, part, frame, row['loops'], core, row['ends'][1], 1, spec)]
    row['end_fit'] = [c['fit'] for c in row['caps']]
    row['body'] = side_body(core, row['caps'], row['rib'])
    row['seat'] = check_seat(rt, part, frame, row, spec)
    row.update(spec=spec, resized=True)
    return row


def report_walls(rt, part, face_index, spec, report):
    """The walls the regular layout measured (or measured here without a regular layout)."""
    walls = report.get('walls') if report else None
    walls = walls[0] if isinstance(walls, list) else walls
    if not (walls and walls.get('samples')):
        walls = part_ribs.measure_walls(rt, part, face_index, spec)
    return walls


def local_spec(rt, part, face_index, spec, report):
    """The spec local ribs are built with: with cap_to_wall the heights capped as the regular layout's
    (part_ribs_curved.capped), from the walls it measured (or measured here without a regular layout)."""
    if not spec.cap_to_wall:
        return spec
    return part_ribs_curved.capped(spec, report_walls(rt, part, face_index, spec, report))


def wall_limit(rt, part, face_index, spec, report):
    """The highest rib top allowed by cap_to_wall (lowest wall minus wall_gap), None without cap_to_wall."""
    if not spec.cap_to_wall:
        return None
    walls = report_walls(rt, part, face_index, spec, report)
    need(walls.get('samples'), '所选面周围没有外壁，无法按外壁限制筋高')
    return walls['min_mm'] - spec.wall_gap


def used_height(rt, part, face_index, spec, report):
    """Rib height of the regular layout (capped to the walls when asked), or computed here without one."""
    walls = report.get('walls') if report else None
    walls = walls[0] if isinstance(walls, list) else walls
    if walls and 'height_used' in walls:
        return walls['height_used']
    if spec.cap_to_wall:
        return part_ribs.capped_height(spec, part_ribs.measure_walls(rt, part, face_index, spec))
    return spec.height


def build_paths(rt, part, face_index, curves, spec, regular=True, keepout=()):
    """Return (united Brep, report, rib solids): the regular layout of spec (when regular) plus local
    ribs along curves on the chosen planar face (and on the opposite face when spec.double_sided)."""
    need(isinstance(part, rt.Geometry.Brep) and part.IsValid and part.IsSolid, '零件必须是有效的封闭实体')
    need(0 <= face_index < part.Faces.Count, '面编号超出范围')
    curves = [c for c in (curves or []) if c is not None]
    need(curves or regular, '没有局部筋曲线，也没有选择规则布筋')
    face_plane(rt, part, face_index)
    if regular:
        base, report, solids = part_ribs_curved.build_any(rt, part, face_index, spec, keepout)
    else:
        need(not (spec.hole_rings or spec.avoid_holes or spec.wall_layout), '仅局部筋时不能使用遇孔方式 1/2 或贴墙处理')
        base, report, solids = part, None, []
    if not curves:
        return base, report, solids
    return add_local(rt, part, face_index, curves, spec, base, report, solids)


def add_local(rt, part, face_index, curves, spec, base, report, solids, labels=None, seconds=None, sizes=None):
    """Local ribs along curves added to a built result (base, report, solids; report None = the bare part):
    the chosen planar face and, with spec.double_sided, the opposite face. labels: rib names per curve
    (the side is appended: '' / 'b'), default P1.. / Q1... seconds: per curve, a rib of the second family
    (its size). sizes: per curve (width, height) of its own or None (zone ribs). The ribs are numbered after those of
    the report; a rib with a size of its own by number (RibSpec.sizes) is redone with it."""
    local = local_spec(rt, part, face_index, spec, report)
    sides = [face_index]
    if spec.double_sided:
        face, frame = face_plane(rt, part, face_index)
        sides.append(part_ribs_curved.opposite_face(rt, part, part_ribs_curved.interior_point(rt, face, frame), frame.ZAxis)[0])
    rows, frames = [], []
    for side, fi in enumerate(sides):
        if labels is None:
            frame, side_rows = local_ribs(rt, part, fi, curves, local, 'P' if side == 0 else 'Q', seconds=seconds, built=base,
                                          sizes=sizes)
        else:
            frame, side_rows = local_ribs(rt, part, fi, curves, local, '' if side == 0 else 'b', labels, seconds, built=base,
                                          sizes=sizes)
        frames += [frame] * len(side_rows)
        rows += side_rows
    kept = [(r, f) for r, f in zip(rows, frames) if r['status'] == 'OK']
    need(kept, '局部筋：没有可生成的筋段（全部过短、悬空或不在面上）')
    first = part_ribs.rib_count(report) + 1
    for i, (r, f) in enumerate(kept):
        r['no'] = first + i
        w, h = r['spec'].width, r['spec'].height  # the family's or the curve's own size, then the per-rib size by number
        for n, ow, oh in local.sizes:
            if n == r['no']:
                w, h = ow or w, oh or h
        own = replace(r['spec'], width=w, height=h)
        if (own.width, own.height) != (r['spec'].width, r['spec'].height):
            resized_row(rt, part, f, r, own)
            need(not r['seat']['seat_points_outside_material'], '第 {} 根筋（{}）改为筋厚 {:g}、筋高 {:g} 后悬空于孔或边缘之外，请减小筋厚'.format(
                r['no'], r['rib'], own.width, own.height))
    last_no = kept[-1][0]['no']
    kept = [(r, f) for r, f in kept if r['no'] not in spec.removed]
    gone = [r for r in rows if r.get('no') in spec.removed]
    for r in gone:
        r['status'] = 'REMOVED'
    need(kept, '局部筋：全部筋都被删除了')
    for r, f in kept:
        r['solid'] = path_solid(rt, f, r, r['spec'])
    vol = lambda b: part_ribs.volume(rt, b)
    v_base = vol(base)
    result = part_ribs_curved.single_solid(rt, rt.Geometry.Brep.CreateBooleanUnion([base] + [r['solid'] for r, f in kept], CAD_TOL),
                                           '局部筋布尔并集')
    odd = [e for e in result.Edges if e.Valence != rt.Geometry.EdgeAdjacency.Interior]
    if odd or not result.IsSolid:  # e.g. a rib end just touching another solid's wall: an edge of three faces
        at = odd[0].PointAt(odd[0].Domain.Mid) if odd else None
        need(False, '{}合并结果不是封闭实体（{} 条非流形或裸边{}），生成结果不可靠；请换一个间距、方向或区域'.format(
            part_ribs.kind_of([r['rib'] for r, f in kept]), len(odd),
            '，第一条在 ({:.1f}, {:.1f}, {:.1f}) 附近'.format(at.X, at.Y, at.Z) if at is not None else ''))
    actual = vol(result)
    expected, note = part_ribs_curved.checked_volume(rt, base, v_base, actual, [r for r, f in kept], vol, same_family=True)
    others = list(solids) + [r['solid'] for r, f in kept]
    probes = [top_probes(rt, result, f, [r], local, others) for r, f in kept]
    paths = dict(curves=len(curves), faces=sides, height_mm=local.height, ribs_built=len(kept), last_no=last_no,
                 removed=[dict(no=r['no'], rib=r['rib']) for r in gone],
                 segments_total=sum(1 for r in rows if r['status'] != 'OFF_FACE'),
                 off_face=[r['rib'] for r in rows if r['status'] == 'OFF_FACE'],
                 dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
                 rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'],
                 split_at_holes=[r['rib'] for r in rows if r['status'] == 'SPLIT_AT_HOLES'],
                 ends=dict((k, sum(r['ends'].count(k) for r, f in kept)) for k in ('WALL', 'OPEN', 'FREE')),
                 wall_ends_fitted=sum(r['end_fit'].count('FITTED') for r, f in kept),
                 wall_ends_square_fallback=sum(r['end_fit'].count('FALLBACK_SQUARE') for r, f in kept),
                 base_volume_mm3=v_base, result_volume_mm3=actual, expected_volume_mm3=expected, volume_check=note,
                 volume_relative_error=abs(actual - expected) / actual,
                 top_probes=dict(checked=sum(p['checked'] for p in probes), failures=[x for p in probes for x in p['failures']]),
                 ribs_touching_existing_material=sum(r['seat']['body_points_inside_existing'] for r, f in kept),
                 resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height) for r, f in kept
                          if r.get('resized')],
                 ribs=[dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height,
                            ends=r['ends'], end_fit=r['end_fit'], exposed_length_mm=r['exposed_length_mm'],
                            start=[r['core'].PointAtStart.X, r['core'].PointAtStart.Y, r['core'].PointAtStart.Z],
                            end=[r['core'].PointAtEnd.X, r['core'].PointAtEnd.Y, r['core'].PointAtEnd.Z],
                            caps=[dict(o=[c['o'].X, c['o'].Y, c['o'].Z], along=[c['along'].X, c['along'].Y, c['along'].Z],
                                       across=[c['across'].X, c['across'].Y, c['across'].Z], sides=list(c['sides']), t=list(c['t']))
                                  for c in r['caps']],
                            normal=[f.ZAxis.X, f.ZAxis.Y, f.ZAxis.Z],
                            core_points=part_ribs.centre_points(r['core'])) for r, f in kept])
    part_ribs.probes_hold(paths['top_probes'])
    common = dict(result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
                  naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked))
    if report is None:
        report = dict(route='PATHS', face_index=face_index, spec=spec.__dict__, part_volume_mm3=vol(part), ribs_built=0, crossings=0,
                      ends=dict(WALL=0, OPEN=0), dropped=[], rejected=[], volume_relative_error=0.)
    else:
        report = dict(report, route=report['route'] + '+PATHS')
    report.update(common, paths=paths, result_volume_mm3=actual,
                  volume_relative_error=max(report['volume_relative_error'], paths['volume_relative_error']))
    return result, report, list(solids) + [r['solid'] for r, f in kept]
