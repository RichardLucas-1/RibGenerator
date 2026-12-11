"""Build and connect zoned stiffener layouts on curved faces."""

from dataclasses import replace
import math

from experiments import part_ribs, part_ribs_curved as cv, part_ribs_regions as pr, part_ribs_surface_paths, part_ribs_zones as pz
from experiments.part_ribs import CAD_TOL, need

SAMPLES = 128
INTO = .05
AXIS_TOL_DEG = .5
MIN_CROSSING_DEG = 15.


def signed_offset(s, sc, length, closed):
    return ((s - sc + length / 2) % length) - length / 2 if closed else s - sc


def crossing_angle(u, v):
    n = math.sqrt(u * u) * math.sqrt(v * v)
    return math.degrees(math.acos(min(1., abs(u * v) / n))) if n > 0 else 0.


def into(cut, depth=None):
    n = cut['normal']
    return dict(cut, origin=cut['origin'] + n * (INTO if depth is None else depth), into_mm=INTO if depth is None else depth)


def along_axis_or_round(angle_deg, tol=AXIS_TOL_DEG):
    return angle_deg <= tol or angle_deg >= 90. - tol


def splits(a, b, inner):
    cuts = [a] + [t for t in sorted(inner) if a + 1e-9 < t < b - 1e-9] + [b]
    return list(zip(cuts, cuts[1:]))


def nearest_out(ts, a, b, lo, hi):
    below = [t for t in ts if t <= a + 1e-9]
    above = [t for t in ts if t >= b - 1e-9]
    return (max(below) if below else lo, min(above) if above else hi)



def seen(rt, dup, face, point, plane):
    box = dup.GetBoundingBox(True)
    reach = box.Diagonal.Length + point.DistanceTo(box.Center) + 10.
    line = rt.Geometry.LineCurve(point - plane.ZAxis * reach, point + plane.ZAxis * reach)
    ok, overlaps, pts = rt.Geometry.Intersect.Intersection.CurveBrep(line, dup, CAD_TOL)
    hits = [q for q in (pts or []) if pr.toward(cv.normal_at(face, q), q, plane)] if ok else []
    return min(hits, key=lambda q: q.DistanceTo(point)) if hits else None


def zone_centre(rt, dup, face, region, plane, no):
    amp = rt.Geometry.AreaMassProperties.Compute(region)
    c = seen(rt, dup, face, amp.Centroid, plane)
    need(c is not None, '第 {} 个分区：分区中心沿分区曲线所在平面的法向投不到所选面上（分区须画在所选面的正前方）'.format(no))
    pts = [seen(rt, dup, face, region.PointAt(region.Domain.ParameterAt(i / float(SAMPLES))), plane) for i in range(SAMPLES)]
    return c, cv.normal_at(face, c), [q for q in pts if q is not None]


def zone_bases(rt, face, dup, full, c, rib_dir, spacing, width, pts):
    spine, sc, length = cv.spine_through(rt, full, c, rib_dir)
    need(length / spacing < 400, '分区：截面线过长或分区筋间距过小（超过 400 根筋）')
    closed = spine.IsClosed
    box = dup.GetBoundingBox(True)
    box.Inflate(width)
    found = []
    for s in cv.spine_positions(sc, length, spacing, closed, width / 2):
        p, d = cv.spine_base(rt, face, spine, s)
        side = [(q - p) * d for q in pts]
        if box.Contains(p) and side and min(side) < 0 < max(side):
            found.append((signed_offset(s, sc, length, closed), p, d))
    lines, out, covered = [], [], []
    for off, p, d in sorted(found, key=lambda r: cv.wrapped(r[0], length, closed)):
        near = [l for o, l in lines if cv.wrapped(off - o, length, closed) > spacing / 2
                and l.ClosestPoint(p)[0] and l.PointAt(l.ClosestPoint(p)[1]).DistanceTo(p) < spacing / 2]
        if near:
            covered.append(off)
            continue
        line = cv.through(cv.plane_cut(rt, full, rt.Geometry.Plane(p, d)), p)
        if line is not None:
            lines.append((off, line))
        out.append((off, p, d))
    return sorted(out, key=lambda r: r[0]), sorted(covered)


def reseamed(rt, curve, regs, face):
    sts = pr.curve_stretches(rt, curve, regs, face)
    if not curve.IsClosed or not sts:
        return curve
    lo, hi = curve.Domain.T0, curve.Domain.T1
    nxt = sts[1][0] if len(sts) > 1 else sts[0][0] + (hi - lo)
    t = (sts[0][1] + nxt) / 2
    t = t - (hi - lo) if t > hi else t
    need(curve.ChangeClosedCurveSeam(t), '分区筋：闭合筋线换接缝失败')
    return curve


def revolution_axis(rt, face):
    srf = face.UnderlyingSurface()
    ok, cyl = srf.TryGetCylinder(CAD_TOL)
    if ok:
        return rt.Geometry.Vector3d(cyl.Axis)
    ok, cone = srf.TryGetCone(CAD_TOL)
    return rt.Geometry.Vector3d(cone.Axis) if ok else None


def check_revolution(rt, axis, n, rib_dir, no, fam):
    if axis is None:
        return
    m = axis - (axis * n) * n
    if not m.Unitize():
        return
    a = crossing_angle(rib_dir, m)
    need(along_axis_or_round(a), '第 {} 个分区（{} 向）：圆柱 / 锥面上的分区筋只能沿轴向（母线）或环向，当前与母线夹角 {:.1f}°；'
         '斜向筋在这类曲面上应沿螺旋线（测地线）布置，截面平面法做不到（请把分区方向角调到与母线平行或垂直）'.format(no, fam, a))


def inside_ribs(rt, part, face, dup, full, regs, zspec, angle, zs):
    out, rows = [], []
    axis = revolution_axis(rt, face)
    for k, (region, plane) in enumerate(regs):
        no = k + 1
        z_angle, spacing, grid, own = zspec.zone(no)
        zk = zspec.sized(no, zs)
        c, n, pts = zone_centre(rt, dup, face, region, plane, no)
        before, covered = len(out), {}
        for fam, turn in (('Z', 0.), ('Y', 90.))[:2 if grid else 1]:
            rib_dir = cv.family_direction(rt, n, angle + z_angle + turn, False)
            check_revolution(rt, axis, n, rib_dir, no, fam)
            same = []
            bases, skipped = zone_bases(rt, face, dup, full, c, rib_dir, spacing, zk.width, pts)
            if skipped:
                covered[fam] = skipped
            for off, p, d in bases:
                for piece in cv.rib_rows(rt, part, face, dup, full, (off, p, d), zk, '{}{}'.format(fam, no)):
                    if piece['status'] != 'OK' or pr.on_any(piece['core'], same):
                        continue
                    same.append(piece['core'])
                    curve = reseamed(rt, piece['curve'].ToNurbsCurve(), [(region, plane)], face)
                    dd = rt.Geometry.Vector3d(d)
                    dd.Unitize()
                    for a, b in pr.curve_stretches(rt, curve, [(region, plane)], face):
                        core = curve.Trim(a, b)
                        need(core is not None, '分区筋截取失败')
                        out.append(dict(zone=no, fam=fam, off=off, piece=piece, curve=curve, a=a, b=b, core=core, o=p, d=dd,
                                        half=zk.width / 2, height=zk.height, kind='ZONE',
                                        name='{}{}[{:+.1f}]'.format(fam, no, off)))
        need(len(out) > before, '第 {} 个分区内没有可以布的筋（分区太小、不在所选面上，或间距 {:g} mm 太大）'.format(no, spacing))
        rows.append(dict(zone=no, angle_deg=angle + z_angle, spacing_mm=spacing, grid=grid, own=own, lines=len(out) - before,
                         width_mm=zk.width, height_mm=zk.height, own_size=zk is not zs,
                         centre=[c.X, c.Y, c.Z], positions_covered=covered))
    return out, rows


def main_targets(rt, rows):
    out = []
    for r in rows:
        d = rt.Geometry.Vector3d(r['D'])
        d.Unitize()
        out.append(dict(name=r['rib'], core=r['core'], o=r['plane'].Origin, d=d, kind='MAIN', ends=r['ends'],
                        half=r.get('width_measured_mm', r['spec'].width) / 2, height=r['spec'].height))
    return out


def on_core(target, point):
    core = target['core']
    ok, t = core.ClosestPoint(point)
    return ok and core.PointAt(t).DistanceTo(point) < 10 * pr.ON_FACE


def ends_here(rt, target, point):
    ends = target.get('ends') or []
    pts = [target['core'].PointAtStart, target['core'].PointAtEnd]
    return any(e == 'ZONE' and q.DistanceTo(point) < 10 * pr.ON_FACE for e, q in zip(ends, pts))


def zone_rows(rt, st, targets, zs, start):
    curve, piece = st['curve'], st['piece']
    lo, hi = curve.Domain.T0, curve.Domain.T1
    xs, angles = {}, {}
    joined = [False, False]
    for tgt in targets:
        hits = rt.Geometry.Intersect.Intersection.CurveCurve(curve, tgt['core'], pr.ON_FACE, pr.ON_FACE)
        for i in range(hits.Count if hits is not None else 0):
            if hits[i].IsOverlap:
                if tgt['kind'] == 'MAIN':
                    o = hits[i].OverlapA
                    joined[0] |= o.Max <= st['a'] + 1e-9 and on_core(tgt, curve.PointAt(st['a']))
                    joined[1] |= o.Min >= st['b'] - 1e-9 and on_core(tgt, curve.PointAt(st['b']))
                continue
            if tgt['kind'] == 'MAIN' and ends_here(rt, tgt, hits[i].PointA):
                continue
            xs[hits[i].ParameterA] = tgt
            angles[hits[i].ParameterA] = crossing_angle(curve.TangentAt(hits[i].ParameterA), tgt['core'].TangentAt(hits[i].ParameterB))
    a, b = nearest_out(list(xs), st['a'], st['b'], lo, hi)
    a, b = st['a'] if joined[0] else a, st['b'] if joined[1] else b
    inner = [t for t, tgt in xs.items() if tgt['kind'] == 'MAIN' and st['a'] + 1e-9 < t < st['b'] - 1e-9]
    for t in [x for x in (a, b) if x in xs] + inner:
        need(angles[t] >= MIN_CROSSING_DEG, '{}{} 的分区筋与 {} 几乎平行地相交（夹角 {:.1f}°，小于 {:g}°），在侧壁处截断不可靠；'
             '请换一个分区方向或间距'.format(st['fam'], st['zone'], xs[t]['name'], angles[t], MIN_CROSSING_DEG))
    own = piece['ends'] or ['RING', 'RING']
    core = piece['core']
    rows = []
    for s, e in splits(a, b, inner):
        kinds = [xs[s]['kind'] if s in xs else 'MAIN' if joined[0] and s == st['a'] else own[0] if s <= lo + 1e-9 else 'OPEN',
                 xs[e]['kind'] if e in xs else 'MAIN' if joined[1] and e == st['b'] else own[1] if e >= hi - 1e-9 else 'OPEN']
        mid = (s + e) / 2
        on = [s in xs, e in xs]
        far = [o and zs.height > xs[t]['height'] + part_ribs.TALLER for o, t in zip(on, (s, e))]
        cuts = [into(pr.wall_cut(rt, curve, t, mid, xs[t], f)) if o else None
                for o, t, f in zip(on, (s, e), far)]
        half = [xs[t]['half'] if o else 0. for o, t in zip(on, (s, e))]
        s_c, e_c = s, e
        if far[0]:
            s = pr.past(rt, curve, s, False, half[0] + 1.)
        if far[1]:
            e = pr.past(rt, curve, e, True, half[1] + 1.)
        sub = curve.Trim(s, e) if (s > lo + 1e-9 or e < hi - 1e-9) else curve.DuplicateCurve()
        need(sub is not None, '分区筋截取失败')
        if curve.IsClosed and s_c <= lo + 1e-9 and e_c >= hi - 1e-9:
            core_sub, kinds = core.DuplicateCurve(), []
        else:
            ca, cb = core.ClosestPoint(curve.PointAt(s_c))[1], core.ClosestPoint(curve.PointAt(e_c))[1]
            if cb - ca < 1e-9:
                continue
            whole = ca <= core.Domain.T0 + 1e-9 and cb >= core.Domain.T1 - 1e-9
            core_sub = core.DuplicateCurve() if whole else core.Trim(ca, cb)
            need(core_sub is not None, '分区筋截取失败')
        clear = core_sub.GetLength() - half[0] - half[1]
        rows.append(dict(rib='{}{}.{}'.format(st['fam'], st['zone'], start + len(rows) + 1), zone=st['zone'], ends=kinds,
                         face_length_mm=sub.GetLength(), exposed_length_mm=core_sub.GetLength(), clear_length_mm=clear,
                         plane=piece['plane'], D=st['d'], core=core_sub, curve=sub, cuts=cuts,
                         through=[k for k, f in zip(('start', 'end'), far) if f], line=('{}{}'.format(st['fam'], st['zone']), st['off']),
                         status='OK' if clear >= zs.min_length else 'DROPPED_TOO_SHORT'))
    return rows


def crossing_family(rt, kept):
    groups = {}
    for r in kept:
        groups.setdefault(r['line'][0], []).append(r)
    for fam, rows in groups.items():
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if a['line'][1] == b['line'][1]:
                    continue
                hits = rt.Geometry.Intersect.Intersection.CurveCurve(a['core'], b['core'], pr.ON_FACE, pr.ON_FACE)
                need(hits is None or hits.Count == 0,
                     '分区 {} 的同向分区筋在曲面上互相交叉（{} 与 {}；截面平面不平行，如圆柱上的斜向分区筋），请换一个分区方向'.format(
                         fam, a['rib'], b['rib']))


def checked_volume(rt, base, v_base, actual, rows, vol):
    quick = cv.quick_volume_check(rt, base, v_base, [r['solid'] for r in rows], vol)
    if quick is not None and abs(actual - quick) / actual <= 1e-6:
        return quick, 'UNION_MINUS_INTERSECTION'
    tagged = [dict(r, rib=('A' if r['line'][0][0] == 'Z' else 'B') + r['rib']) for r in rows]
    fam = cv.family_volume_check(rt, base, tagged, vol)
    if fam is not None and abs(actual - fam) / actual <= 1e-6:
        return fam, 'FAMILY_UNION_PLUS_DIFFERENCES'
    try:
        expected, _, note = cv.volume_check(rt, base, v_base, rows, vol, cv.boxes_touch, same_family=True)
    except AttributeError:
        raise part_ribs.RibError('分区筋体积校核失败：Rhino 对两根分区筋的校核并集给出无法计算体积的实体；请换一个分区方向或间距')
    return expected, note


def numbered(rt, part, face, kept, spec, first_no):
    for i, r in enumerate(kept):
        r['no'] = first_no + i
        w, h = r['spec'].width, r['spec'].height
        for n, ow, oh in spec.sizes:
            if n == r['no']:
                w, h = ow or w, oh or h
        if (w, h) == (r['spec'].width, r['spec'].height):
            continue
        own = replace(r['spec'], width=w, height=h)
        cv.seat(rt, part, face, r, own)
        r.update(spec=own, resized=True)
        need(not r['seat']['seat_points_outside_material'],
             '第 {} 根筋（{}）改为筋厚 {:g}、筋高 {:g} 后悬空于孔或边缘之外，请减小筋厚'.format(r['no'], r['rib'], own.width, own.height))
    part_ribs.parallel_gaps(kept, '分区筋尺寸')


def build_zones_curved(rt, part, face_index, spec, zones, zspec, paths=(), keepout=(), preview=False):
    need(zones, '没有分区曲线')
    need(not [c for c in (paths or []) if c is not None], '曲面上的分区布局暂不能与局部筋同时使用')
    need(zspec.join == 1, '曲面上的分区布局目前只支持“延伸到主筋”连接（连接方式 1）；边框筋暂只支持平面')
    zspec.check_count(len(zones))
    face = part.Faces[face_index]
    regs = cv.keepout_regions(rt, zones, '分区')
    resolved, _ = cv.resolved_angle(rt, part, face_index, spec)
    zs = part_ribs.rib_spec(resolved, False)
    pz.check_spacing(zspec, len(zones), zs.width)
    dup, p0, n0 = cv.start_point(rt, face)
    full = rt.Geometry.Brep.CreateFromSurface(face.UnderlyingSurface().Duplicate())
    stretches, per_zone = inside_ribs(rt, part, face, dup, full, regs, zspec, resolved.angle, zs)
    main_rows = []
    base, report, solids = cv.build_any(rt, part, face_index, spec, keepout=list(keepout) + list(zones), preview=preview,
                                        stops=stretches, rows_out=main_rows)
    mains = main_targets(rt, main_rows)
    rows = []
    for st in stretches:
        others = [o for o in stretches if o['zone'] != st['zone']]
        rows += zone_rows(rt, st, mains + others, zspec.sized(st['zone'], zs), len(rows))
    kept = [r for r in rows if r['status'] == 'OK']
    need(kept, '分区内没有可以生成的分区筋（全部过短）')
    for r in kept:
        r['spec'] = zspec.sized(r['zone'], zs)
        cv.seat(rt, part, face, r, r['spec'])
        if r['seat']['seat_points_outside_material']:
            r['status'] = 'REJECTED_OVERHANG'
    kept = [r for r in kept if r['status'] == 'OK']
    need(kept, '分区筋全部悬空于孔或边缘之外')
    crossing_family(rt, kept)
    numbered(rt, part, face, kept, spec, part_ribs.rib_count(report) + 1)
    last_no = kept[-1]['no']
    kept, gone = part_ribs.drop_removed(kept, spec, '分区筋')
    ends = [k for r in kept for k in r['ends']]
    main_ends = [e for r in main_rows for e in r['ends']]
    row = dict(regions=len(regs), join=pz.JOINS[zspec.join], route='CURVED_SECTION_PLANE',
               angle_deg=resolved.angle + zspec.angle, spacing_mm=zspec.spacing, grid=zspec.grid, per_zone=per_zone,
               width_mm=zspec.width or zs.width, height_mm=zspec.height or zs.height,
               own_settings=[z['zone'] for z in per_zone if z['own']], zone_lines=len(stretches),
               main_ends_on_zone_ribs=main_ends.count('ZONE'), main_ends_at_zone_boundary=main_ends.count('KEEPOUT'),
               zone_ends_on_main_ribs=ends.count('MAIN'), zone_ends_on_other_zones=ends.count('ZONE'),
               ribs_built=len(kept), wall_ends=ends.count('WALL'), open_ends=ends.count('OPEN'),
               dropped=[r['rib'] for r in rows if r['status'] == 'DROPPED_TOO_SHORT'],
               rejected=[r['rib'] for r in rows if r['status'] == 'REJECTED_OVERHANG'],
               removed=[dict(no=r['no'], rib=r['rib']) for r in gone])
    entries = [dict(rib=r['rib'], no=r['no'], width_mm=r['spec'].width, height_mm=r['spec'].height, ends=r['ends'],
                    exposed_length_mm=r['exposed_length_mm'], through=r['through'], **cv.core_location(r)) for r in kept]
    report = dict(report, last_no=last_no, removed=list(report.get('removed') or []) + row['removed'])
    if preview:
        report['ribs'] = list(report['ribs']) + entries
        report['ribs_built'] = report.get('ribs_built', 0) + len(kept)
        return None, dict(report, zones=row), list(solids) + [r['core'] for r in kept]
    zone_solids = []
    for r in kept:
        solid = cv.rib_solid(rt, face, r, r['spec'])
        for cut in r['cuts']:
            if cut:
                solid = part_ribs_surface_paths.cut_at_wall(rt, solid, cut, r['rib'], cv.local_reach(r))
        r['solid'] = solid
        zone_solids.append(solid)
    result, union_note = cv.united_deferred(rt, base, kept, '分区筋')
    vol = lambda b: part_ribs.volume(rt, b)
    v_base, actual = vol(base), vol(result)
    expected, note = checked_volume(rt, base, v_base, actual, kept, vol)
    err = abs(actual - expected) / actual
    for e, r in zip(entries, kept):
        e.update(depth_mm=r['depth'], sag_mm=r['sag_mm'], max_tilt_deg=r['max_tilt_deg'], width_measured_mm=r['width_measured_mm'])
    report['ribs'] = list(report['ribs']) + entries
    report.update(result_volume_mm3=actual, result_is_solid=bool(result.IsSolid), result_valid=bool(result.IsValid),
                  naked_edges=sum(1 for e in result.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked))
    row.update(base_volume_mm3=v_base, result_volume_mm3=actual, expected_volume_mm3=expected, volume_relative_error=err,
               volume_check=note, union=union_note, top_probes=cv.top_probes(rt, result, face, kept, spec, base, zone_solids),
               through_ends=sum(len(r['through']) for r in kept), max_tilt_deg=max(r['max_tilt_deg'] for r in kept),
               resized=[dict(no=r['no'], rib=r['rib'], width_mm=r['spec'].width, height_mm=r['spec'].height)
                        for r in kept if r.get('resized')])
    report['zones'] = row
    need(err <= 1e-6, '分区筋合并后体积校核不通过（相对误差 {:.2e}）'.format(err))
    part_ribs.probes_hold(row['top_probes'], '分区筋')
    return result, report, list(solids) + zone_solids
