from experiments import part_ribs, part_ribs_curved as cv
from experiments.part_ribs import CAD_TOL, need, inside

SEAT_SAMPLES = 24  # points round each ring checked for material below its outline (as part_ribs.add_hole_rings)
ON_FACE = .01      # mm: an outline point this close to the trimmed face lies on it


def loop_side(rt, face, dup, curve, t):
    """(point, normal, unit vector in the face's tangent plane pointing away from the face across the loop at t)."""
    m = curve.PointAt(t)
    n = cv.normal_at(face, m)
    side = rt.Geometry.Vector3d.CrossProduct(curve.TangentAt(t), n)
    need(side.Unitize(), '孔边方向求取失败')
    step = .2
    if dup.ClosestPoint(m + side * step).DistanceTo(m + side * step) < step / 2:
        side = -side
    return m, n, side


def is_through_hole(rt, part, face, dup, curve, spec, samples=8):
    """No material just inside the loop (on its open side) just below the face, all the way round."""
    d = curve.Domain
    for i in range(samples):
        m, n, side = loop_side(rt, face, dup, curve, d.ParameterAt((i + .5) / samples))
        if inside(rt, part, m + side * .5 - n * (spec.embed / 2)):
            return False
    return True


def outline(rt, face, dup, curve, width):
    """The loop offset on the face's surface by width, away from the hole: the closed curve of the two signs whose
    points lie on the trimmed face; None when neither does (the offset leaves the face or breaks up)."""
    for sign in (1., -1.):
        out = curve.OffsetOnSurface(face, sign * width, CAD_TOL)
        if out is None or len(out) != 1 or not out[0].IsClosed:
            continue
        c = out[0]
        ts = c.DivideByCount(40, True)
        if ts is not None and all(dup.ClosestPoint(c.PointAt(t)).DistanceTo(c.PointAt(t)) < ON_FACE for t in ts):
            return c
    return None


def seated(rt, part, face, outer, spec):
    """Points on the outline, just below the face: how many are not in the part (the ring would hang over an edge)."""
    d = outer.Domain
    bad = 0
    for i in range(SEAT_SAMPLES):
        q = outer.PointAt(d.ParameterAt((i + .5) / SEAT_SAMPLES))
        bad += not inside(rt, part, q - cv.normal_at(face, q) * (spec.embed / 2))
    return bad


def bands(rt, dup, loops, outers):
    """{k: band face (a one-face Brep)} for each hole k: the fragment of the face, split by all outlines, whose
    boundary runs along both loop k and its outline."""
    import System
    split = dup.Faces[0].Split(System.Array[rt.Geometry.Curve](list(outers.values())), CAD_TOL)
    need(split is not None and split.IsValid, '孔边环：沿环外轮廓切分曲面失败')
    near = lambda c, m: c.PointAt(c.ClosestPoint(m)[1]).DistanceTo(m) < ON_FACE
    out = {}
    for f in split.Faces:
        fb = f.DuplicateFace(False)
        mids = [e.PointAt(e.Domain.Mid) for e in fb.Edges if e.Valence == rt.Geometry.EdgeAdjacency.Naked]
        for k, o in outers.items():
            if any(near(loops[k], m) for m in mids) and any(near(o, m) for m in mids):
                need(k not in out, '孔边环：第 {} 个孔的环带不唯一'.format(k + 1))
                out[k] = fb
    return out


def slab_for(rt, face, spec, slabs):
    """The common-top slab for the rib height (made once, kept in slabs as (slab, how far below the face it reaches)):
    the ribs' network slab (part_ribs_curved.network_united), from the face offset by -embed to +height."""
    if spec.height not in slabs:
        reach = spec.embed
        slabs[spec.height] = (cv.common_top_slab(rt, face, spec.height, reach), reach)
    return slabs[spec.height][0]


def ring_solid(rt, face, band, curve, spec, width, slab):
    """The band offset along the face normal 2 mm past the height, clipped to the common-top slab (a closed solid
    standing on the band); checked by a point in the ring's middle above the face (inside) and one below it (outside)."""
    tall = rt.Geometry.Brep.CreateFromOffsetFace(band.Faces[0], spec.height + 2., CAD_TOL, False, True)
    need(tall is not None and tall.IsValid and tall.IsSolid, '孔边环实体构造失败（曲率半径可能小于筋高）')
    out = rt.Geometry.Brep.CreateBooleanIntersection(tall, slab, CAD_TOL)
    need(out is not None and len(out) == 1 and out[0].IsValid and out[0].IsSolid,
         '孔边环裁到公共筋顶失败（得到 {} 块）'.format(0 if out is None else len(out)))
    solid = out[0]
    if solid.SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        solid.Flip()
    m, n, side = loop_side(rt, face, band, curve, curve.Domain.Mid)
    q = band.ClosestPoint(m - side * (width / 2))  # on the band, half way across the ring
    n = cv.normal_at(face, q)
    need(solid.IsPointInside(q + n * (spec.height / 2), CAD_TOL, True) and
         not solid.IsPointInside(q - n * .5, CAD_TOL, False), '孔边环实体方向不对')
    return solid


def face_again(rt, before, united):
    """Index of the face of united that is what is left of the face before: the most of its interior sample points
    (a 15 x 15 grid of its domain) lying on it, with the same outward normal."""
    du, dv = before.Domain(0), before.Domain(1)
    pts = []
    for i in range(1, 16):
        for j in range(1, 16):
            u, v = du.ParameterAt(i / 16.), dv.ParameterAt(j / 16.)
            if before.IsPointOnFace(u, v) == rt.Geometry.PointFaceRelation.Interior:
                pts.append((before.PointAt(u, v), cv.normal_uv(before, u, v)))
    best = None
    for f in united.Faces:
        hits = 0
        for p, n in pts:
            ok, u, v = f.ClosestPoint(p)
            hits += (ok and f.PointAt(u, v).DistanceTo(p) < CAD_TOL and
                     f.IsPointOnFace(u, v) == rt.Geometry.PointFaceRelation.Interior and cv.normal_uv(f, u, v) * n > .999)
        if hits and (best is None or hits > best[0]):
            best = (hits, f.FaceIndex)
    need(best is not None, '加孔环后找不到原来的面')
    return best[1]


def add_hole_rings(rt, part, face_index, spec, slabs=None):
    """(part with rings, index of the chosen face in it, report, ring solids); the report as part_ribs.add_hole_rings'
    (loops, rings_built, feature_feet, rejected, result volume). slabs: a dict that receives the common-top slab used
    ({height: (slab, reach below the face)}), for the ribs (part_ribs_curved.build)."""
    slabs = {} if slabs is None else slabs
    face = part.Faces[face_index]
    dup = face.DuplicateFace(False)
    width = spec.ring_width or spec.width
    loops = [l.To3dCurve() for l in face.Loops if l.LoopType == rt.Geometry.BrepLoopType.Inner]
    rows, outers = [], {}
    for k, curve in enumerate(loops):
        row = dict(loop=k, length_mm=curve.GetLength())
        rows.append(row)
        if not is_through_hole(rt, part, face, dup, curve, spec):
            row['status'] = 'FEATURE_FOOT'  # foot of a boss standing on the face: no ring
            continue
        o = outline(rt, face, dup, curve, width)
        if o is None:
            row.update(status='REJECTED_OVERHANG', why='OUTLINE_OFF_FACE')  # this hole is just avoided
            continue
        bad = seated(rt, part, face, o, spec)
        if bad:
            row.update(status='REJECTED_OVERHANG', seat_points_outside_material=bad)
            continue
        outers[k] = o
    for k in sorted(outers):  # two rings meeting: neither (their outlines would cut each other's band)
        for j in sorted(outers):
            if j > k and k in outers and j in outers:
                hits = rt.Geometry.Intersect.Intersection.CurveCurve(outers[k], outers[j], CAD_TOL, CAD_TOL)
                if hits is not None and hits.Count:
                    for x in (k, j):
                        rows[x].update(status='REJECTED_OVERHANG', why='RINGS_MEET')
                    outers.pop(k), outers.pop(j)
    made = {}
    if outers:
        got = bands(rt, dup, loops, outers)
        for k in sorted(outers):
            if k not in got:
                rows[k].update(status='REJECTED_OVERHANG', why='NO_BAND')
                continue
            made[k] = ring_solid(rt, face, got[k], loops[k], spec, width, slab_for(rt, face, spec, slabs))
            rows[k].update(status='OK', ring_area_mm2=rt.Geometry.AreaMassProperties.Compute(got[k]).Area)
    united, how = (united_rings(rt, part, face_index, dup, loops, outers, made, rows) if made else (part, None))
    solids = [made[k] for k in sorted(made) if rows[k]['status'] == 'OK']
    report = dict(width_mm=width, loops=rows, rings_built=len(solids), union=how,
                  feature_feet=sum(1 for r in rows if r['status'] == 'FEATURE_FOOT'),
                  rejected=sum(1 for r in rows if r['status'] in ('REJECTED_OVERHANG', 'UNION_FAILED')),
                  union_failed=sum(1 for r in rows if r['status'] == 'UNION_FAILED'))
    if not solids:
        return part, face_index, report, []
    need(united.IsValid and united.IsSolid, '孔边环与零件并集没有得到单一实体')
    report.update(result_volume_mm3=part_ribs.volume(rt, united))
    return united, face_again(rt, face, united), report, solids


def on_surface(rt, f, dup):
    """Face f's middle lies on the rib face's surface (dup: the rib face alone): the ring's foot."""
    p = f.PointAt(f.Domain(0).Mid, f.Domain(1).Mid)
    return dup.ClosestPoint(p).DistanceTo(p) < 10 * CAD_TOL


def joined(rt, part, fi, dup, loop, outer, ring):
    """part with the ring put on by joining (module doc), or None: face fi split by the outline, the band (the fragment
    on the surface whose edges run along both the hole loop and the outline) taken out, the ring's faces other than its
    foot joined in; one valid closed solid, else None."""
    import System
    split = part.Faces[fi].Split(System.Array[rt.Geometry.Curve]([outer]), CAD_TOL)
    if split is None:
        return None
    split = split.DuplicateBrep()
    near = lambda c, m: c.PointAt(c.ClosestPoint(m)[1]).DistanceTo(m) < ON_FACE
    band = []
    for f in split.Faces:
        mids = [split.Edges[i].PointAt(split.Edges[i].Domain.Mid) for i in f.AdjacentEdges()]
        if any(near(loop, m) for m in mids) and any(near(outer, m) for m in mids) and on_surface(rt, f, dup):
            band.append(f.FaceIndex)
    if len(band) != 1:
        return None
    split.Faces.RemoveAt(band[0])
    keep = [f.FaceIndex for f in ring.Faces if not on_surface(rt, f, dup)]
    if len(keep) != ring.Faces.Count - 1:
        return None
    out = rt.Geometry.Brep.JoinBreps([split, ring.DuplicateSubBrep(System.Array[System.Int32](keep))], CAD_TOL)
    if out is None or len(out) != 1 or not out[0].IsValid or not out[0].IsSolid:
        return None
    if out[0].SolidOrientation == rt.Geometry.BrepSolidOrientation.Inward:
        out[0].Flip()
    return out[0]


def united_rings(rt, part, face_index, dup, loops, outers, made, rows):
    """(part with the ring solids made {hole: solid}, how): one ring after another, joined (joined), else united by a
    Boolean in either input order; a ring that still fails is left out (its row UNION_FAILED: the hole keeps the
    clearance only). how: 'JOINED', with the rings that took the Boolean listed."""
    cur, fi, boolean = part, face_index, []
    for k in sorted(made):
        out = joined(rt, cur, fi, dup, loops[k], outers[k], made[k])
        if out is None:
            for pair in ([cur, made[k]], [made[k], cur]):
                u = rt.Geometry.Brep.CreateBooleanUnion(pair, CAD_TOL)
                if cv.good_union(rt, u):
                    out = u[0]
                    boolean.append(k)
                    break
        if out is None:
            rows[k].update(status='UNION_FAILED')
            continue
        fi = face_again(rt, cur.Faces[fi], out)
        cur = out
    return cur, 'JOINED' + (' (Boolean: {})'.format(','.join(str(k + 1) for k in boolean)) if boolean else '')
