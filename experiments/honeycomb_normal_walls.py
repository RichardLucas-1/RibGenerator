"""Rhino build of the honeycomb shell model on a regular curved surface (honeycomb_surface): constant core height, core
walls / band / hole walls ruled along the surface normals.

Every plan edge of the layout (wall, band piece, hole wall piece) is mapped once to a curve on the bottom sheet and one
on the top sheet, sampled at the same plan points. The same two curves split the sheets into the cells and bound the
ruled strip, so sheets and strips meet edge to edge; strips of neighbouring edges share the straight normal at their
common point. Sheets:
- cylinder, sphere: exact surfaces (radius +- offset);
- paraboloid reference: exact (a biquadratic polynomial patch, no pole); its offset is not a paraboloid and is
  interpolated through a grid of exact offset points (error measured by check);
Normals of both sheets point up. Every Rhino-touching function takes the Rhino module first.
"""
import math

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_holes as hh
from experiments import honeycomb_layout as hl
from experiments import honeycomb_surface as su

TOL = 1e-4
SAMPLES = 24              # intervals per plan edge
GRID = 41                 # grid points per direction of an interpolated paraboloid offset
AREA_TOL = 1e-4
WALL_TOL = 1e-5
DIST_TOL = 1e-4           # sheets, curve ends and edges against the exact surface (mm)
HEIGHT_TOL = 1e-3
ANGLE_TOL_DEG = .1


def need(ok, message):
    if not ok:
        raise hl.LayoutError(message)


def p3(rt, p):
    return rt.Geometry.Point3d(*p)


def curve_through(rt, pts, t0, t1):
    """Curve through exact 3D points: a line when they are collinear, else a cubic with the given end tangents and
    uniform knots (so the two curves of a strip have the same parameter at the same plan point)."""
    rg = rt.Geometry
    a, b = pts[0], pts[-1]
    d = [y - x for x, y in zip(a, b)]
    L = math.sqrt(sum(x * x for x in d))
    sag = 0.
    for p in pts[1:-1]:
        v = [y - x for x, y in zip(a, p)]
        t = sum(x * y for x, y in zip(v, d)) / (L * L)
        sag = max(sag, math.sqrt(sum((x - t * y) ** 2 for x, y in zip(v, d))))
    if sag <= 1e-9:
        return rg.LineCurve(p3(rt, a), p3(rt, b))
    return rg.Curve.CreateInterpolatedCurve([p3(rt, p) for p in pts], 3, rg.CurveKnotStyle.Uniform,
                                            rg.Vector3d(*t0), rg.Vector3d(*t1))


class Mapped:
    """Bottom and top curves of every plan edge (one pair per edge, shared by sheets and strips)."""

    def __init__(self, rt, shape, holes, surf):
        self.rt, self.shape, self.holes, self.surf = rt, shape, holes, surf
        self.cache = {}

    def canonical(self, e):
        if e[0] == 'line':
            p, q = sorted((e[1], e[2]))
            return ('line', p, q)
        if e[0] == 'hole':
            return ('hole', e[1], min(e[2], e[3]), max(e[2], e[3]))
        return e

    def key(self, e):
        if e[0] == 'line':
            return ('line',) + tuple(sorted((e[1], e[2])))
        if e[0] == 'hole':
            return ('hole',) + hh.norm(e)
        return ('arc',) + hb.arc_key(e)

    def points(self, e, n=SAMPLES):
        return su.edge_points(self.shape, self.holes, self.canonical(e), n)

    def curve(self, pts, w):
        return curve_through(self.rt, [self.surf.point(x, y, w) for x, y in pts], self.plan_tangent(pts, w, 0),
                             self.plan_tangent(pts, w, -1))

    def plan_tangent(self, pts, w, end):
        """Tangent of the mapped curve at its start (end = 0) or end (-1): fourth-order one-sided difference on the
        equally spaced plan points."""
        P = [self.surf.point(x, y, w) for x, y in (pts[:5] if end == 0 else pts[-5:][::-1])]
        c = (-25 / 12, 4., -3., 4 / 3, -.25)
        t = [sum(k * p[i] for k, p in zip(c, P)) for i in range(3)]
        return tuple(t) if end == 0 else tuple(-x for x in t)

    def pair(self, e):
        k = self.key(e)
        if k not in self.cache:
            pts = self.points(e)
            self.cache[k] = (self.curve(pts, self.surf.w_bottom), self.curve(pts, self.surf.w_top), pts)
        return self.cache[k]


def plan_box(shape, margin):
    return (-margin, -margin, shape.a + margin, shape.b + margin)


def sheet_patch(rt, surf, shape, w, margin=8.):
    """Brep of the sheet surface at distance w, a bit larger than the panel, normal up."""
    rg = rt.Geometry
    x0, y0, x1, y1 = plan_box(shape, margin)
    cx, cy = surf.c
    if surf.kind == 'cylinder':
        along, across = ((x0, x1), (y0 - cy, y1 - cy)) if surf.axis == 'x' else ((y0, y1), (x0 - cx, x1 - cx))
        m = [(across[0] + (across[1] - across[0]) * f) for f in (0., .5, 1.)]
        # exact points of the directrix arc at `along[0]`
        at = lambda v: surf.point(along[0], cy + v, w) if surf.axis == 'x' else surf.point(cx + v, along[0], w)
        arc = rg.ArcCurve(rg.Arc(*[p3(rt, at(v)) for v in m]))
        d = rg.Vector3d(along[1] - along[0], 0, 0) if surf.axis == 'x' else rg.Vector3d(0, along[1] - along[0], 0)
        brep = rg.Surface.CreateExtrusion(arc, d).ToBrep()
    elif surf.kind == 'sphere':
        R = surf.size + surf.sg * w
        cz = surf.z0 - surf.sg * surf.size
        # poles on the world X axis: no pole and no seam inside the panel (as honeycomb_curved_sheets.patch)
        sphere = rg.Sphere(rg.Plane(rg.Point3d(cx, cy, cz), rg.Vector3d.YAxis, rg.Vector3d.ZAxis), R)
        full = rg.NurbsSurface.CreateFromSphere(sphere)
        ok, u, v = full.ClosestPoint(rg.Point3d(cx, cy, cz + surf.sg * R))
        need(ok, '球面上找不到面板中心')
        s = max(math.dist(surf.c, p) for p in ((0., 0.), (shape.a, shape.b))) if shape.kind != 'circle' else shape.a / 2
        # the NURBS circle's parameter runs at 0.9 .. 1.17 x the angle; a fixed extra margin made a huge patch at large R
        span = min(1.25 * (s + margin) / surf.size, math.pi / 2 - .01)
        part = full.Trim(rg.Interval(u - span, u + span), rg.Interval(v - span, v + span))
        for k in (0, 1):       # domains in mm, not radians: at R 1e5 the split lost cells (runs 20261124T174923Z and 181709Z_surface_shell)
            part.SetDomain(k, rg.Interval(0., 2 * span * R))
        brep = part.ToBrep()
    else:
        s = max(math.dist(surf.c, p) for p in ((0., 0.), (shape.a, shape.b))) if shape.kind != 'circle' else shape.a / 2
        L = surf.rho(s + margin)
        F = surf.size
        if w == 0.:
            ns = rg.NurbsSurface.Create(3, False, 3, 3, 3, 3)
            X, X2 = (-L, 0., L), (L * L, -L * L, L * L)       # Bezier coefficients of x and x^2 on [-L, L]
            for i in range(3):
                for j in range(3):
                    z = surf.z0 - surf.sg * (X2[i] + X2[j]) / (4 * F)
                    ns.Points.SetPoint(i, j, rg.Point3d(cx + X[i], cy + X[j], z), 1.)
            for k in range(4):
                ns.KnotsU[k] = ns.KnotsV[k] = 0. if k < 2 else 1.
            need(ns.IsValid, '抛物面生成失败')
        else:
            pts = []
            for i in range(GRID):
                for j in range(GRID):
                    x, y = -L + 2 * L * i / (GRID - 1), -L + 2 * L * j / (GRID - 1)
                    r = math.hypot(x, y)
                    c = 1 / math.sqrt(1 + (r / (2 * F)) ** 2)
                    k = w * c / (2 * F) * surf.sg
                    pts.append(rg.Point3d(cx + x * (1 + k), cy + y * (1 + k), surf.z0 - surf.sg * r * r / (4 * F) + w * c))
            ns = rg.NurbsSurface.CreateThroughPoints(pts, GRID, GRID, 3, 3, False, False)
            need(ns is not None and ns.IsValid, '抛物面的偏置面生成失败')
        brep = ns.ToBrep()
    f = brep.Faces[0]
    ok, u, v = f.ClosestPoint(p3(rt, surf.point(cx, cy, w)))
    if f.NormalAt(u, v).Z < 0:
        brep.Flip()
    return brep


def face_plan_point(rt, surf, face, w):
    """A plan point of the face (from the centre of one of its render-mesh faces, mapped back)."""
    rg = rt.Geometry
    mesh = rg.Mesh.CreateFromBrep(face.DuplicateFace(False), rg.MeshingParameters.Coarse)
    need(mesh is not None and len(mesh) > 0, '面板分块取点失败')
    c = mesh[0].Faces.GetFaceCenter(0)
    return surf.unmap((c.X, c.Y, c.Z), w)


def all_edges(lay):
    return [('line',) + tuple(w) for w in lay['walls']] + list(lay['band']) + list(lay.get('hole_band', ()))


def sheet_body(rt, mapped, lay, which, name):
    rg = rt.Geometry
    surf = mapped.surf
    idx, w = (0, surf.w_bottom) if which == 'bottom' else (1, surf.w_top)
    brep = sheet_patch(rt, surf, mapped.shape, w)
    split = brep.Faces[0].Split([mapped.pair(e)[idx] for e in all_edges(lay)], TOL)
    need(split is not None, '%s 分割失败' % name)
    keep = []
    for i in range(split.Faces.Count):
        x, y = face_plan_point(rt, surf, split.Faces[i], w)
        if mapped.shape.contains((x, y)) and not any(h.inside((x, y)) for h in mapped.holes):
            keep.append(split.Faces[i].DuplicateFace(False))
    need(len(keep) == len(lay['cells']), '%s 分出 %d 块，格子有 %d 个' % (name, len(keep), len(lay['cells'])))
    return joined(rt, keep, name)


def joined(rt, pieces, name):
    out = rt.Geometry.Brep.JoinBreps(pieces, TOL)
    need(out is not None and len(out) == 1, '%s 没有连成一个整体（%s 块）' % (name, 0 if out is None else len(out)))
    return out[0]


def strip_body(rt, mapped, e, name):
    """Ruled strip between the bottom and top curve of edge e (rulings = surface normals)."""
    cb, ct, _ = mapped.pair(e)
    srf = rt.Geometry.NurbsSurface.CreateRuledSurface(cb, ct)
    need(srf is not None, '%s 生成失败：%s' % (name, (e,)))
    return srf.ToBrep()


def build(rt, lay, surf, band=True):
    """([(name, category, brep)], Mapped) like honeycomb_curved_sheets.build. lay: a curved-route layout."""
    shape = hb.Shape(lay['shape'], lay['a'], lay['b'], lay.get('radius', 0.))
    holes = [hh.Hole(*h) for h in lay.get('holes', ())]
    mapped = Mapped(rt, shape, holes, surf)
    bodies = [('BOTTOM', 'sheet', sheet_body(rt, mapped, lay, 'bottom', '下面板')),
              ('TOP', 'sheet', sheet_body(rt, mapped, lay, 'top', '上面板'))]
    bodies += [('CORE_%d' % i, 'core', strip_body(rt, mapped, ('line',) + tuple(w), '蜂窝壁'))
               for i, w in enumerate(lay['walls'])]
    if band:
        bodies.append(('BAND', 'band', joined(rt, [strip_body(rt, mapped, e, '包边') for e in lay['band']], '包边')))
    for i in range(len(holes)):
        pieces = [strip_body(rt, mapped, e, '孔壁') for e in lay['hole_band'] if e[1] == i]
        bodies.append(('HOLE_%d' % i, 'hole', joined(rt, pieces, '孔 %d 孔壁' % (i + 1))))
    return bodies, mapped


def area(rt, brep):
    return rt.Geometry.AreaMassProperties.Compute(brep).Area


def brep_distance(rt, brep, p):
    q = brep.ClosestPoint(p3(rt, p))
    return q.DistanceTo(p3(rt, p))


def check(rt, lay, surf, bodies, mapped, band=True, samples=60):
    """Rhino areas against the plan integrals (honeycomb_surface.expected), sheet positions against the exact surface,
    core height, wall direction, edges shared by sheets and strips."""
    shape, holes = mapped.shape, mapped.holes
    by = {n: b for n, _, b in bodies}
    exp = su.expected(surf, shape, holes, lay, band)
    rows = dict(expected={k: v for k, v in exp.items()}, sheet_faces=by['TOP'].Faces.Count,
                bottom_area=area(rt, by['BOTTOM']), top_area=area(rt, by['TOP']),
                core_area=sum(area(rt, b) for n, c, b in bodies if c == 'core'))
    rel = lambda k: rows[k] / exp[k] - 1
    need(abs(rel('bottom_area')) <= AREA_TOL and abs(rel('top_area')) <= AREA_TOL, '面板面积与积分不符：%.3g, %.3g'
         % (rel('bottom_area'), rel('top_area')))
    need(abs(rel('core_area')) <= WALL_TOL, '蜂窝壁面积与积分不符：%.3g' % rel('core_area'))
    for n in ('BOTTOM', 'TOP'):
        need(by[n].Faces.Count == len(lay['cells']), '%s 面数 %d 不等于格子数 %d' % (n, by[n].Faces.Count, len(lay['cells'])))
    if band:
        rows.update(band_area=area(rt, by['BAND']), band_faces=by['BAND'].Faces.Count)
        need(abs(rel('band_area')) <= AREA_TOL, '包边面积与积分不符：%.3g' % rel('band_area'))
        need(rows['band_faces'] == len(lay['band']), '包边面数不对')
    if holes:
        rows['hole_area'] = sum(area(rt, b) for n, c, b in bodies if c == 'hole')
        need(abs(rel('hole_area')) <= AREA_TOL, '孔壁面积与积分不符：%.3g' % rel('hole_area'))
        need(sum(b.Faces.Count for n, c, b in bodies if c == 'hole') == len(lay['hole_band']), '孔壁面数不对')
    rows['rel'] = {k: rel(k) for k in ('bottom_area', 'top_area', 'core_area') + (('band_area',) if band else ())
                   + (('hole_area',) if holes else ())}
    # sheets against the exact surface at cell centres; constant height along the normal
    step = max(1, len(lay['cells']) // samples)
    pos, height = 0., 0.
    for c in lay['cells'][::step]:
        pts = su.cell_points(shape, holes, c, 4)
        x, y = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        if not shape.contains((x, y)) or any(h.inside((x, y)) for h in holes):
            continue
        pos = max(pos, brep_distance(rt, by['BOTTOM'], surf.point(x, y, surf.w_bottom)),
                  brep_distance(rt, by['TOP'], surf.point(x, y, surf.w_top)))
        b0 = by['BOTTOM'].ClosestPoint(p3(rt, surf.point(x, y, surf.w_bottom)))
        height = max(height, abs(by['TOP'].ClosestPoint(b0).DistanceTo(b0) - surf.h))
    rows.update(sheet_position_error=pos, core_height_error=height)
    need(pos <= DIST_TOL, '面板偏离精确曲面 %.3g mm' % pos)
    need(height <= HEIGHT_TOL, '芯高偏差 %.3g mm' % height)
    # strips: edge curves on the exact surface and on the sheets, rulings along the normal
    edges = all_edges(lay)
    step = max(1, len(edges) // samples)
    off, ang = 0., 0.
    strips = {('CORE_%d' % i): ('line',) + tuple(w) for i, w in enumerate(lay['walls'])}
    for e in edges[::step]:
        cb, ct, pts = mapped.pair(e)
        dense = mapped.points(e, 2 * SAMPLES + 1)
        for crv, w, body in ((cb, surf.w_bottom, by['BOTTOM']), (ct, surf.w_top, by['TOP'])):
            for x, y in dense[::7]:
                P = p3(rt, surf.point(x, y, w))
                ok, t = crv.ClosestPoint(P)
                off = max(off, crv.PointAt(t).DistanceTo(P))
            for f in (0., .23, .5, .81, 1.):
                q = crv.PointAtNormalizedLength(f)
                off = max(off, body.ClosestPoint(q).DistanceTo(q))
    for name in list(strips)[::max(1, len(strips) // samples)]:
        f = by[name].Faces[0]
        du, dv = f.Domain(0), f.Domain(1)
        for a in (.1, .5, .9):
            for b in (.1, .5, .9):
                u, v = du.ParameterAt(a), dv.ParameterAt(b)
                P = f.PointAt(u, v)
                n = f.NormalAt(u, v)
                # distance of P along the normal: the plan point of the strip at this parameter
                e = strips[name]
                best = min(((x, y) for x, y in mapped.points(e, 40)),
                           key=lambda q: segment_distance(surf, q, (P.X, P.Y, P.Z)))
                m = surf.normal(*best)
                ang = max(ang, abs(math.degrees(math.asin(max(-1., min(1., n.X * m[0] + n.Y * m[1] + n.Z * m[2]))))))
    rows.update(edge_error=off, wall_normal_deg=ang)
    need(off <= DIST_TOL, '边线偏离曲面 %.3g mm' % off)
    need(ang <= ANGLE_TOL_DEG, '蜂窝壁偏离法向 %.3g°' % ang)
    return rows


def segment_distance(surf, q, p):
    """Distance of p to the normal line over plan point q."""
    a, n = surf.point(q[0], q[1]), surf.normal(*q)
    v = [x - y for x, y in zip(p, a)]
    t = sum(x * y for x, y in zip(v, n))
    return math.sqrt(sum((x - t * y) ** 2 for x, y in zip(v, n)))
