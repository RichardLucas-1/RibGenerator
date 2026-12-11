"""Rhino build of the honeycomb shell model with curved face sheets (honeycomb_sheets): spherical caps, convex or concave.

Every plan edge (wall, band piece, hole wall piece) is lifted once onto each sheet: a straight wall's lift onto a sphere is
the exact circular arc through three projected points (a vertical plane cuts a sphere in a circle); outline and hole arcs
are lifted as curves interpolated through projected points. The same 3D curves
- split the sheet patch into the cells (BrepFace.Split; Brep.CutUpSurface leaves a sphere patch uncut, see
  rhino_honeycomb_cutup_probe.py), and
- bound the vertical strips (walls planar, band and hole walls as edge surfaces),
so sheets, walls, band and hole walls meet edge to edge. Every Rhino-touching function takes the Rhino module first.
"""
import math

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_holes as hh
from experiments import honeycomb_layout as hl
from experiments import honeycomb_sheets as sh

TOL = 1e-4
ARC_POINTS = 25


def need(ok, message):
    if not ok:
        raise hl.LayoutError(message)


def plan_points(shape, holes, e, n=ARC_POINTS):
    """Plan points along an edge ('line', p, q), ('arc', s0, s1) or ('hole', i, s0, s1) in its direction."""
    if e[0] == 'line':
        return [e[1], e[2]]
    if e[0] == 'hole':
        h = holes[e[1]]
        return [h.point(e[2] + (e[3] - e[2]) * k / (n - 1)) for k in range(n)]
    return hb.edge_points(shape, e)[::max(1, hb.ARC_SAMPLES // (n - 1))]


def lift(rt, sheet, pts, straight):
    rg = rt.Geometry
    P = [rg.Point3d(x, y, sheet.f(x, y)) for x, y in pts]
    if straight:
        if sheet.flat:
            return rg.LineCurve(P[0], P[-1])
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        m = ((x0 + x1) / 2, (y0 + y1) / 2)
        return rg.ArcCurve(rg.Arc(P[0], rg.Point3d(m[0], m[1], sheet.f(*m)), P[-1]))
    return rg.Curve.CreateInterpolatedCurve(P, 3)


class Lifted:
    """3D curves of every plan edge on the bottom and top sheet, one pair per edge key (shared by sheets and strips)."""

    def __init__(self, rt, shape, holes, bottom, top):
        self.rt, self.shape, self.holes, self.bottom, self.top = rt, shape, holes, bottom, top
        self.cache = {}

    def key(self, e):
        if e[0] == 'line':
            return ('line',) + tuple(sorted((e[1], e[2])))
        if e[0] == 'hole':
            return ('hole',) + hh.norm(e)
        return ('arc',) + hb.arc_key(e)

    def canonical(self, e):
        """The edge in its stored direction: lines sorted, arcs and hole pieces counter-clockwise (low s -> high s)."""
        if e[0] == 'line':
            p, q = sorted((e[1], e[2]))
            return ('line', p, q)
        if e[0] == 'hole':
            return ('hole', e[1], min(e[2], e[3]), max(e[2], e[3]))
        return e

    def pair(self, e):
        k = self.key(e)
        if k not in self.cache:
            c = self.canonical(e)
            pts = plan_points(self.shape, self.holes, c)
            straight = c[0] == 'line'
            self.cache[k] = (lift(self.rt, self.bottom, pts, straight), lift(self.rt, self.top, pts, straight), pts)
        return self.cache[k]


def patch(rt, sheet, box, margin=10.):
    """Brep of the sheet surface covering the plan box (x0, y0, x1, y1) with a margin."""
    rg = rt.Geometry
    x0, y0, x1, y1 = box
    if sheet.flat:
        plane = rg.Plane(rg.Point3d(0, 0, sheet.z0), rg.Vector3d.ZAxis)
        return rg.PlaneSurface(plane, rg.Interval(x0 - margin, x1 + margin), rg.Interval(y0 - margin, y1 + margin)).ToBrep()
    cx, cy, cz = sheet.sphere_center()
    # poles on the world X axis: no pole and no seam inside the panel
    sphere = rg.Sphere(rg.Plane(rg.Point3d(cx, cy, cz), rg.Vector3d.YAxis, rg.Vector3d.ZAxis), sheet.R)
    full = rg.NurbsSurface.CreateFromSphere(sphere)
    ok, u, v = full.ClosestPoint(rg.Point3d(sheet.c[0], sheet.c[1], sheet.z0))
    need(ok, '球面上找不到面板中心')
    dmax = max(math.dist(sheet.c, p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))) + margin
    span = min(math.asin(min(dmax / sheet.R, .99)) + .05, math.pi / 2 - .01)
    brep = full.Trim(rg.Interval(u - span, u + span), rg.Interval(v - span, v + span)).ToBrep()
    # normals up (+Z) like the flat sheets: a concave cap's sphere normal points down (away from the centre above it),
    # which turned "pressure on TOP" upward (run 20261123T131255Z_case_al_mirror_circle, reaction check)
    ok, fu, fv = brep.Faces[0].ClosestPoint(rg.Point3d(sheet.c[0], sheet.c[1], sheet.z0))
    if brep.Faces[0].NormalAt(fu, fv).Z < 0:
        brep.Flip()
    return brep


def face_point(rt, face):
    """A plan point that lies on the face (centre of one of its render-mesh faces)."""
    rg = rt.Geometry
    mesh = rg.Mesh.CreateFromBrep(face.DuplicateFace(False), rg.MeshingParameters.Coarse)
    need(mesh is not None and len(mesh) > 0, '面板分块取点失败')
    c = mesh[0].Faces.GetFaceCenter(0)
    return (c.X, c.Y)


def sheet_body(rt, lifted, lay, sheet, which, name):
    """The sheet patch split by every lifted edge, keeping the faces inside the outline and outside the holes."""
    rg = rt.Geometry
    idx = 0 if which == 'bottom' else 1
    edges = [('line',) + w for w in lay['walls']] + list(lay['band']) + list(lay.get('hole_band', ()))
    curves = [lifted.pair(e)[idx] for e in edges]
    box = (0., 0., lay['a'], lay['b'])
    brep = patch(rt, sheet, box)
    split = brep.Faces[0].Split(curves, TOL)
    need(split is not None, '%s 分割失败' % name)
    keep = []
    for i in range(split.Faces.Count):
        x, y = face_point(rt, split.Faces[i])
        if lifted.shape.contains((x, y)) and not any(h.inside((x, y)) for h in lifted.holes):
            keep.append(split.Faces[i].DuplicateFace(False))
    need(len(keep) == len(lay['cells']), '%s 分出 %d 块，格子有 %d 个' % (name, len(keep), len(lay['cells'])))
    out = rg.Brep.JoinBreps(keep, TOL)
    need(out is not None and len(out) == 1, '%s 没有连成一个整体' % name)
    return out[0]


def strip_body(rt, lifted, e, name):
    """Vertical strip between the bottom and top lifts of edge e: planar when it is (walls), else an edge surface."""
    rg = rt.Geometry
    cb, ct, _ = lifted.pair(e)
    b0, b1, t0, t1 = cb.PointAtStart, cb.PointAtEnd, ct.PointAtStart, ct.PointAtEnd
    top = ct.DuplicateCurve()
    top.Reverse()
    loop = [cb.DuplicateCurve(), rg.LineCurve(b1, t1), top, rg.LineCurve(t0, b0)]
    joined = rg.Curve.JoinCurves(loop, TOL)
    if joined is not None and len(joined) == 1 and joined[0].IsPlanar(TOL):
        planar = rg.Brep.CreatePlanarBreps(joined[0], TOL)
        if planar is not None and len(planar) == 1:
            return planar[0]
    srf = rg.Brep.CreateEdgeSurface(loop)
    need(srf is not None, '%s 生成失败：%s' % (name, (e,)))
    return srf


def joined(rt, pieces, name):
    out = rt.Geometry.Brep.JoinBreps(pieces, TOL)
    need(out is not None and len(out) == 1, '%s 没有连成一个整体（%s 块）' % (name, 0 if out is None else len(out)))
    return out[0]


def build(rt, lay, bottom, top, band=True):
    """[(name, category, brep)] like honeycomb_shell.build, with curved sheets. lay: a curved-route layout."""
    shape = hb.Shape(lay['shape'], lay['a'], lay['b'], lay.get('radius', 0.))
    holes = [hh.Hole(*h) for h in lay.get('holes', ())]
    lifted = Lifted(rt, shape, holes, bottom, top)
    bodies = [('BOTTOM', 'sheet', sheet_body(rt, lifted, lay, bottom, 'bottom', '下面板')),
              ('TOP', 'sheet', sheet_body(rt, lifted, lay, top, 'top', '上面板'))]
    bodies += [('CORE_%d' % i, 'core', strip_body(rt, lifted, ('line',) + w, '蜂窝壁')) for i, w in enumerate(lay['walls'])]
    if band:
        bodies.append(('BAND', 'band', joined(rt, [strip_body(rt, lifted, e, '包边') for e in lay['band']], '包边')))
    for i in range(len(holes)):
        pieces = [strip_body(rt, lifted, e, '孔壁') for e in lay['hole_band'] if e[1] == i]
        bodies.append(('HOLE_%d' % i, 'hole', joined(rt, pieces, '孔 %d 孔壁' % (i + 1))))
    return bodies, lifted


def check(rt, lay, bottom, top, bodies, lifted, band=True):
    """Areas against independent integrals: sheets (midpoint rule, 3e-3), walls (Simpson, 1e-6), band / hole walls
    (trapezoid on dense samples, 1e-3); face counts."""
    area = lambda b: rt.Geometry.AreaMassProperties.Compute(b).Area
    by = {n: b for n, _, b in bodies}
    shape = lifted.shape
    inside = lambda x, y: shape.contains((x, y)) and not any(h.inside((x, y)) for h in lifted.holes)
    box = (0., 0., lay['a'], lay['b'])
    rows = dict(bottom_area=area(by['BOTTOM']), top_area=area(by['TOP']), sheet_faces=by['TOP'].Faces.Count,
                bottom_expected=sh.surface_area(bottom, inside, box), top_expected=sh.surface_area(top, inside, box))
    for k in ('bottom', 'top'):
        need(abs(rows[k + '_area'] / rows[k + '_expected'] - 1) <= 3e-3, '%s面板面积 %.6g 与积分 %.6g 不符'
             % (k, rows[k + '_area'], rows[k + '_expected']))
    rows['core_area'] = sum(area(b) for n, c, b in bodies if c == 'core')
    rows['core_expected'] = sum(sh.strip_area(bottom, top, *w) for w in lay['walls'])
    need(abs(rows['core_area'] / rows['core_expected'] - 1) <= 1e-6, '蜂窝壁面积不对：%.6g / %.6g'
         % (rows['core_area'], rows['core_expected']))
    dense = lambda e: plan_points(shape, lifted.holes, lifted.canonical(e), 200)
    if band:
        rows['band_area'] = area(by['BAND'])
        rows['band_expected'] = sum(sh.curve_strip_area(bottom, top, dense(e)) for e in lay['band'])
        rows['band_faces'] = by['BAND'].Faces.Count
        need(abs(rows['band_area'] / rows['band_expected'] - 1) <= 1e-3, '包边面积不对')
        need(rows['band_faces'] == len(lay['band']), '包边面数不对')
    if lay.get('holes'):
        rows['hole_area'] = sum(area(b) for n, c, b in bodies if c == 'hole')
        rows['hole_expected'] = sum(sh.curve_strip_area(bottom, top, dense(e)) for e in lay['hole_band'])
        need(abs(rows['hole_area'] / rows['hole_expected'] - 1) <= 1e-3, '孔壁面积不对')
    need(rows['sheet_faces'] == len(lay['cells']), '面板面数 %d 不等于格子数 %d' % (rows['sheet_faces'], len(lay['cells'])))
    return rows
