import math
from types import SimpleNamespace as NS

import pytest

from experiments import part_ribs as pr
from experiments import part_ribs_curved as cv


class Vec:
    def __init__(self, *xyz):
        self.xyz = xyz

    def __mul__(self, other):
        if isinstance(other, Vec):
            return sum(a * b for a, b in zip(self.xyz, other.xyz))
        return Vec(*(a * other for a in self.xyz))

    def __add__(self, other):
        return Vec(*(a + b for a, b in zip(self.xyz, other.xyz)))

    def __sub__(self, other):
        return Vec(*(a - b for a, b in zip(self.xyz, other.xyz)))

    def __neg__(self):
        return self * -1.


class Circle:
    def __init__(self, cx, r):
        self.cx, self.r = cx, r
        self.Domain = NS(ParameterAt=lambda f: f)

    def GetLength(self):
        return 2 * math.pi * self.r

    def PointAt(self, f):
        a = 2 * math.pi * f
        return Vec(self.cx + self.r * math.cos(a), self.r * math.sin(a), 0.)


RT = NS(Geometry=NS(LineCurve=lambda a, b: (a, b), Intersect=NS(Intersection=NS(CurveCurve=lambda *a: None)),
                    Plane=lambda origin, normal: NS(Origin=origin, ZAxis=normal)))


def test_hole_cut_with_clearance_zero_covers_the_hole_points_over_the_rib():
    hole, o, along, across = Circle(20., 5.), Vec(0, 0, 0), Vec(1, 0, 0), Vec(0, 1, 0)
    lo, hi = pr.hole_cut(RT, hole, o, along, across, 1., 0.)
    assert lo == pytest.approx(15., abs=.02) and hi == pytest.approx(25., abs=.02)
    lo2, hi2 = pr.hole_cut(RT, hole, o, along, across, 1., 2.)
    assert lo2 < 13.1 and hi2 > 26.9  # a clearance keeps the ends that much farther back, as before
    assert pr.hole_cut(RT, Circle(20., 5.), Vec(0, 10, 0), along, across, 1., 0.) is None  # the hole is beside the rib


def test_section_through_nudges_the_plane_when_the_exact_one_gives_nothing(monkeypatch):
    seen = []

    def cut(rt, brep, plane):
        seen.append(plane.Origin.xyz)
        return ['curve'] if plane.Origin.xyz[2] > 0 else []

    monkeypatch.setattr(cv, 'plane_cut', cut)
    monkeypatch.setattr(cv, 'through', lambda curves, p: curves[0] if curves else None)
    line, nudge = cv.section_through(RT, 'brep', RT.Geometry.Plane(Vec(0, 0, 0), Vec(0, 0, 1)), Vec(0, 0, 0))
    assert line == 'curve' and nudge == cv.SECTION_NUDGE and seen[0] == (0, 0, 0)
    assert cv.SECTION_NUDGE < cv.ON_CURVE


def test_section_through_gives_none_when_every_try_fails(monkeypatch):
    monkeypatch.setattr(cv, 'plane_cut', lambda rt, brep, plane: [])
    monkeypatch.setattr(cv, 'through', lambda curves, p: None)
    assert cv.section_through(RT, 'brep', RT.Geometry.Plane(Vec(0, 0, 0), Vec(0, 0, 1)), Vec(0, 0, 0)) == (None, 0.)
