import math

import pytest

from experiments import honeycomb_sheets as sh
from experiments import honeycomb_layout as hl


def test_heights_and_centres():
    flat = sh.Sheet('flat', 20.)
    vex = sh.Sheet('convex', 20., 500., (100., 50.))
    cave = sh.Sheet('concave', 0., 500., (100., 50.))
    assert flat.f(3., 4.) == 20.
    assert vex.f(100., 50.) == pytest.approx(20.) and vex.f(100., 0.) == pytest.approx(20. - (500 - math.sqrt(500 ** 2 - 50 ** 2)))
    assert cave.f(100., 50.) == pytest.approx(0.) and cave.f(100., 0.) > 0
    assert vex.sphere_center() == (100., 50., 20. - 500.) and cave.sphere_center() == (100., 50., 500.)
    x, y = 130., 60.                                             # point on the sphere at the right distance
    cx, cy, cz = vex.sphere_center()
    assert math.dist((x, y, vex.f(x, y)), (cx, cy, cz)) == pytest.approx(500.)


def test_gradient_matches_finite_differences():
    s = sh.Sheet('concave', 5., 300., (0., 0.))
    gx, gy = s.grad(40., -30.)
    e = 1e-6
    assert gx == pytest.approx((s.f(40. + e, -30.) - s.f(40. - e, -30.)) / (2 * e), rel=1e-5)
    assert gy == pytest.approx((s.f(40., -30. + e) - s.f(40., -30. - e)) / (2 * e), rel=1e-5)


def test_sheets_from_geometry_and_checks():
    geo = dict(a=200., b=100., height=20., top=dict(kind='convex', radius=600.), bottom=dict(kind='convex', radius=580.))
    bot, top = sh.sheets_for(geo)
    assert sh.curved(bot, top) and top.c == (100., 50.) and top.z0 == 20.
    pts = [(x, y) for x in (0., 100., 200.) for y in (0., 50., 100.)]
    assert sh.check_sheets(bot, top, pts, 20.) > 0
    with pytest.raises(hl.LayoutError, match='球半径'):
        sh.check_sheets(sh.Sheet('convex', 0., 100., (100., 50.)), top, pts, 20.)
    with pytest.raises(hl.LayoutError, match='芯层最薄'):          # top convex, bottom concave: they meet at the edge
        sh.check_sheets(sh.Sheet('concave', 0., 200., (100., 50.)), sh.Sheet('convex', 20., 200., (100., 50.)), pts, 20.)
    with pytest.raises(hl.LayoutError, match='面板形状'):
        sh.Sheet('saddle')


def test_strip_area_flat_and_curved():
    flat_b, flat_t = sh.Sheet('flat', 0.), sh.Sheet('flat', 20.)
    assert sh.strip_area(flat_b, flat_t, (0., 0.), (30., 40.)) == pytest.approx(50. * 20.)
    b, t = sh.Sheet('flat', 0.), sh.Sheet('convex', 20., 400., (0., 0.))
    exact = 20 * 100 - (100 * 400 - (50 * math.sqrt(400 ** 2 - 50 ** 2) + 400 ** 2 * math.asin(50 / 400)))
    assert sh.strip_area(b, t, (-50., 0.), (50., 0.)) == pytest.approx(exact, rel=1e-8)


def test_surface_area_of_a_cap():
    s = sh.Sheet('convex', 0., 300., (0., 0.))
    r = 100.                                              # cap over a disk of radius r: 2 pi R (R - sqrt(R^2 - r^2))
    exact = 2 * math.pi * 300 * (300 - math.sqrt(300 ** 2 - r ** 2))
    got = sh.surface_area(s, lambda x, y: x * x + y * y <= r * r, (-r, -r, r, r), n=600)
    assert got == pytest.approx(exact, rel=2e-3)
