import math

import pytest

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_layout as hl


def test_shape_area_and_perimeter():
    c = hb.Shape('circle', 200., 200.)
    assert c.area() == pytest.approx(math.pi * 100 ** 2) and c.perimeter() == pytest.approx(2 * math.pi * 100)
    r = hb.Shape('rounded', 200., 100., 20.)
    assert r.perimeter() == pytest.approx(600 - 8 * 20 + 2 * math.pi * 20)
    e = hb.Shape('ellipse', 200., 100.)
    n = 200000            # midpoint rule on the speed, converges fast for this periodic integrand
    fine = sum(math.hypot(100 * math.sin(2 * math.pi * (i + .5) / n), 50 * math.cos(2 * math.pi * (i + .5) / n))
               for i in range(n)) * 2 * math.pi / n
    assert e.perimeter() == pytest.approx(fine, rel=1e-9)
    ramanujan = math.pi * (3 * 150 - math.sqrt((3 * 100 + 50) * (100 + 3 * 50)))   # an approximation itself
    assert e.perimeter() == pytest.approx(ramanujan, rel=1e-5)


def test_crossings_and_sdf():
    c = hb.Shape('circle', 200., 200.)
    cr = c.crossings((-10., 100.), (210., 100.))
    assert [round(t * 220 - 10, 9) for t, _ in cr] == [0., 200.]
    assert c.point(cr[0][1]) == pytest.approx((0., 100.)) and c.point(cr[1][1]) == pytest.approx((200., 100.))
    assert c.sdf((100., 100.)) == pytest.approx(-100.) and c.sdf((300., 100.)) == pytest.approx(100.)
    r = hb.Shape('rounded', 200., 100., 20.)
    assert r.sdf((0., 0.)) == pytest.approx(20 * math.sqrt(2) - 20) and r.sdf((100., 0.)) == pytest.approx(0.)


@pytest.mark.parametrize('kind,a,b,r,cell,offset', [
    ('circle', 200., 200., 0., 'hex', (2.5, 8.660254)),
    ('ellipse', 200., 100., 0., 'hex', (0., 7.216878)),
    ('rounded', 200., 100., 20., 'hex', (0., 8.660254)),
    ('rounded', 200., 100., 20., 'quad', (0., 0.)),
])
def test_curved_layout_is_conformal(kind, a, b, r, cell, offset):
    sh = hb.Shape(kind, a, b, r)
    lay = hb.curved_layout(sh, 10., offset, cell=cell)
    assert hb.check_curved(sh, lay)
    assert lay['band_length'] == pytest.approx(sh.perimeter(), rel=1e-9)
    ends = {p for w in lay['walls'] for p in w if abs(sh.sdf(p)) <= 1e-6}
    breaks = {hl.snap(sh.point(e[1])) for e in lay['band']}
    assert {hl.snap(p) for p in ends} <= breaks   # every wall end on the band is a band break point


def test_rect_through_the_curved_route_matches_the_rect_layout():
    sh = hb.Shape('rect', 200., 100.)
    off = (7.5, 0.)
    curved = hb.curved_layout(sh, 10., off, min_wall=.15 * 10)
    rect = hl.layout(200., 100., 10., off)
    # same walls; end points agree to the 1e-6 snap (the two routes intersect lines with different formulas)
    assert len(curved['walls']) == len(rect['walls'])
    for w in curved['walls']:
        assert any(max(math.dist(w[0], v[0]), math.dist(w[1], v[1])) <= 2e-6 for v in rect['walls']), w
    assert len(curved['cells']) == len(rect['cells']) and len(curved['band']) == len(rect['band'])
    assert curved['wall_length'] == pytest.approx(rect['wall_length'])


def test_stubs_are_rejected_not_repaired():
    with pytest.raises(hl.LayoutError, match='太短'):
        hb.curved_layout(hb.Shape('circle', 200., 200.), 10., 'auto', cell='tri')   # best stub 0.49 mm < 1 mm


def test_bad_shapes():
    with pytest.raises(hl.LayoutError, match='a = b'):
        hb.Shape('circle', 200., 100.)
    with pytest.raises(hl.LayoutError, match='圆角半径'):
        hb.Shape('rounded', 200., 100., 60.)
    with pytest.raises(hl.LayoutError, match='包边形状'):
        hb.Shape('star', 200., 100.)


def test_auto_offset_finds_a_valid_circle_layout():
    sh = hb.Shape('circle', 200., 200.)
    lay = hb.curved_layout(sh, 10., 'auto')
    assert lay['min_wall'] >= 1. and hb.check_curved(sh, lay)
