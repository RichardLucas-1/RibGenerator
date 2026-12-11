import math

import pytest

from experiments import honeycomb_boundary as hb
from experiments import honeycomb_holes as hh
from experiments import honeycomb_layout as hl


def layout(kind, a, b, holes, cell='hex', offset=(10., 0.), r=0.):   # the auto offset for these
    sh, H = hb.Shape(kind, a, b, r), [hh.Hole(*h) for h in holes]
    return sh, H, hh.holes_layout(sh, 10., H, offset, cell=cell)


def test_hole_param_round_trip():
    h = hh.Hole(100., 50., 12.)
    for s in (0., .1, .25, .5, .9):
        assert h.param(h.point(s)) == pytest.approx(s % 1.)
    assert h.point(0.) == pytest.approx((100., 38.))          # seam at the lowest point
    assert h.interval((80., 50.), (120., 50.)) == pytest.approx((8 / 40, 32 / 40))


def test_one_hole_in_a_rectangle():
    sh, H, lay = layout('rect', 200., 100., [(100., 50., 12.)])
    assert hh.check_holes_layout(sh, H, lay)
    assert lay['area'] == pytest.approx(200 * 100 - math.pi * 144)
    assert sum(e[3] - e[2] for e in lay['hole_band']) == pytest.approx(1.)     # the pieces cover the whole circle
    for w in lay['walls']:
        mid = ((w[0][0] + w[1][0]) / 2, (w[0][1] + w[1][1]) / 2)
        assert math.dist(mid, (100., 50.)) >= 12. - 1e-6                         # no wall inside the hole


def test_two_holes_and_other_outlines():
    sh, H, lay = layout('rect', 200., 100., [(60., 50., 11.), (140., 50., 15.)])
    assert hh.check_holes_layout(sh, H, lay) and {e[1] for e in lay['hole_band']} == {0, 1}
    sh, H, lay = layout('circle', 200., 200., [(100., 100., 20.)], offset=(2.5, 8.660254))
    assert hh.check_holes_layout(sh, H, lay)
    assert lay['area'] == pytest.approx(math.pi * (100 ** 2 - 20 ** 2))


def test_every_cell_loop_closes():
    sh, H, lay = layout('rect', 200., 100., [(100., 50., 12.)])

    def ends(e):
        if e[0] == 'line':
            return e[1], e[2]
        if e[0] == 'hole':
            return H[e[1]].point(e[2]), H[e[1]].point(e[3])
        return sh.point(e[1]), sh.point(e[2])
    hole_cells = 0
    for c in lay['cells']:
        hole_cells += any(e[0] == 'hole' for e in c)
        for e, f in zip(c, c[1:] + c[:1]):
            assert math.dist(ends(e)[1], ends(f)[0]) <= 1e-5
    assert hole_cells >= len(lay['hole_band']) - 1     # every hole piece belongs to a cell (one may span the seam)


@pytest.mark.parametrize('holes,match', [
    ([(100., 50., 8.)], '半径'),
    ([(30., 50., 12.)], '离包边太近'),
    ([(80., 50., 12.), (110., 50., 12.)], '太近'),
])
def test_placement_rules(holes, match):
    with pytest.raises(hl.LayoutError, match=match):
        layout('rect', 200., 100., holes)


def test_auto_offset_with_a_hole():
    sh, H = hb.Shape('ellipse', 200., 100.), [hh.Hole(100., 50., 10.)]
    lay = hh.holes_layout(sh, 10., H, 'auto')
    assert hh.check_holes_layout(sh, H, lay) and lay['min_wall'] >= 1.
