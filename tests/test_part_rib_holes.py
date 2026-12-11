"""Lightening holes in solid ribs: parameters, ellipse geometry and placement (CAD checks run in real Rhino)."""
import math
import pytest
from experiments import part_rib_holes as ph
from experiments.part_ribs import RibError


def test_defaults_are_a_centred_circle_on_every_rib():
    s = ph.HoleSpec()
    assert s.targets == 'all' and s.positions == (.5,) and s.radii == (3., 3.)


@pytest.mark.parametrize('kw', [dict(height=0.), dict(height=1.), dict(a=0.), dict(b=-1.), dict(margin=-.1),
                                dict(a=math.nan), dict(angle=True), dict(targets=()), dict(targets=(0,)),
                                dict(targets='1'), dict(positions=()), dict(positions=(0.,)), dict(positions=(1.,)),
                                dict(positions='x')])
def test_invalid_hole_parameters_are_rejected(kw):
    with pytest.raises(RibError):
        ph.HoleSpec(**kw)


def test_ellipse_radii():
    assert ph.HoleSpec(a=5., b=2.).radii == (5., 2.)


def test_targets_text():
    assert ph.parse_targets(None) == 'all' and ph.parse_targets(' ') == 'all' and ph.parse_targets('ALL') == 'all'
    assert ph.parse_targets('全部') == 'all'
    assert ph.parse_targets('3，1、3\n7') == (3, 1, 7)
    for bad in ('1.5', 'x', '0'):
        with pytest.raises(RibError):
            ph.parse_targets(bad)


def test_positions_text():
    assert ph.parse_positions('') == 'auto' and ph.parse_positions('Auto') == 'auto' and ph.parse_positions('自动') == 'auto'
    assert ph.parse_positions('0.75, 0.25') == (.25, .75)
    for bad in ('0', '1', '1.2', 'a', 'nan'):
        with pytest.raises(RibError):
            ph.parse_positions(bad)


def test_outline_points_lie_on_the_turned_ellipse_and_its_offset():
    a, b, ang = 5., 2., 30.
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    for x, y in ph.outline(a, b, ang):
        u, v = x * c + y * s, -x * s + y * c
        assert abs((u / a) ** 2 + (v / b) ** 2 - 1) < 1e-12
    # offset points are exactly `offset` away from the curve: inside the offset of a circle radius r + d
    for x, y in ph.outline(3., 3., 0., offset=1.):
        assert abs(math.hypot(x, y) - 4.) < 1e-12


def test_in_ellipse():
    assert ph.in_ellipse(5., 2., 0., 4.9, 0.) and not ph.in_ellipse(5., 2., 0., 0., 2.1)
    assert ph.in_ellipse(5., 2., 90., 0., 4.9) and not ph.in_ellipse(5., 2., 90., 4.9, 0.)


def test_half_extent():
    assert ph.half_extent(5., 2., 0.) == pytest.approx((5., 2.))
    assert ph.half_extent(5., 2., 90.) == pytest.approx((2., 5.))


def test_auto_centres_one_per_free_stretch():
    # rib 100 long, crossings occupying 28..32 and 58..62: stretches 0..28, 32..58, 62..100
    assert ph.auto_centres(100., [(58., 62.), (28., 32.)], 3., 1.) == [14., 45., 81.]
    # a stretch shorter than 2 x (half + margin) gets no hole
    assert ph.auto_centres(100., [(5., 95.)], 3., 1.) == []
    assert ph.auto_centres(8., [], 3., 1.) == []  # exactly hole + margins: no room left
    assert ph.auto_centres(20., [], 3., 1.) == [10.]
    # overlapping blocks merge
    assert ph.auto_centres(100., [(10., 50.), (40., 60.)], 3., 1.) == [5., 80.]


def test_chosen_ribs():
    webs = [dict(no=1, core='c'), dict(no=2, core=None), dict(no=3, core='c')]
    assert [w['no'] for w in ph.chosen(webs, 'all')] == [1, 3]
    assert [w['no'] for w in ph.chosen(webs, (3, 1))] == [3, 1]
    with pytest.raises(RibError, match='没有编号为 4'):
        ph.chosen(webs, (4,))
    with pytest.raises(RibError, match='没有记录中心线'):
        ph.chosen(webs, (2,))


def test_bare_web_crossing_pattern():
    half, gap = 2., .25
    assert ph.bare_web([.25, 4.25], half, gap)
    assert ph.bare_web([4.25, .25, .2500000001], half, gap)        # a crossing found twice at a face edge
    assert not ph.bare_web([], half, gap)                         # no rib here (above the top, past an end)
    assert not ph.bare_web([.25], half, gap)                      # a wall or crossing rib continues beside
    assert not ph.bare_web([.25, 4.25, 4.4], half, gap)           # something starts within the gap
    assert not ph.bare_web([.3, 4.25], half, gap)                 # not the rib faces



def test_gauss_legendre_integrates_polynomials_exactly():
    for n in (1, 4, 8):
        rule = ph.gauss_legendre(n)
        assert len(rule) == n and all(0 < x < 1 and w > 0 for x, w in rule)
        for k in range(2 * n):                                     # exact up to degree 2n - 1
            assert sum(w * x ** k for x, w in rule) == pytest.approx(1. / (k + 1), rel=1e-13)


@pytest.mark.parametrize('a, b, angle', [(3., 3., 0.), (6., 3., 0.), (6., 3., 35.)])
def test_ellipse_nodes_integrate_area_and_moments(a, b, angle):
    nodes = ph.ellipse_nodes(a, b, angle)
    assert len(nodes) == ph.QUAD_R * ph.QUAD_T
    assert all(ph.in_ellipse(a, b, angle, x, y) for x, y, w in nodes)
    assert sum(w for x, y, w in nodes) == pytest.approx(math.pi * a * b, rel=1e-12)
    assert abs(sum(w * x for x, y, w in nodes)) < 1e-10 and abs(sum(w * y for x, y, w in nodes)) < 1e-10
    # second moment along the turned major axis: pi a^3 b / 4
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    assert sum(w * (x * c + y * s) ** 2 for x, y, w in nodes) == pytest.approx(math.pi * a ** 3 * b / 4, rel=1e-12)


def test_ellipse_nodes_integrate_a_curved_web_thickness():
    """Web between two concentric arcs (radii rho -+ w/2), cut by lines parallel to the radius through the hole
    centre: thickness(x) = sqrt((rho + w/2)^2 - x^2) - sqrt((rho - w/2)^2 - x^2); against a fine 1D integral."""
    rho, w, a = 30., 4., 3.
    thick = lambda x: math.sqrt((rho + w / 2) ** 2 - x * x) - math.sqrt((rho - w / 2) ** 2 - x * x)
    quad = sum(wt * thick(x) for x, y, wt in ph.ellipse_nodes(a, a, 0.))
    n = 200000
    ref = sum(thick(x) * 2 * math.sqrt(a * a - x * x) for x in (-a + (i + .5) * 2 * a / n for i in range(n))) * 2 * a / n
    assert quad == pytest.approx(ref, rel=1e-7)
    assert quad > math.pi * a * a * w                                # thicker than w away from the centre


def test_curved_crossings():
    half, length = 2., 2. + ph.GAP + ph.BEND
    ok, out, thick = ph.curved_crossings([length - 2., length + 2.], half, length)
    assert ok and out == pytest.approx(0.) and thick == pytest.approx(4.)
    ok, out, thick = ph.curved_crossings([length - 2.1, length + 2.3, length + 2.3 + 1e-9], half, length)
    assert ok and out == pytest.approx(.3) and thick == pytest.approx(4.4)   # a face bulging out 0.3 mm
    ok, out, _ = ph.curved_crossings([length - 2., length + 2. + ph.BEND + .01], half, length)   # bends too much
    assert not ok and out == pytest.approx(ph.BEND + .01)
    ok, out, _ = ph.curved_crossings([length - 2. + ph.BEND + .01, length + 2.], half, length)   # bends inward too much
    assert not ok and out == pytest.approx(ph.BEND + .01)
    assert not ph.curved_crossings([length - 2.], half, length)[0]           # a wall or crossing rib beside
    assert ph.curved_crossings([length + .5, length + 2.], half, length) == (False, None, None)   # both faces on one side
    assert not ph.curved_crossings([length - 2., length + 2., length + 2.5], half, length)[0]   # more material beyond
    assert not ph.curved_crossings([], half, length)[0]


def line(a, b, step=.5):
    n = int(math.ceil(math.dist(a, b) / step)) + 1
    return [(math.dist(a, b) * i / (n - 1), tuple(x + (y - x) * i / (n - 1) for x, y in zip(a, b))) for i in range(n)]


@pytest.mark.parametrize('picks', [((1, 2),), ((1, 2, math.inf),), ([1, 2, 3],), ((1, 2, True),)])
def test_invalid_picks_are_rejected(picks):
    with pytest.raises(RibError):
        ph.HoleSpec(picks=picks)


def test_plan_foot_ignores_the_height_along_the_direction():
    rib = line((0, 0, 2), (100, 0, 2))
    d, s, space = ph.plan_foot((30, 1.5, 0), rib, (0, 0, 1))      # clicked on the CPlane below the rib, 1.5 mm aside
    assert d == pytest.approx(1.5) and s == pytest.approx(30) and space == pytest.approx(math.hypot(1.5, 2))
    d, s, _ = ph.plan_foot((-5, 0, 0), rib, (0, 0, 1))             # beyond the start: the end point
    assert d == pytest.approx(5) and s == 0


def test_plan_foot_on_a_bent_line():
    rib = line((0, 0, 0), (10, 0, 0)) + [(10 + s, p) for s, p in line((10, 0, 0), (10, 10, 0))[1:]]
    d, s, _ = ph.plan_foot((11, 4, 7), rib, (0, 0, 1))
    assert d == pytest.approx(1) and s == pytest.approx(14)


def test_assign_picks_nearest_rib_and_order():
    ribs = [(1, line((0, 10, 2), (100, 10, 2))), (2, line((0, 30, 2), (100, 30, 2))), (5, line((50, 0, 2), (50, 40, 2)))]
    got = ph.assign_picks([(20, 12, 0), (80, 29, 0), (49, 25, 0)], ribs, (0, 0, 1))
    assert [(k, no) for k, no, _, _ in got] == [(1, 1), (2, 2), (3, 5)]
    assert got[0][2] == pytest.approx(20) and got[0][3] == pytest.approx(2) and got[2][2] == pytest.approx(25)


def test_assign_picks_too_far_names_the_point():
    ribs = [(1, line((0, 10, 0), (100, 10, 0)))]
    with pytest.raises(RibError, match='第 2 个孔位点.*第 1 根.*7.00 mm'):
        ph.assign_picks([(10, 10, 0), (10, 17, 0)], ribs, (0, 0, 1))


def test_assign_picks_tie_of_mirrored_ribs_goes_to_the_nearer_side():
    top, bottom = (1, line((0, 0, 2), (100, 0, 2))), (2, line((0, 0, 0), (100, 0, 0)))   # double-sided: same plan line
    assert ph.assign_picks([(40, 1, 3)], [top, bottom], (0, 0, 1))[0][1] == 1
    assert ph.assign_picks([(40, 1, -1)], [top, bottom], (0, 0, -1))[0][1] == 2
