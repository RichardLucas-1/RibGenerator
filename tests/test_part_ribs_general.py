"""Generality options of the 3D solid ribs: automatic direction, suggested parameters, new spec fields
(CAD checks run in real Rhino: experiments/rhino_part_ribs_sweep.py and rhino_part_ribs_general_smoke.py)."""
import math
import pytest
from experiments import part_ribs as pr


def test_longest_straight_edge_gives_the_direction():
    segs = [(10., 0., 10.), (0., 30., 30.), (-5., -5., math.hypot(5, 5))]
    assert pr.dominant_angle(segs) == pytest.approx(90.)
    assert pr.dominant_angle([(3., 3., math.hypot(3, 3))]) == pytest.approx(45.)


def test_direction_folds_into_minus_90_to_90():
    assert pr.dominant_angle([(-10., 0., 10.)]) == pytest.approx(0.)
    assert pr.dominant_angle([(-1., -1., math.sqrt(2))]) == pytest.approx(45.)
    assert pr.dominant_angle([(1., -math.sqrt(3), 2.)]) == pytest.approx(-60.)
    assert pr.dominant_angle([(0., -5., 5.)]) == pytest.approx(90.)


def test_without_straight_edges_the_smallest_rectangle_long_side_is_used():
    # ellipse-like boundary, long axis at 30 deg
    a = math.radians(30.)
    pts = []
    for k in range(72):
        t = 2 * math.pi * k / 72
        x, y = 40 * math.cos(t), 10 * math.sin(t)
        pts.append((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)))
    assert pr.dominant_angle([], pts) == pytest.approx(30., abs=.6)


def test_no_direction_without_edges_or_points():
    assert pr.dominant_angle([]) is None
    assert pr.dominant_angle([(0., 0., 0.)], [(0., 0.)]) is None


def test_suggested_spec_scales_with_the_face():
    s = pr.suggested_spec(100.)
    assert (s.width, s.height, s.spacing, s.clearance, s.min_length) == (4., 12.5, 25., 4., 8.)
    small = pr.suggested_spec(10.)
    assert small.width == .8 and small.height == 2. * .8 and small.spacing == 4 * .8
    big = pr.suggested_spec(5000.)
    assert big.width == 6. and big.height == 25. and big.spacing == 200.


def test_suggested_width_fits_a_narrow_ring():
    ring = pr.suggested_spec(130., narrow=15.)
    assert ring.width == 3.75 and ring.clearance == 3.75 and ring.min_length == 7.5
    assert 15. - 2 * ring.clearance >= ring.min_length  # a rib across the ring survives both clearances
    assert ring.spacing == pr.suggested_spec(130.).spacing and ring.height == pr.suggested_spec(130.).height
    assert pr.suggested_spec(100., narrow=50.) == pr.suggested_spec(100.)  # a compact face: no change
    assert pr.suggested_spec(30., narrow=2.).width == .8
    with pytest.raises(pr.RibError):
        pr.suggested_spec(100., narrow=0.)


def test_suggested_height_stays_within_the_walls_and_extra_fields_pass_through():
    s = pr.suggested_spec(100., wall_height=6.75, grid=True, auto_angle=True)
    assert s.height == 6.75 and s.grid and s.auto_angle
    assert pr.suggested_spec(100., wall_height=3.).height == 3.
    assert pr.suggested_spec(100., wall_height=1.).height == 12.5  # walls too low to hold a rib: not used
    with pytest.raises(pr.RibError):
        pr.suggested_spec(0.)


def test_new_flags_default_off_and_must_be_booleans():
    s = pr.RibSpec()
    assert s.auto_angle is False and s.merge_coplanar is False
    for name in ('auto_angle', 'merge_coplanar'):
        with pytest.raises(pr.RibError):
            pr.RibSpec(**{name: 1})


def test_subtract_intervals_keeps_the_parts_outside_the_cuts():
    assert pr.subtract_intervals((0., 100.), []) == [(0., 100.)]
    assert pr.subtract_intervals((0., 100.), [(40., 50.), (-5., 3.), (90., 120.)]) == [(3., 40.), (50., 90.)]
    assert pr.subtract_intervals((0., 100.), [(60., 70.), (20., 30.)]) == [(0., 20.), (30., 60.), (70., 100.)]
    assert pr.subtract_intervals((0., 10.), [(-1., 11.)]) == []
    assert pr.subtract_intervals((0., 10.), [(10., 12.), (-3., 0.)]) == [(0., 10.)]  # touching cuts remove nothing


def test_clipped_area_of_crossing_footprints():
    sq = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    assert pr.clipped_area(sq(-50, -2, 50, 2), sq(-2, -50, 2, 50)) == pytest.approx(16.)  # full 90 degree crossing: w x w
    assert pr.clipped_area(sq(-50, -2, 50, 2), sq(-2, 1, 2, 50)) == pytest.approx(4.)  # the other rib ends 1 mm into it
    assert pr.clipped_area(sq(-50, -2, 50, 2), sq(10, -50, 14, 50)[::-1]) == pytest.approx(16.)  # clockwise clipper
    assert pr.clipped_area(sq(-50, -2, 50, 2), sq(60, -5, 70, 5)) == 0.
    import math
    s, c = math.sin(math.radians(60)), math.cos(math.radians(60))
    strip = [(-50 * c + 2 * s, -50 * s - 2 * c), (50 * c + 2 * s, 50 * s - 2 * c), (50 * c - 2 * s, 50 * s + 2 * c), (-50 * c - 2 * s, -50 * s + 2 * c)]
    assert pr.clipped_area(sq(-50, -2, 50, 2), strip) == pytest.approx(16. / s)  # 60 degrees: w x w / sin
