"""Region densification of a planar rib layout: extra line positions and stretch extension (CAD in real Rhino)."""
import math
import pytest
from experiments import part_ribs_regions as pr
from experiments.part_ribs import RibError


def test_extra_positions_divide_every_gap():
    assert pr.extra_positions([-40., 0., 40.], 2, 40., -50., 50.) == [-20., 20.]
    assert pr.extra_positions([0., 30.], 3, 30., -1., 31.) == [10., 20.]


def test_extra_positions_continue_beyond_the_outer_lines_inside_the_extent():
    # spacing 40 / 2 = 20 beyond -40 and 40, up to the extent (-75, 75)
    assert pr.extra_positions([-40., 0., 40.], 2, 40., -75., 75.) == [-60., -20., 20., 60.]
    # a single line: steps of spacing / factor both ways
    assert pr.extra_positions([0.], 2, 10., -12., 12.) == [-10., -5., 5., 10.]


def test_extra_positions_uneven_gaps_and_no_lines():
    assert pr.extra_positions([0., 10., 40.], 2, 25., 0., 40.) == [5., 25.]
    assert pr.extra_positions([], 2, 25., 0., 40.) == []


@pytest.mark.parametrize('factor', [1, 0, 2.0, True])
def test_factor_must_be_an_integer_of_at_least_two(factor):
    with pytest.raises(RibError):
        pr.extra_positions([0., 10.], factor, 10., -1., 11.)


def test_min_gap():
    assert pr.min_gap([0., 40.], [20.]) == 20.
    assert pr.min_gap([0.], []) == float('inf')


def test_merge_overlapping_and_touching_stretches():
    assert pr.merge([(5., 8.), (0., 3.), (3., 4.), (7., 10.)]) == [(0., 4.), (5., 10.)]


def test_extend_to_the_nearest_cross_lines_beyond_each_end():
    cross = [-80., -40., 0., 40., 80.]
    assert pr.extend_to_cross((-30., 10.), cross, -100., 100.) == (-40., 40.)
    assert pr.extend_to_cross((-40., 40.), cross, -100., 100.) == (-40., 40.)  # already on a cross line
    # no cross line beyond: just past the face extent, the face boundary ends the rib
    assert pr.extend_to_cross((85., 90.), cross, -100., 100.) == (80., 101.)
    assert pr.extend_to_cross((-95., -90.), [], -100., 100.) == (-101., 101.)


def test_families():
    assert pr.FAMILIES[0] == ('A', 'B') and pr.FAMILIES[1] == ('A',) and pr.FAMILIES[2] == ('B',)


def test_extra_positions_on_a_closed_spine_fill_the_gap_across_the_seam():
    # hoop positions -30, 0, 30 on a ring of 120: gaps 30, 30 and 60 across the seam
    assert pr.extra_positions_closed([0., 30., -30.], 2, 120.) == [-15., 15., 60.]
    assert pr.extra_positions_closed([], 2, 100.) == []
    with pytest.raises(RibError):
        pr.extra_positions_closed([0.], 1, 100.)


class V:
    def __init__(self, x, y, z):
        self.v = (x, y, z)

    def __mul__(self, o):
        return sum(a * b for a, b in zip(self.v, o.v))

    def __sub__(self, o):
        return V(*(a - b for a, b in zip(self.v, o.v)))


def test_region_acts_only_on_the_side_of_the_face_facing_its_plane():
    plane = type('P', (), dict(Origin=V(70., 0., 50.), ZAxis=V(1., 0., 0.)))()   # curve drawn on x = 70 beside a cylinder
    assert pr.toward(V(1., 0., 0.), V(60., 0., 50.), plane)        # near side, normal towards the curve
    assert not pr.toward(V(-1., 0., 0.), V(-60., 0., 50.), plane)  # far side, normal away
    top = type('P', (), dict(Origin=V(0., 0., 90.), ZAxis=V(0., 0., -1.)))()     # drawn above a dome, plane normal either way
    assert pr.toward(V(.5, 0., .86), V(80., 0., 25.), top)



def test_mean_direction():
    assert pr.mean_direction([(0., 0., 1.), (0., 0., 1.)]) == pytest.approx((0., 0., 1.))
    s = 2 ** -.5
    assert pr.mean_direction([(s, 0., s), (-s, 0., s)]) == pytest.approx((0., 0., 1.))
    assert pr.mean_direction([(1., 0., 0.), (-1., 0., 0.)]) is None       # a normal and its opposite: no view direction


def test_facing_cos_is_the_largest_turn_from_the_view():
    s = 2 ** -.5
    assert pr.facing_cos([(0., 0., 1.), (s, 0., s)], (0., 0., 1.)) == pytest.approx(s)          # 45 deg
    assert pr.facing_cos([(0., 0., 1.), (1., 0., 0.)], (0., 0., 1.)) == pytest.approx(0.)       # 90 deg: refused
    assert pr.facing_cos([(0., 0., 1.), (1., 0., 0.)], (0., 0., 1.)) < pr.FACING_MIN
    # a band round a cylinder over +-75 deg of its circumference: still accepted
    c = math.cos(math.radians(75.))
    assert pr.facing_cos([(math.sin(math.radians(a)), 0., math.cos(math.radians(a))) for a in range(-75, 76, 5)],
                         (0., 0., 1.)) == pytest.approx(c) and c >= pr.FACING_MIN
