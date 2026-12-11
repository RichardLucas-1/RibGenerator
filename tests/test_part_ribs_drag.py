import math

import pytest

from experiments import part_ribs_drag as drag


def test_axes_of_a_rib_along_x_on_an_upward_face():
    d, a, v = drag.family_axes((0., 5., 0.), (10., 5., 0.), (1., 0., 0.), (0., 0., 2.))
    assert d == pytest.approx((1., 0., 0.)) and a == pytest.approx((0., 1., 0.)) and v == pytest.approx(5.)


def test_axes_ignore_a_rib_leaving_the_face_plane():
    d, a, v = drag.family_axes((0., 0., 0.), (10., 0., 3.), (0., 0., 0.), (0., 0., 1.))
    assert d == pytest.approx((1., 0., 0.)) and a == pytest.approx((0., 1., 0.))


def test_spacing_is_the_distance_across_from_the_chosen_rib():
    d, a, v = drag.family_axes((0., 5., 0.), (10., 5., 0.), (0., 0., 0.), (0., 0., 1.))
    assert drag.spacing_at((3., 27., 0.), (0., 0., 0.), a, v) == pytest.approx(22.)
    assert drag.spacing_at((-40., -10., 4.), (0., 0., 0.), a, v) == pytest.approx(15.)  # along and above do not count


@pytest.mark.parametrize('point, angle, expected', [((10., 10., 0.), 0., 45.), ((-10., 10., 0.), 0., -45.),
                                                     ((0., 10., 0.), 30., -60.), ((10., 0., 0.), 30., 30.),
                                                     ((-10., 0., 0.), 30., 30.)])
def test_angle_turns_the_ribs_toward_the_point(point, angle, expected):
    d = (math.cos(math.radians(0.)), 0., 0.)  # the ribs now run along x (their angle is `angle` in the face frame)
    a = (0., 1., 0.)
    assert drag.angle_at(point, (0., 0., 0.), d, a, angle) == pytest.approx(expected)


def test_angle_none_on_the_origin_and_wrapped():
    assert drag.angle_at((0., 0., 0.), (0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0.) is None
    assert drag.wrap_angle(90.) == -90. and drag.wrap_angle(-90.) == -90. and drag.wrap_angle(135.) == -45.


def test_sketch_lines_and_offsets():
    assert drag.spaced_offsets(5., 10., 30.) == [-25., -15., -5., 5., 15., 25.]
    assert len(drag.spaced_offsets(0., .01, 1e6)) <= 61 and drag.spaced_offsets(3., 0., 10.) == [3.]
    (s, e), = drag.sketch_lines((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), [5.], 20.)
    assert s == pytest.approx((-20., 5., 0.)) and e == pytest.approx((20., 5., 0.))
