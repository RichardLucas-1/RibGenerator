"""Local (curve-driven) solid ribs: end rules and side shortening (CAD checks run in real Rhino)."""
import pytest
from experiments import part_ribs, part_ribs_paths as pp


def test_end_cut_keeps_clearance_only_at_holes_and_free_edges():
    assert pp.end_cut('OPEN', 4.) == 4.
    assert pp.end_cut('WALL', 4.) == 0. and pp.end_cut('FREE', 4.) == 0.
    with pytest.raises(part_ribs.RibError):
        pp.end_cut('SQUARE', 4.)


@pytest.mark.parametrize('on_boundary, curve_end, wall, kind', [
    (True, False, True, 'WALL'), (True, False, False, 'OPEN'),
    (True, True, True, 'WALL'),       # curve snapped onto the wall foot: the wall rule wins
    (False, True, False, 'FREE')])
def test_piece_end_kind(on_boundary, curve_end, wall, kind):
    assert pp.piece_end_kind(on_boundary, curve_end, wall) == kind


def test_piece_cut_inside_face_is_an_error():
    with pytest.raises(part_ribs.RibError):
        pp.piece_end_kind(False, False, False)


class Line:
    """Straight core from 0 to length (parameter = arc length), as much of a Rhino curve as side_body uses."""
    def __init__(self, a, b):
        self.a, self.b = a, b

    def GetLength(self):
        return self.b - self.a

    def LengthParameter(self, s):
        return True, self.a + s

    def Trim(self, t0, t1):
        return Line(t0, t1)


def caps(start, end):
    return [dict(t=start), dict(t=end)]


def test_square_and_free_ends_keep_the_core():
    core = Line(0., 50.)
    assert pp.side_body(core, caps((0.,) * 9, (0.,) * 9), 'P1') is core
    assert pp.side_body(core, caps((-.5,) * 9, (.5,) * 9), 'P1') is core  # square ends into walls lie beyond


def test_oblique_wall_shortens_the_sides_to_the_nearest_cap_point():
    body = pp.side_body(Line(0., 50.), caps((-.5, .2, 1.5), (2., -1.25, .5)), 'P1')
    assert (body.a, body.b) == (1.5, 48.75)


def test_nothing_left_after_both_walls_is_an_error():
    with pytest.raises(part_ribs.RibError):
        pp.side_body(Line(0., 3.), caps((2.,), (-1.5,)), 'P1')


def test_hole_clearance_without_a_built_result_is_the_clearance():
    from experiments import part_ribs_paths as paths
    from experiments.part_ribs import RibSpec
    assert paths.hole_clearance(None, None, None, None, RibSpec(clearance=4.)) == 4.
