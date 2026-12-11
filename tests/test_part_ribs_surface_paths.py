"""Ribs along curves on curved faces: sampling and run helpers (CAD checks run in real Rhino)."""
import pytest
from experiments import part_ribs_surface_paths as sp
from experiments.part_ribs import RibError


def test_sample_count_is_bounded():
    assert sp.sample_count(0., 1.) == sp.MIN_SAMPLES
    assert sp.sample_count(100., 1.) == 101
    assert sp.sample_count(1e6, 1.) == sp.MAX_SAMPLES
    assert sp.sample_count(10., .5, 50, 4000) == 50


def test_runs_of_true_flags():
    assert sp.runs([True, True, False, True, False, False, True]) == [(0, 1), (3, 3), (6, 6)]
    assert sp.runs([False, False]) == [] and sp.runs([True] * 3) == [(0, 2)]


def test_end_cut():
    assert sp.end_cut('OPEN', 4.) == 4. and sp.end_cut('WALL', 4.) == 0. and sp.end_cut('FREE', 4.) == 0. and sp.end_cut('RIB', 4.) == 0.
    with pytest.raises(RibError):
        sp.end_cut('X', 1.)


def test_common_top_retry_leaves_plate_ribs_alone():
    # Plate ribs (straight lines, flat plates) have no frames to rebuild taller: the retry is skipped, nothing touched.
    rows = [dict(rib='S1', plate=True, solid='as built')]
    assert sp.clip_to_common_top(None, None, rows) is False
    assert rows[0]['solid'] == 'as built' and 'common_top' not in rows[0]


class _P:
    def __init__(self, x):
        self.x = x

    def DistanceTo(self, other):
        return abs(self.x - other.x)


class _Core:
    """A fake centre curve: ClosestPoints to another fake gives points apart by the larger of the two gaps."""
    def __init__(self, gap):
        self.gap = gap

    def ClosestPoints(self, other):
        return True, _P(0.), _P(max(self.gap, other.gap))


def test_curve_rib_pairs_lists_every_crossing_of_different_curves():
    spec = type('S', (), dict(width=4.))()
    kept = [dict(rib='S1.s0', core=_Core(0.)), dict(rib='S1.s1', core=_Core(0.)), dict(rib='S2.s0', core=_Core(1.)),
            dict(rib='S3.s0', core=_Core(9.))]
    assert sp.curve_rib_pairs(None, kept, spec) == [('S1.s0', 'S2.s0'), ('S1.s1', 'S2.s0')]
    assert sp.curve_ribs_crossing(None, kept, spec) == ('S1.s0', 'S2.s0')
    assert sp.curve_rib_pairs(None, kept[:2] + kept[3:], spec) == []


def test_flat_frame_removes_the_chord_part_of_up():
    c, u = sp.flat_frame((3., 0., 4.), (0., 0., 2.))
    assert c == pytest.approx((.6, 0., .8)) and u == pytest.approx((-.8, 0., .6))
    assert sum(a * b for a, b in zip(c, u)) == pytest.approx(0.)


def test_flat_frame_refuses_up_along_the_chord_and_a_zero_chord():
    with pytest.raises(RibError, match='平顶'):
        sp.flat_frame((1., 0., 0.), (-2., 0., 0.))
    with pytest.raises(RibError, match='弦线长度为零'):
        sp.flat_frame((0., 0., 0.), (0., 0., 1.))


def test_flat_heights_are_the_set_height_at_the_highest_root():
    assert sp.flat_heights([0., 2.5, 5.], 5., 10.) == [15., 12.5, 10.]


class _V(tuple):
    """A 3-vector with +, -, scalar * and dot * (what blocked_by and flat_height_at use)."""
    def __new__(cls, *c):
        return tuple.__new__(cls, c)

    def __add__(self, o):
        return _V(*(a + b for a, b in zip(self, o)))

    def __sub__(self, o):
        return _V(*(a - b for a, b in zip(self, o)))

    def __mul__(self, o):
        return sum(a * b for a, b in zip(self, o)) if isinstance(o, tuple) else _V(*(a * o for a in self))


class _Solid:
    def IsPointInside(self, q, tol, strict):
        return True


class _Box:
    def Contains(self, q):
        return True


def test_flat_height_at_is_the_gap_to_the_straight_top():
    row = dict(flat=dict(origin=_V(0., 0., 0.), up=_V(0., 0., 1.), s_max=5.))
    assert sp.flat_height_at(row, _V(3., 0., 5.), 10.) == 10.
    assert sp.flat_height_at(row, _V(9., 0., 1.), 10.) == 14.


def test_a_flat_top_runs_across_a_regular_rib_it_stands_taller_than():
    # the regular rib: the slab |x| < 1, 10 high; the plate's section at x = 0
    blk = dict(o=_V(0., 0., 0.), d=_V(1., 0., 0.), half=1., height=10., box=_Box(), solid=_Solid())
    spec = type('S', (), dict(height=10.))()
    body, n = [_V(0., 0., 0.)], _V(0., 0., 1.)
    assert sp.blocked_by(None, [blk], body, n, spec) == 0                          # the set height: cut (as before)
    assert sp.blocked_by(None, [blk], body, n, spec, height=10.1) == 0            # within TALLER: still cut
    assert sp.blocked_by(None, [blk], body, n, spec, height=14.) is None
    assert sp.blocked_by(None, [blk], body, n, spec, height=float('-inf')) == 0   # touching, whatever the heights
    assert sp.blocked_by(None, [blk], [_V(5., 0., 0.)], n, spec, height=float('-inf')) is None


def test_flat_crossings_decide_each_crossing_as_a_whole():
    touched = [None, 0, 0, 0, None, None, 1, 1, None]
    # rib 0 (10 high): the plate is 10.1 .. 10.3 there, the neighbour sample 10.25: over TALLER somewhere -> runs across
    # rib 1 (10 high): 10.0 .. 10.15 with its neighbours -> cut, its whole run kept
    heights = [10.25, 10.1, 10.15, 10.3, 10.2, 10.1, 10.05, 10.0, 10.15]
    hit, passes, nodes = sp.flat_crossings(touched, heights, [10., 10.])
    assert hit == [None, None, None, None, None, None, 1, 1, None] and passes == {0} and nodes == set()
    # per sample rib 0's run would have been cut in part (10.1, 10.15 <= 10.2): the bits of plate inside it
    assert sp.flat_crossings(touched, [10.] * 9, [10., 10.]) == (touched, set(), set())
    assert sp.flat_crossings([0, 0], [10., 10.21], [10.]) == ([None, None], {0}, set())


def test_flat_crossings_keep_the_cuts_beside_a_node_on_the_retry():
    touched = [None, 0, 0, None, None, 1, 1, None, None, None, 0, None]
    tall = [15.] * 12
    assert sp.flat_crossings(touched, tall, [10., 10.])[:2] == ([None] * 12, {0, 1})
    # within 3 samples of each other, the crossings of ribs 0 and 1 are beside a node: both kept; the last one runs across
    hit, passes, nodes = sp.flat_crossings(touched, tall, [10., 10.], node_gap=3)
    assert hit == touched[:10] + [None, None] and passes == {0} and nodes == {1, 2, 5, 6}


def test_pockets_fillable_needs_small_pockets_and_a_limit():
    assert sp.pockets_fillable([.35], 64.) and sp.pockets_fillable([.35, 2.], 64.)
    assert not sp.pockets_fillable([], 64.) and not sp.pockets_fillable([.35, 65.], 64.)
    assert not sp.pockets_fillable([.35], None)


class _Brep:
    def __init__(self, orient, volume, valid=True):
        self.SolidOrientation, self.volume, self.IsValid, self.IsSolid = orient, volume, valid, True

    def GetBoundingBox(self, accurate):
        return type('B', (), dict(Center=type('P', (), dict(X=1., Y=2., Z=3.))()))()


class _Rt:
    class Geometry:
        class BrepSolidOrientation:
            Inward, Outward = 'in', 'out'

        class VolumeMassProperties:
            @staticmethod
            def Compute(b, *flags):
                return type('M', (), dict(Volume=b.volume))()


def test_fill_pockets_keeps_the_outer_shell_and_lists_the_pockets():
    outer, pocket = _Brep('out', 1000.), _Brep('in', -.35)
    filled = []
    assert sp.fill_pockets(_Rt, [outer, pocket], 64., filled) is outer
    assert filled == [dict(volume_mm3=.35, at=[1., 2., 3.])]
    filled = []
    assert sp.fill_pockets(_Rt, [outer, _Brep('in', -100.)], 64., filled) is None and filled == []  # too big: still an error
    assert sp.fill_pockets(_Rt, [outer, _Brep('out', 5.)], 64., filled) is None  # two bodies, not a pocket
    assert sp.fill_pockets(_Rt, [outer, pocket], None, filled) is None  # not asked
    assert sp.fill_pockets(_Rt, [_Brep('out', 1000., valid=False), pocket], 64., filled) is None and filled == []
