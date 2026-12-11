"""Pure helpers and calling contract of the curved zoned layout (experiments/part_ribs_zones_curved.py)."""
import pytest

from experiments import part_ribs, part_ribs_zones as pz, part_ribs_zones_curved as zc


def test_signed_offset_open_spine_is_plain_difference():
    assert zc.signed_offset(30., 50., 200., False) == -20.
    assert zc.signed_offset(170., 50., 200., False) == 120.


def test_signed_offset_closed_spine_takes_the_shorter_way_round():
    assert zc.signed_offset(10., 190., 200., True) == pytest.approx(20.)
    assert zc.signed_offset(190., 10., 200., True) == pytest.approx(-20.)
    assert zc.signed_offset(50., 50., 200., True) == pytest.approx(0.)


def test_splits_cuts_a_stretch_at_the_inner_parameters_only():
    assert zc.splits(0., 10., []) == [(0., 10.)]
    assert zc.splits(0., 10., [7., 3.]) == [(0., 3.), (3., 7.), (7., 10.)]
    assert zc.splits(0., 10., [0., 10., 12.]) == [(0., 10.)]  # at the ends or outside: no cut


def test_nearest_out_takes_the_nearest_rib_beyond_each_end_else_the_piece_end():
    assert zc.nearest_out([1., 2., 8., 9.], 3., 6., 0., 12.) == (2., 8.)
    assert zc.nearest_out([8.], 3., 6., 0., 12.) == (0., 8.)
    assert zc.nearest_out([], 3., 6., 0., 12.) == (0., 12.)
    assert zc.nearest_out([3., 6.], 3., 6., 0., 12.) == (3., 6.)  # a rib right at the zone boundary counts


class Face:
    def __init__(self, planar):
        self.planar = planar


class Faces(list):
    @property
    def Count(self):
        return len(self)


class Part:
    IsValid = IsSolid = True

    def __init__(self, planar):
        self.Faces = Faces([Face(planar)])


class RT:
    class Geometry:
        Brep = Part


def test_build_zones_hands_a_curved_face_to_the_curved_module(monkeypatch):
    seen = {}
    monkeypatch.setattr(pz.part_ribs_curved, 'is_planar', lambda face: face.planar)
    monkeypatch.setattr(zc, 'build_zones_curved', lambda *a: seen.setdefault('args', a) and ('R', {}, []))
    out = pz.build_zones(RT, Part(False), 0, part_ribs.RibSpec(), ['z'], pz.ZoneSpec(join=1), preview=True)
    assert out == ('R', {}, [])
    assert seen['args'][3:] == (part_ribs.RibSpec(), ['z'], pz.ZoneSpec(join=1), (), (), True)


def test_curved_zones_refuse_the_frame_join_and_local_ribs_before_any_geometry():
    part = Part(False)
    with pytest.raises(part_ribs.RibError, match='延伸到主筋'):
        zc.build_zones_curved(RT, part, 0, part_ribs.RibSpec(), ['z'], pz.ZoneSpec(join=0))
    with pytest.raises(part_ribs.RibError, match='局部筋'):
        zc.build_zones_curved(RT, part, 0, part_ribs.RibSpec(), ['z'], pz.ZoneSpec(join=1), paths=['p'])
    with pytest.raises(part_ribs.RibError, match='没有分区曲线'):
        zc.build_zones_curved(RT, part, 0, part_ribs.RibSpec(), [], pz.ZoneSpec(join=1))
    with pytest.raises(part_ribs.RibError, match='不存在'):
        zc.build_zones_curved(RT, part, 0, part_ribs.RibSpec(), ['z'], pz.ZoneSpec(join=1, each=((3, 10., None, None),)))


class Vec:
    def __init__(self, *xyz):
        self.xyz = xyz

    def __mul__(self, other):
        if isinstance(other, Vec):
            return sum(a * b for a, b in zip(self.xyz, other.xyz))
        return Vec(*(a * other for a in self.xyz))

    def __add__(self, other):
        return Vec(*(a + b for a, b in zip(self.xyz, other.xyz)))


def test_crossing_angle_is_between_0_and_90_degrees_whatever_the_tangent_directions():
    assert zc.crossing_angle(Vec(1, 0, 0), Vec(0, 2, 0)) == pytest.approx(90.)
    assert zc.crossing_angle(Vec(1, 0, 0), Vec(-1, 1, 0)) == pytest.approx(45.)
    assert zc.crossing_angle(Vec(1, 0, 0), Vec(-3, 0, 0)) == pytest.approx(0.)
    assert zc.crossing_angle(Vec(0, 0, 0), Vec(1, 0, 0)) == 0.


def test_into_moves_the_cut_along_its_normal_into_the_rib_it_ends_on():
    cut = dict(rib='A[+0.0]', origin=Vec(0, 2, 0), normal=Vec(0, -1, 0), far=False)
    moved = zc.into(cut)
    assert moved['origin'].xyz == pytest.approx((0, 2 - zc.INTO, 0))
    assert moved['into_mm'] == zc.INTO and moved['rib'] == 'A[+0.0]'
    assert cut['origin'].xyz == (0, 2, 0)  # the input cut is left as it was


def test_on_a_cylinder_or_cone_only_axial_or_hoop_zone_families_are_accepted():
    assert zc.along_axis_or_round(0.) and zc.along_axis_or_round(90.)
    assert zc.along_axis_or_round(zc.AXIS_TOL_DEG) and zc.along_axis_or_round(90. - zc.AXIS_TOL_DEG)
    assert not zc.along_axis_or_round(45.) and not zc.along_axis_or_round(1.)
