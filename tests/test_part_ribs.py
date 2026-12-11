"""Planar-face solid ribs: parameters and centre-line placement (CAD checks run in real Rhino)."""
import math
import pytest
from experiments import part_ribs as pr


def test_defaults_are_valid_and_machinable():
    s = pr.RibSpec()
    assert s.width > 0 and s.height > 0 and s.embed > pr.CAD_TOL and s.clearance >= 0


@pytest.mark.parametrize('kw', [dict(width=0), dict(height=-1), dict(spacing=0), dict(embed=0.), dict(embed=.0005),
                                dict(clearance=-1), dict(count=-1), dict(count=1.5), dict(count=True),
                                dict(width=math.nan), dict(angle=math.inf), dict(height=True),
                                dict(spacing_b=-1.), dict(offset_a=math.nan), dict(offset_b=True),
                                dict(mesh_ready=1)])
def test_invalid_parameters_are_rejected(kw):
    with pytest.raises(pr.RibError):
        pr.RibSpec(**kw)


def test_spacing_offsets_are_centred_and_inside():
    s = pr.RibSpec(spacing=25.)
    v = pr.offsets(-60., 60., s)
    assert v == [-50., -25., 0., 25., 50.]
    assert all(-60 < x < 60 for x in v)


def test_spacing_offsets_on_asymmetric_extent_centre_on_midpoint():
    v = pr.offsets(10., 70., pr.RibSpec(spacing=20.))
    assert v == [20., 40., 60.]


def test_count_offsets_divide_extent_evenly():
    v = pr.offsets(0., 100., pr.RibSpec(count=3))
    assert v == [25., 50., 75.]


def test_extent_must_have_width():
    with pytest.raises(pr.RibError):
        pr.offsets(5., 5., pr.RibSpec())


def test_spacing_wider_than_face_gives_single_centre_rib():
    assert pr.offsets(0., 10., pr.RibSpec(spacing=30.)) == [5.]


def test_offset_shifts_the_whole_family():
    assert pr.offsets(-60., 60., pr.RibSpec(spacing=25., offset_a=5.)) == [-45., -20., 5., 30., 55.]
    assert pr.offsets(-60., 60., pr.RibSpec(spacing=25., offset_a=30.)) == [-45., -20., 5., 30., 55.]  # one spacing further: same grid


def test_second_family_has_its_own_spacing_and_offset():
    s = pr.RibSpec(spacing=25., spacing_b=20., offset_a=7., offset_b=-3.)
    assert pr.offsets(0., 100., s, second=True) == [7., 27., 47., 67., 87.]
    assert pr.offsets(0., 100., s) == [7., 32., 57., 82.]


def test_defaults_keep_the_centred_single_spacing_grid():
    s = pr.RibSpec(spacing=25.)
    assert s.family(False) == (25., 0.) and s.family(True) == (25., 0.)
    assert pr.offsets(-60., 60., s, second=True) == pr.offsets(-60., 60., s) == [-50., -25., 0., 25., 50.]


def test_explicit_positions_replace_spacing_and_take_the_offset():
    s = pr.RibSpec(spacing=25., positions_a=(15., -20., 0.), offset_a=2.)
    assert pr.offsets(-60., 60., s) == [-18., 2., 17.]
    assert pr.outside_positions(-60., 60., s) == []
    assert pr.offsets(0., 100., pr.RibSpec(positions_b=(-30., 0., 60.)), second=True) == [20., 50.]
    assert pr.outside_positions(0., 100., pr.RibSpec(positions_b=(-30., 0., 60.)), second=True) == [60.]


def test_positions_win_over_count_and_spacing():
    s = pr.RibSpec(count=3, spacing=10., positions_a=(0.,))
    assert pr.offsets(0., 100., s) == [50.]


@pytest.mark.parametrize('kw', [dict(positions_a=[0., 10.]), dict(positions_a=(0., math.nan)), dict(positions_b=(0., True)),
                                dict(width=4., positions_a=(0., 3.)), dict(double_sided=1), dict(hole_rings=1),
                                dict(ring_width=-1.), dict(ring_width=math.inf)])
def test_invalid_positions_are_rejected(kw):
    with pytest.raises(pr.RibError):
        pr.RibSpec(**kw)


def test_lines_hitting_a_hole_move_to_the_nearer_side_of_its_band():
    # hole across 40..50, width 4, clearance 3 -> band 35..55
    new, moves, skipped = pr.avoid_positions([10., 42., 53., 80.], [(35., 55.)], 0., 100., 4.)
    assert new == [10., 35., 55., 80.]
    assert [(m['position'], m['moved_to']) for m in moves] == [(53., 55.), (42., 35.)] and skipped == []


def test_overlapping_hole_bands_merge_and_lines_on_a_band_edge_stay():
    new, moves, skipped = pr.avoid_positions([35., 50., 61.], [(35., 55.), (52., 70.)], 0., 100., 4.)
    assert new == [35., 70.] and moves[0]['moved_to'] == 70. and skipped[0]['reason'] == 'TOO_CLOSE_TO_ANOTHER_RIB'
    assert skipped[0]['position'] == 50.  # 50 -> 35 would sit on the line already at 35


def test_a_line_with_no_room_on_the_face_is_skipped():
    new, moves, skipped = pr.avoid_positions([5.], [(-10., 20.)], 0., 100., 4.)
    assert new == [20.] and moves[0]['moved_to'] == 20.
    new, moves, skipped = pr.avoid_positions([5.], [(-10., 120.)], 0., 100., 4.)
    assert new == [] and skipped == [dict(position=5., reason='NO_ROOM_IN_FACE')]


def test_avoid_and_rings_are_exclusive():
    with pytest.raises(pr.RibError):
        pr.RibSpec(hole_rings=True, avoid_holes=True)
    with pytest.raises(pr.RibError):
        pr.RibSpec(avoid_holes=1)


def test_capped_height_keeps_the_rib_top_below_the_lowest_wall():
    walls = dict(samples=50, min_mm=6.75, max_mm=6.75)
    assert pr.capped_height(pr.RibSpec(height=10.), walls) == 6.75
    assert pr.capped_height(pr.RibSpec(height=10., wall_gap=2.5), walls) == 4.25
    assert pr.capped_height(pr.RibSpec(height=3.), walls) == 3.  # never raised
    with pytest.raises(pr.RibError, match='没有外壁'):
        pr.capped_height(pr.RibSpec(), dict(samples=0))
    with pytest.raises(pr.RibError, match='太矮'):
        pr.capped_height(pr.RibSpec(wall_gap=6.), walls)
    with pytest.raises(pr.RibError):
        pr.RibSpec(wall_gap=-1.)


def test_rib_with_sides_ending_apart_is_built_fitted(monkeypatch):
    monkeypatch.setattr(pr, 'fitted_rib_solid', lambda rt, frame, row, spec: 'FITTED')
    row = dict(rib='A.s0', corners=dict(o=None, start=(-0.5, 1.7), end=(50., 50.)))
    assert pr.rib_solid(None, None, row, pr.RibSpec()) == 'FITTED'
    row['corners']['start'] = (-0.5, -0.5 + 1e-12)  # square end within float noise: plain box path
    with pytest.raises(AttributeError):  # the box path needs Rhino (rt is None here), so it was taken
        pr.rib_solid(None, None, dict(row, start=None, end=None, along=None), pr.RibSpec())


def test_divided_positions_make_equal_pockets_including_the_wall_ones():
    lines, pocket, used = pr.divided_positions(-50., 50., 4., 24.5)
    assert lines == [-26., 0., 26.] and pocket == 22. and used == 26.  # pockets: 22 | 4 | 22 | 4 | 22 | 4 | 22
    lines, pocket, used = pr.divided_positions(-90., 90., 4., 24.5)
    assert lines == [-69., -46., -23., 0., 23., 46., 69.] and pocket == 19.
    with pytest.raises(pr.RibError):
        pr.divided_positions(0., 3., 4., 1.)


def test_margin_is_negative_inside_a_band():
    bands = [(0., 5.), (10., 12.)]
    assert pr.margin(2.5, bands) == -2.5 and pr.margin(7., bands) == 2. and pr.margin(5., bands) == 0.


def test_whole_family_moves_by_the_smallest_clear_shift():
    at = lambda d: [d + 10 * k for k in range(-2, 3)]
    d, lines, clear = pr.shifted_layout(at, [(18., 26.)], 10.)
    assert clear and d == pytest.approx(-2.) and all(pr.margin(v, [(18., 26.)]) >= 0 for v in lines)
    assert [b - a for a, b in zip(lines, lines[1:])] == pytest.approx([10.] * 4)  # spacing unchanged


def test_without_a_clear_shift_the_least_bad_one_is_reported():
    d, lines, clear = pr.shifted_layout(lambda d: [d], [(-100., 100.)], 10.)
    assert not clear and abs(d) == pytest.approx(5.)


@pytest.mark.parametrize('kw', [dict(wall_layout=3), dict(wall_layout=True), dict(wall_layout=2, positions_a=(0.,)),
                                dict(wall_layout=2, count=3)])
def test_invalid_wall_layouts_are_rejected(kw):
    with pytest.raises(pr.RibError):
        pr.RibSpec(**kw)


def test_probes_hold_raises_on_a_failed_top_probe_and_names_the_ribs():
    from experiments.part_ribs import RibError, probes_hold
    probes_hold(dict(checked=6, failures=[]))  # all held: nothing raised
    with pytest.raises(RibError) as err:
        probes_hold(dict(checked=9, failures=[dict(rib='Z1.1', q=.25), dict(rib='Z1.1', q=.5), dict(rib='Z1.2', q=.5)]))
    msg = str(err.value)
    assert msg.startswith('分区筋筋顶检查不通过：2 根筋（Z1.1、Z1.2）')
    with pytest.raises(RibError, match='^加密筋'):
        probes_hold(dict(failures=[dict(rib='D3', q=.5)]))
    with pytest.raises(RibError, match='^局部筋.*（P1、P2、P3、P4 等）'):
        probes_hold(dict(failures=[dict(rib='P{}'.format(k), q=.5) for k in range(1, 6)]))
    with pytest.raises(RibError, match='^分区筋'):
        probes_hold(dict(failures=[dict(rib='D1', q=.5)]), '分区筋')


def test_no_ribs_message_names_the_clearance_when_it_cut_the_pieces_too_short():
    from experiments.part_ribs import RibSpec, no_ribs_message
    spec = RibSpec(width=5.2, height=16.25, spacing=32.5, clearance=5.2, min_length=10.4)
    plain = '没有可生成的筋段（全部过短或面上没有筋线）'
    assert no_ribs_message([dict(status='DROPPED_TOO_SHORT', end_cut_mm=[0., 0.])], spec) == plain
    rows = [dict(status='DROPPED_TOO_SHORT', side_cuts=[[1., 2.]]), dict(status='DROPPED_TOO_SHORT', end_cut_mm=[0., 3.1]),
            dict(status='DROPPED_TOO_SHORT', side_stretches=[[0., 4.]]), dict(status='OK', side_cuts=[[1., 2.]]),
            dict(status='DROPPED_TOO_SHORT')]
    assert no_ribs_message(rows, spec) == plain + '：其中 3 段是为了离孔边或自由边保持留距 5.2 mm 截短后不足最短长度 10.4 mm，可减小留距或筋宽'
    assert no_ribs_message(rows, RibSpec(width=5.2, clearance=0., min_length=10.4)) == plain
