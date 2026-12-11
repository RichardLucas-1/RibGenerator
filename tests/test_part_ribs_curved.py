"""Curved-face solid ribs: spine arc-length positions and planar / curved routing (CAD is faked)."""
from types import SimpleNamespace as NS
import pytest
from experiments import part_ribs, part_ribs_curved as curved


@pytest.fixture(autouse=True)
def no_quick_check(request, monkeypatch):
    """The quick two-Boolean volume check needs Rhino; tests with fakes take the per-solid path."""
    if 'quick' not in request.node.name:
        monkeypatch.setattr(curved, 'quick_volume_check', lambda *a, **k: None)


def test_open_spine_is_centred_and_keeps_clear_of_ends():
    assert curved.spine_positions(60., 120., 25., False, 2.) == [10., 35., 60., 85., 110.]
    assert curved.spine_positions(5., 120., 25., False, 2.) == [5., 30., 55., 80., 105.]
    assert curved.spine_positions(1., 120., 25., False, 2.) == [26., 51., 76., 101.]  # centre itself too close to the end


def test_closed_spine_wraps_without_duplicates():
    s = curved.spine_positions(10., 100., 25., True, 2.)
    assert len(s) == 3 and sorted(round(x, 9) for x in s) == [10., 35., 85.]
    s = curved.spine_positions(0., 314.159, 25., True, 2.)
    assert len(s) == 11 and len(set(round(x, 6) for x in s)) == 11


def test_spine_rejects_bad_input():
    with pytest.raises(part_ribs.RibError):
        curved.spine_positions(0., 0., 25., False, 2.)


def face(planar):
    return NS(UnderlyingSurface=lambda: NS(TryGetPlane=lambda tol: (planar, None)))


def test_build_any_routes_planar_faces_to_planar_builder(monkeypatch):
    monkeypatch.setattr(curved.part_ribs, 'measure_walls', lambda rt, p, fi, s: dict(samples=0))
    part = NS(Faces=type('Faces', (), {'Count': 2, '__getitem__': lambda self, i: face(i == 0)})())
    calls = []
    planar_report = dict(ribs=[], part_volume_mm3=100., result_volume_mm3=100., expected_volume_mm3=100.,
                         volume_relative_error=0.)
    monkeypatch.setattr(curved.part_ribs, 'build', lambda rt, p, fi, s, *rest: (calls.append(('planar', fi)) or ('R', planar_report, ())))
    monkeypatch.setattr(curved, 'build', lambda rt, p, fi, s, *rest: (calls.append(('curved', fi)) or ('C', dict(route='CURVED_SECTION_PLANE'), ())))
    report = curved.build_any(None, part, 0, part_ribs.RibSpec())[1]
    assert report['route'] == 'PLANAR' and report['volume_check'] == 'UNION_INCLUSION_EXCLUSION'
    assert report['volume_relative_error_analytic'] == 0. and report['volume_relative_error'] == 0.
    assert curved.build_any(None, part, 1, part_ribs.RibSpec())[1]['route'] == 'CURVED_SECTION_PLANE'
    assert calls == [('planar', 0), ('curved', 1)]
    with pytest.raises(part_ribs.RibError):
        curved.build_any(None, part, 5, part_ribs.RibSpec())


def box(lo, hi):
    return NS(GetBoundingBox=lambda accurate: NS(Min=lo, Max=hi))


def test_boxes_touch_marks_overlapping_rib_boxes_only():
    a = dict(solid=box((0., 0., 0.), (10., 2., 5.)))
    assert curved.boxes_touch(None, a, dict(solid=box((4., -5., 0.), (6., 5., 5.)))) == 1
    assert curved.boxes_touch(None, a, dict(solid=box((10.0005, 0., 0.), (12., 2., 5.)))) == 1  # touching within CAD_TOL
    assert curved.boxes_touch(None, a, dict(solid=box((11., 0., 0.), (12., 2., 5.)))) == 0


def test_spine_centre_shift_is_reduced_to_half_a_spacing():
    assert curved.shifted_centre(100., 0., 25.) == 100.
    assert curved.shifted_centre(100., 30., 25.) == pytest.approx(105.)
    assert curved.shifted_centre(100., -5., 25.) == pytest.approx(95.)
    assert curved.shifted_centre(100., 12.5, 25.) == pytest.approx(87.5)


def test_spine_targets_follow_positions_on_open_and_closed_spines():
    s = part_ribs.RibSpec(width=2., positions_a=(-30., 0., 25.), offset_a=5.)
    assert curved.spine_targets(40., 100., False, s, False) == ([15., 45., 70.], [])
    assert curved.spine_targets(40., 60., False, s, False) == ([15., 45.], [25.])  # 70 > 60 - 1
    inside_, out = curved.spine_targets(40., 60., True, s, False)
    assert inside_ == pytest.approx([15., 45., 10.]) and out == []


def test_spine_targets_without_positions_keep_the_spacing_layout():
    s = part_ribs.RibSpec(width=4., spacing=25.)
    assert curved.spine_targets(60., 120., False, s, False) == (curved.spine_positions(60., 120., 25., False, 2.), [])


def test_double_sided_routes_planar_faces_and_rejects_curved(monkeypatch):
    part = NS(Faces=type('Faces', (), {'Count': 2, '__getitem__': lambda self, i: face(i == 0)})())
    monkeypatch.setattr(curved, 'build_double', lambda rt, p, fi, s, *rest: ('D', dict(route='PLANAR_DOUBLE'), ()))
    spec = part_ribs.RibSpec(double_sided=True)
    assert curved.build_any(None, part, 0, spec)[1]['route'] == 'PLANAR_DOUBLE'
    with pytest.raises(part_ribs.RibError):
        curved.build_any(None, part, 1, spec)


def test_hole_rings_go_first_and_ribs_use_the_face_left_after_them(monkeypatch):
    monkeypatch.setattr(curved.part_ribs, 'measure_walls', lambda rt, p, fi, s: dict(samples=0))
    calls = []
    rings = dict(rings_built=2, result_volume_mm3=120., expected_volume_mm3=121., volume_relative_error=1 / 120.)
    monkeypatch.setattr(curved.part_ribs, 'add_hole_rings',
                        lambda rt, p, fi, s: (calls.append(('rings', p, fi)) or ('PART+RINGS', 7, dict(rings), ('RING1', 'RING2'))))
    rep = dict(ribs=[], part_volume_mm3=100., result_volume_mm3=100., expected_volume_mm3=100., volume_relative_error=0.)
    monkeypatch.setattr(curved.part_ribs, 'build', lambda rt, p, fi, s, *rest: (calls.append(('ribs', p, fi)) or ('R', dict(rep), ('RIB',))))
    checks = []
    monkeypatch.setattr(curved, 'volume_check', lambda rt, part, v, rows, vol, crosses=None, same_family=False:
                        (checks.append((part, [r['rib'] for r in rows], same_family)) or (120., 0, 'UNION_INCLUSION_EXCLUSION')))
    rt = NS(Geometry=NS(VolumeMassProperties=NS(Compute=lambda b, *flags: NS(Volume=100.))))
    result, report, solids = curved.planar(rt, 'PART', 3, part_ribs.RibSpec(hole_rings=True))
    assert calls == [('rings', 'PART', 3), ('ribs', 'PART+RINGS', 7)]
    assert checks[0] == ('PART', ['R0', 'R1'], True)  # rings checked against the bare part, ring pairs included
    ring = report['hole_rings']
    assert ring['volume_relative_error'] == 0. and ring['volume_relative_error_analytic'] == 1 / 120.
    assert solids == ['RING1', 'RING2', 'RIB']
    result, report, solids = curved.planar(rt, 'PART', 3, part_ribs.RibSpec())
    assert report['hole_rings'] is None and solids == ['RIB'] and calls[-1] == ('ribs', 'PART', 3)


def test_avoid_holes_is_planar_only():
    part = NS(Faces=type('Faces', (), {'Count': 2, '__getitem__': lambda self, i: face(i == 0)})())
    with pytest.raises(part_ribs.RibError, match='让开孔'):
        curved.build_any(None, part, 1, part_ribs.RibSpec(avoid_holes=True))


def test_cap_to_wall_lowers_the_height_before_rings_and_ribs(monkeypatch):
    monkeypatch.setattr(curved.part_ribs, 'measure_walls', lambda rt, p, fi, s: dict(samples=40, min_mm=6.75, max_mm=6.75))
    seen = []
    rep = dict(ribs=[], part_volume_mm3=100., result_volume_mm3=100., expected_volume_mm3=100., volume_relative_error=0.)
    monkeypatch.setattr(curved.part_ribs, 'build', lambda rt, p, fi, s, *rest: (seen.append(s.height) or ('R', dict(rep), ())))
    report = curved.planar(None, 'PART', 0, part_ribs.RibSpec(height=10., cap_to_wall=True, wall_gap=2.5))[1]
    assert seen == [4.25] and report['walls']['height_requested'] == 10. and report['walls']['height_used'] == 4.25
    report = curved.planar(None, 'PART', 0, part_ribs.RibSpec(height=10.))[1]
    assert seen[-1] == 10. and report['walls']['rib_top_above_wall_mm'] == pytest.approx(3.25)


def test_wall_options_are_planar_only():
    part = NS(Faces=type('Faces', (), {'Count': 2, '__getitem__': lambda self, i: face(i == 0)})())
    for kw in (dict(cap_to_wall=True), dict(wall_layout=1)):
        with pytest.raises(part_ribs.RibError, match='外壁'):
            curved.build_any(None, part, 1, part_ribs.RibSpec(**kw))


def test_quick_check_decides_when_it_confirms_the_result(monkeypatch):
    slow = []
    monkeypatch.setattr(curved, 'volume_check', lambda *a, **k: (slow.append(1) or (123., 0, 'UNION_INCLUSION_EXCLUSION')))
    monkeypatch.setattr(curved, 'quick_volume_check', lambda rt, part, v, solids, vol: 1000. + 5e-7)
    assert curved.checked_volume(None, 'P', 900., 1000., [dict(rib='A', solid='S')], None) == (1000. + 5e-7, 'UNION_MINUS_INTERSECTION')
    assert slow == []


def test_quick_check_falls_back_when_it_fails_or_disagrees(monkeypatch):
    slow = []
    monkeypatch.setattr(curved, 'volume_check', lambda *a, **k: (slow.append(k.get('same_family')) or (999., 0, 'UNION_INCLUSION_EXCLUSION')))
    for quick in (None, 1000.01):
        monkeypatch.setattr(curved, 'quick_volume_check', lambda rt, part, v, solids, vol, q=quick: q)
        assert curved.checked_volume(None, 'P', 900., 1000., [dict(rib='A', solid='S')], None, same_family=True) ==             (999., 'UNION_INCLUSION_EXCLUSION')
    assert slow == [True, True]


def test_cap_to_wall_without_walls_is_a_stated_refusal_not_a_crash():
    spec = part_ribs.RibSpec(width=4., height=10., spacing=25., cap_to_wall=True)
    with pytest.raises(part_ribs.RibError, match='没有外壁'):
        curved.capped(spec, dict(samples=0))
    assert curved.capped(spec, dict(samples=5, min_mm=8.)).height <= 8.


def test_wrapped_spine_distance_takes_the_shorter_way_round_on_closed_spines():
    assert curved.wrapped(201.1, 276.5, True) == pytest.approx(75.4)
    assert curved.wrapped(-25.1, 276.5, True) == pytest.approx(25.1)
    assert curved.wrapped(201.1, 276.5, False) == pytest.approx(201.1)


class PoleVec:
    def __init__(self, x, y, z):
        self.v = (x, y, z)

    @property
    def Length(self):
        return sum(c * c for c in self.v) ** .5

    def Unitize(self):
        n = self.Length
        if n < 1e-12:
            return False
        self.v = tuple(c / n for c in self.v)
        return True

    X = property(lambda self: self.v[0])
    Y = property(lambda self: self.v[1])
    Z = property(lambda self: self.v[2])

    def __mul__(self, k):
        return PoleVec(*(c * k for c in self.v))

    def __add__(self, o):
        return PoleVec(*(a + b for a, b in zip(self.v, o.v)))


class PoleFace:
    """A dome whose pole is at v = 1 (top of the domain): Du shrinks to 0 there; at the pole and a hair from it NormalAt
    gives `at_pole` (zero, or a wrong vector); elsewhere +Z tilted a little."""
    def __init__(self, at_pole=None):
        self.at_pole = at_pole or PoleVec(0., 0., 0.)

    def Domain(self, k):
        return NS(T0=0., T1=1., Length=1.)

    def Evaluate(self, u, v, n):
        return True, None, [PoleVec(1. - v, 0., 0.), PoleVec(0., 1., 0.)]

    def NormalAt(self, u, v):
        if v >= 1. - 1e-6:
            return self.at_pole
        return PoleVec(1e-3 * (u - .5), 0., 1.)


def test_normal_at_a_pole_steps_inside_the_domain_instead_of_returning_zero():
    n = curved.normal_uv(PoleFace(), .5, 1.)
    assert abs(n.Length - 1.) < 1e-12 and n.v[2] > .999
    k = curved.normal_uv(PoleFace(PoleVec(0., 0., -1.)), .5, 1. - 1e-9)  # a hair from the pole, NormalAt inward
    assert k.v[2] > .999
    m = curved.normal_uv(PoleFace(), .2, .5)  # a regular point: NormalAt itself, unchanged
    assert m.v == (1e-3 * (.2 - .5), 0., 1.)
    assert curved.degenerate(PoleFace(), .3, 1. - 1e-8) and not curved.degenerate(PoleFace(), .3, .999)



class Body:
    """A fake solid: the set of rib names it holds."""
    IsSolid = True
    SolidOrientation = 'outward'

    def __init__(self, names, valid=True):
        self.names, self.IsValid = frozenset(names), valid

    def GetConnectedComponents(self):
        return []  # what Rhino returns for a brep of one piece


def union_rt(fails):
    """Fake Rhino union: all at once (more than two operands) gives an invalid solid; two operands fail (None) when
    fails(names of the first, names of the second) is true, in either order."""
    def union(items, tol):
        names = frozenset().union(*(b.names for b in items))
        if len(items) > 2:
            return [Body(names, valid=False)]
        a, b = (x.names for x in items)
        return None if fails(a, b) or fails(b, a) else [Body(names)]
    geo = NS(Brep=NS(CreateBooleanUnion=union), VolumeMassProperties=NS(Compute=lambda *a: object()),
             BrepSolidOrientation=NS(Inward='inward'))
    return NS(Geometry=geo)


def rows_of(*names):
    return [dict(rib=n, solid=Body([n])) for n in names]


def test_united_ribs_puts_a_failing_rib_back_and_adds_it_last():
    rt = union_rt(lambda a, b: a == {'part', 'a'} and b == {'c'})
    result, how = curved.united_ribs(rt, Body(['part']), rows_of('a', 'c', 'b'))
    assert result.names == {'part', 'a', 'b', 'c'} and result.IsValid
    assert how == 'ONE_BY_ONE (deferred: c)'


def test_united_ribs_error_names_the_ribs_without_blaming_oblique_grids():
    rt = union_rt(lambda a, b: b == {'c'})
    with pytest.raises(part_ribs.RibError) as err:
        curved.united_ribs(rt, Body(['part']), rows_of('a', 'c', 'b'))
    msg = str(err.value)
    assert msg.startswith('布尔并集失败（c 处') and curved.UNION_ADVICE in msg and '斜交' not in msg and '分区' not in msg


def test_volume_of_an_invalid_solid_is_an_error_not_a_crash():
    rt = NS(Geometry=NS(VolumeMassProperties=NS(Compute=lambda *a: None)))
    with pytest.raises(part_ribs.RibError, match='无法计算体积'):
        part_ribs.volume(rt, object())


def test_united_ribs_still_names_an_enclosed_cavity():
    rt = union_rt(lambda a, b: b == {'c'})
    real = rt.Geometry.Brep.CreateBooleanUnion

    def union(items, tol):  # all at once: the solid and an inward shell (a cavity between ribs and the part)
        if len(items) > 2:
            cavity = Body(['void'])
            cavity.SolidOrientation = 'inward'
            return [Body(['part', 'a', 'b', 'c']), cavity]
        return real(items, tol)
    rt.Geometry.Brep.CreateBooleanUnion = union
    with pytest.raises(part_ribs.RibError, match='封闭空腔'):
        curved.united_ribs(rt, Body(['part']), rows_of('a', 'c', 'b'))


class Cells:
    """A fake solid made of unit cells (its volume is the cell count)."""
    IsValid = IsSolid = True

    def __init__(self, cells, solid=True):
        self.cells, self.IsSolid = frozenset(cells), solid


def cells_rt(sliver=(), first_order_fails=()):
    """Fake Rhino: union / difference of cell sets. A difference from a rib named in sliver leaves an open piece; a
    union with such a rib in second place fails when the rib is in first_order_fails (the other order works)."""
    def union(items, tol):
        if len(items) == 2 and items[1].cells in first_order_fails:
            return None
        return [Cells(frozenset().union(*(b.cells for b in items)))]

    def difference(a, b, tol):
        left = a.cells - b.cells
        return [Cells(left, solid=a.cells not in sliver)] if left else []
    geo = NS(Brep=NS(CreateBooleanUnion=union, CreateBooleanDifference=difference),
             VolumeMassProperties=NS(Compute=lambda *a: object()))
    return NS(Geometry=geo)


def test_family_volume_check_falls_back_to_a_union_for_an_open_difference():
    part = Cells(range(0, 10))
    a, b = Cells(range(8, 14)), Cells(range(12, 18))
    c = Cells(list(range(9, 11)) + list(range(13, 16)) + [30, 31])  # crosses a, b and the part at one node
    rows = [dict(rib='A[0]', solid=a), dict(rib='B[0]', solid=b), dict(rib='C[0]', solid=c)]
    vol = lambda s: len(s.cells)
    exact = len(part.cells | a.cells | b.cells | c.cells)
    assert curved.family_volume_check(cells_rt(), part, rows, vol) == exact
    # the difference of c leaves an open sliver, and the union (base, c) fails: (c, base) is used
    rt = cells_rt(sliver={c.cells}, first_order_fails={c.cells})
    assert curved.family_volume_check(rt, part, rows, vol) == exact


def test_cavity_message_gives_size_and_place():
    box = NS(Center=NS(X=96.16, Y=26.62, Z=.02))
    void = NS(IsSolid=True, SolidOrientation='inward', GetBoundingBox=lambda tight: box)
    rt = NS(Geometry=NS(VolumeMassProperties=NS(Compute=lambda *a: NS(Volume=-.0023)),
                        BrepSolidOrientation=NS(Inward='inward')))
    with pytest.raises(part_ribs.RibError) as err:
        curved.single_solid(rt, [NS(IsSolid=True, SolidOrientation='outward'), void], '布尔并集')
    assert '1 个封闭空腔（最大的约 0.0023 mm³，在 (96.2, 26.6, 0.0) 附近）' in str(err.value)


def test_side_cut_square_end_needs_only_clearance():
    # the edge crosses the rib square at its end (along 0, across within the width) and runs on outside it
    samples = [(0., x / 10.) for x in range(-60, 61)] + [(-3., 0.), (-10., 1.)]
    assert curved.side_cut(samples, 2., 4.) == pytest.approx(4.)
    assert curved.side_cut([], 2., 4.) == 4.


def test_side_cut_oblique_edge_pushes_the_end_back_to_the_corner():
    import math
    # an edge at 60 degrees to the rib through the end point: along = across / tan(60); its point level with the
    # rib's corner (across = half) is half / tan(60) further in, so the end must go back that much past clearance
    k = 1 / math.tan(math.radians(60))
    samples = [(x / 100. * k, x / 100.) for x in range(-800, 801)]
    cut = curved.side_cut(samples, 2., 4.)
    assert cut > 4. + 2. * k - 1e-9
    # every sample is then at least clearance from the rib body (along >= cut, |across| <= half)
    for along, across in samples:
        lateral = max(0., abs(across) - 2.)
        gap = math.hypot(lateral, max(0., cut - along))
        assert gap >= 4. - 1e-6


def test_side_cut_ignores_boundary_beyond_clearance_and_zero_clearance():
    assert curved.side_cut([(50., 6.5), (80., -7.)], 2., 4.) == 4.  # beside the rib but more than 4 from its sides
    assert curved.side_cut([(50., 0.)], 2., 0.) == 0.


def test_side_cut_leaves_boundary_further_in_to_the_side_split():
    # a rim 1 mm beyond the rib's side in its middle (along 50): the end stays at the clearance, the side is broken
    assert curved.side_cut([(0., 0.), (50., 3.)], 2., 4.) == pytest.approx(4.)
    # a rim joined to the end (along 0 ... 6 at 1 mm off the side): the end goes past it
    import math
    assert curved.side_cut([(x / 10., 3.) for x in range(61)], 2., 4.) == pytest.approx(6. + math.sqrt(15.))


def test_spans_and_merged():
    import math
    r = math.sqrt(15.)
    assert curved.spans([(50., 3.), (10., -7.), (20., 0.)], 2., 4.) == [(16., 24.), (50. - r, 50. + r)]
    assert curved.spans([(50., 3.)], 2., 0.) == []
    assert curved.merged([(5., 8.), (0., 2.), (2., 3.), (7., 9.)]) == [(0., 3.), (5., 9.)]
    assert curved.merged([]) == []


def test_end_shortfall_measures_from_the_planar_end_face():
    assert curved.end_shortfall([], 2., 4.) == 0.
    assert curved.end_shortfall([(4., 0.), (1., 6.), (2.4, 5.2)], 2., 4.) == pytest.approx(0.)  # 4 ahead; 4 aside; 2.4, 3.2 -> 4
    assert curved.end_shortfall([(3.99875, 1.)], 2., 4.) == pytest.approx(.00125)
    assert curved.end_shortfall([(-5., 3.)], 2., 4.) == pytest.approx(3.)  # beside the rib, 1 mm off its side


def test_tall_ribs_of_each_family_are_raised_and_lowered_by_their_own_amounts(monkeypatch):
    seen = []

    def fake(rt, face, row, spec):
        seen.append((row['rib'], row['depth'], spec.height))
        row['width_measured_mm'] = spec.width
        return 'SOLID'
    monkeypatch.setattr(curved, 'rib_solid', fake)
    spec = part_ribs.RibSpec(width=3., height=20., embed=.5)
    rows = [dict(rib=name, depth=.7, spec=spec) for name in ('A[+0.0]', 'B[+0.0].s1', 'C[+0.0]')]
    assert [curved.tall_rib(None, 'F', r) for r in rows] == ['SOLID'] * 3
    assert seen == [('A[+0.0]', 1.7, 22.), ('B[+0.0].s1', 3.2, 25.), ('C[+0.0]', 4.7, 28.)]
    assert all(r['width_measured_mm'] == 3. and r['depth'] == .7 for r in rows)  # the row itself keeps its depth


def test_polyline_inside_needs_the_first_point_inside_and_no_boundary_crossing(monkeypatch):
    found = {}
    rt = NS(Geometry=NS(PolylineCurve=lambda pts: ('LINE', tuple(pts)),
                        Intersect=NS(Intersection=NS(CurveBrep=lambda line, solid, tol: found['out']))))
    monkeypatch.setattr(curved, 'inside', lambda rt, solid, p: p != 'OUT')
    found['out'] = (True, [], [])
    assert curved.polyline_inside(rt, 'S', ['a', 'b', 'c'])
    assert not curved.polyline_inside(rt, 'S', ['OUT', 'b'])  # the first point decides which side the line is on
    found['out'] = (True, [], ['hit'])
    assert not curved.polyline_inside(rt, 'S', ['a', 'b'])  # crosses the boundary: each probe is tested instead
    found['out'] = (True, ['overlap'], [])
    assert not curved.polyline_inside(rt, 'S', ['a', 'b'])
    found['out'] = (False, [], [])
    assert not curved.polyline_inside(rt, 'S', ['a', 'b'])
    assert curved.polyline_inside(rt, 'S', ['a'])  # one point: its own test
