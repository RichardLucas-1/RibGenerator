"""Curved diamond / triangle grids (part_ribs_curved common top): the pure surface-patch window and the routing that
now lets a third family through on a curved face (geometry is checked in real Rhino,
experiments/rhino_part_rib_layout_smoke.py)."""
from types import SimpleNamespace as NS
import pytest
from experiments import part_ribs as pr
from experiments import part_ribs_curved as cv


def test_patch_window_widens_the_face_span_inside_the_domain():
    assert cv.patch_window(2., 4., 0., 10., False) == pytest.approx((1.6, 4.4))
    assert cv.patch_window(.1, 9.9, 0., 10., False) == pytest.approx((0., 10.))  # clamped to the domain
    assert cv.patch_window(2., 4., 0., 10., False, margin=0.) == (2., 4.)


def test_patch_window_on_a_periodic_direction():
    assert cv.patch_window(1., 3., 0., 10., True) == pytest.approx((.6, 3.4))  # may leave the domain: the period wraps
    assert cv.patch_window(0., 9., 0., 10., True) == (0., 10.)  # all the way round: the whole period


@pytest.fixture
def curved_face(monkeypatch):
    calls = []
    monkeypatch.setattr(cv, 'is_planar', lambda face: False)
    monkeypatch.setattr(cv, 'build', lambda rt, part, fi, spec, keepout=(), preview=False: calls.append(spec) or ('R', {}, []))
    return NS(part=NS(Faces={0: 'F'}), calls=calls)


def test_hole_rings_on_a_curved_face_go_first_then_the_ribs_on_the_face_with_rings(curved_face, monkeypatch):
    from experiments import part_rib_hole_rings_curved as hr
    seen = []
    monkeypatch.setattr(hr, 'add_hole_rings', lambda rt, part, fi, spec, slabs: seen.append((part, fi)) or slabs.update({10.: ('SLAB', 10.5)}) or (
        'PART+RINGS', 5, dict(rings_built=1, feature_feet=0, rejected=0, result_volume_mm3=110.), ['RING']))
    volumes = {id(curved_face.part): 100., id('PART+RINGS'): 110., id('RING'): 10.}
    monkeypatch.setattr(cv, 'tight_volume', lambda rt, b: volumes[id(b)])
    monkeypatch.setattr(cv, 'build', lambda rt, part, fi, spec, keepout=(), preview=False, slabs=None: seen.append((part, fi, slabs)) or ('R', {}, ['RIB']))
    result, report, solids = cv.routed(None, curved_face.part, 0, pr.RibSpec(grid=True, hole_rings=True))
    assert seen == [(curved_face.part, 0), ('PART+RINGS', 5, {10.: ('SLAB', 10.5)})] and solids == ['RING', 'RIB']  # the rings' slab
    rings = report['hole_rings']
    assert rings['volume_check'] == 'PART_PLUS_RINGS' and rings['volume_relative_error'] == 0. and report['face_index_with_rings'] == 5
    volumes[id('PART+RINGS')] = 109.  # the rings' volumes just add: anything else is an error
    with pytest.raises(pr.RibError, match='孔边环体积校核不通过'):
        cv.routed(None, curved_face.part, 0, pr.RibSpec(grid=True, hole_rings=True))


def test_hole_rings_without_any_ring_built_leave_the_part_alone(curved_face, monkeypatch):
    from experiments import part_rib_hole_rings_curved as hr
    monkeypatch.setattr(hr, 'add_hole_rings', lambda rt, part, fi, spec, slabs: (part, fi, dict(rings_built=0), []))
    monkeypatch.setattr(cv, 'build', lambda rt, part, fi, spec, keepout=(), preview=False, slabs=None: ('R', dict(slabs=slabs), []))
    result, report, solids = cv.routed(None, curved_face.part, 0, pr.RibSpec(grid=True, hole_rings=True))
    assert solids == [] and report['hole_rings'] == dict(rings_built=0) and report['slabs'] is None


def test_triangle_grid_is_routed_to_the_curved_build(curved_face):
    spec = pr.RibSpec(grid=True, cross_angle=60., third=True)
    assert cv.routed(None, curved_face.part, 0, spec) == ('R', {}, [])
    assert curved_face.calls == [spec] and not spec.classic()


@pytest.mark.parametrize('kw, text', [(dict(double_sided=True), '双面'), (dict(merge_coplanar=True), '共面')])
def test_curved_route_still_refuses_planar_only_options(curved_face, kw, text):
    with pytest.raises(pr.RibError, match=text):
        cv.routed(None, curved_face.part, 0, pr.RibSpec(grid=True, **kw))


def test_checked_volume_tries_the_family_check_first_for_common_tops(monkeypatch):
    order = []
    monkeypatch.setattr(cv, 'quick_volume_check', lambda *a: order.append('quick') or 100.)
    monkeypatch.setattr(cv, 'family_volume_check', lambda *a: order.append('family') or 100.)
    assert cv.checked_volume(None, 'P', 50., 100., [], None) == (100., 'UNION_MINUS_INTERSECTION') and order == ['quick']
    del order[:]
    assert cv.checked_volume(None, 'P', 50., 100., [], None, family_first=True) == (100., 'FAMILY_UNION_PLUS_DIFFERENCES')
    assert order == ['family']
    del order[:]
    monkeypatch.setattr(cv, 'family_volume_check', lambda *a: order.append('family') or None)  # fails: the quick one decides
    assert cv.checked_volume(None, 'P', 50., 100., [], None, family_first=True) == (100., 'UNION_MINUS_INTERSECTION')
    assert order == ['family', 'quick']
