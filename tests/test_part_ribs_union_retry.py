from types import SimpleNamespace as NS

import pytest

from experiments import part_ribs as pr
from experiments import part_ribs_curved as cv


class Solid:
    def __init__(self, name, v, missing=False):
        self.name, self.v, self.missing = name, v, missing


def setup(monkeypatch, unions, ribs_first=None):
    """unions: {(order tag, tol): Solid or None}; the order tag is 'rev' for the reversed rib list, else 'fwd'."""
    def union(breps, tol):
        tag = 'rev' if breps[1:] and breps[-1].name == 'r1' else 'fwd'
        if breps[1:] and breps[1].name == 'pieces':
            tag = 'pieces'
        out = unions.get((tag, tol))
        return None if out is None else [out]
    rt = NS(Geometry=NS(Brep=NS(CreateBooleanUnion=union)))
    monkeypatch.setattr(cv, 'good_union', lambda rt, out: out is not None)
    monkeypatch.setattr(cv, 'ribs_one_by_one', lambda rt, solids: ribs_first)
    monkeypatch.setattr(pr, 'volume', lambda rt, b: b.v)
    monkeypatch.setattr(cv, 'material_missing', lambda rt, face, kept, solids, res: [1] if res.missing else [])
    monkeypatch.setattr(cv, 'dense_missing', lambda rt, face, r, s, res: [])
    return rt


KEPT = [dict(rib='r1'), dict(rib='r2')]
SOLIDS = [Solid('r1', 10.), Solid('r2', 10.)]
FIRST = Solid('first', 1000.)
BAD = [dict(rib='r2', at_mm=0.5)]


def test_a_retry_is_taken_when_a_second_union_agrees(monkeypatch):
    rt = setup(monkeypatch, {('pieces', pr.CAD_TOL): Solid('ribs_first', 1003.), ('fwd', 1e-2): Solid('tol', 1003. * (1 + 1e-8))},
               ribs_first=[Solid('pieces', 0.)])
    out = cv.union_retry(rt, Solid('part', 900.), None, KEPT, SOLIDS, FIRST, BAD)
    assert out['result'].name == 'ribs_first' and out['how'] == 'RIBS_FIRST' and out['check'] == 'TOL_0.01'
    assert out['lost_ribs'] == ['r2'] and out['gained_mm3'] == pytest.approx(3.)
    assert out['tried'] == ['REVERSED: no single solid']


def test_no_retry_without_a_second_opinion_or_with_a_volume_out_of_range(monkeypatch):
    rt = setup(monkeypatch, {('rev', pr.CAD_TOL): Solid('rev', 1003.), ('fwd', 1e-2): Solid('tol', 1004.)})
    out = cv.union_retry(rt, Solid('part', 900.), None, KEPT, SOLIDS, FIRST, BAD)
    assert out['result'] is None and 'REVERSED、TOL_0.01: no second union agrees' in out['tried']
    rt = setup(monkeypatch, {('rev', pr.CAD_TOL): Solid('rev', 1025.), ('fwd', 1e-2): Solid('tol', 1025.)})
    out = cv.union_retry(rt, Solid('part', 900.), None, KEPT, SOLIDS, FIRST, BAD)  # gains more than the lost rib's 10 mm3
    assert out['result'] is None and out['tried'][0] == 'REVERSED: volume out of range'


def test_a_second_opinion_at_another_tolerance_is_never_the_result(monkeypatch):
    rt = setup(monkeypatch, {('fwd', 1e-2): Solid('a', 1003.), ('fwd', 1e-4): Solid('b', 1003.)})
    out = cv.union_retry(rt, Solid('part', 900.), None, KEPT, SOLIDS, FIRST, BAD)
    assert out['result'] is None


def test_a_union_still_missing_material_is_not_a_candidate(monkeypatch):
    rt = setup(monkeypatch, {('rev', pr.CAD_TOL): Solid('rev', 1003., missing=True), ('fwd', 1e-2): Solid('tol', 1003.)})
    out = cv.union_retry(rt, Solid('part', 900.), None, KEPT, SOLIDS, FIRST, BAD)
    assert out['result'] is None and out['tried'][0] == 'REVERSED: material probes missing'


def test_the_refusal_names_what_each_retry_showed():
    with pytest.raises(pr.RibError) as e:
        cv.material_holds(BAD, tried=['REVERSED: no single solid', 'RIBS_FIRST: material probes missing'])
    assert '另试了倒序合并：没有得到单一实体、先合并筋再并零件：仍缺材料' in str(e.value)
    cv.material_holds([], tried=['REVERSED: no single solid'])
