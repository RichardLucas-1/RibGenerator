import pytest

from experiments.part_ribs import RibError
from experiments.part_ribs_curved import material_holds


def test_material_holds_passes_when_nothing_is_missing():
    material_holds([])


def test_material_holds_names_the_ribs_and_the_first_probe():
    with pytest.raises(RibError) as e:
        material_holds([dict(rib='B[-191.1].s0', at_mm=13.9), dict(rib='B[-191.1].s0', at_mm=27.8), dict(rib='A[0].s1', at_mm=5.)])
    msg = str(e.value)
    assert msg.startswith('规则筋合并结果缺材料：2 根筋（A[0].s1、B[-191.1].s0）共 3 个探针不在结果里')
    assert '第一个在 B[-191.1].s0 的 13.9 mm 处' in msg
    assert '体积校核也用布尔运算' in msg


def test_material_holds_shortens_a_long_list_of_ribs():
    with pytest.raises(RibError) as e:
        material_holds([dict(rib='A[{}].s0'.format(k), at_mm=1.) for k in range(6)], '曲线筋')
    assert str(e.value).startswith('曲线筋合并结果缺材料：6 根筋（A[0].s0、A[1].s0、A[2].s0、A[3].s0 等）')
