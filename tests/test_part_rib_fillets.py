"""Root fillets: radius checks and the bisector probe distances (CAD checks run in real Rhino)."""
import math
import pytest
from experiments import part_rib_fillets as pf
from experiments.part_ribs import RibError


def test_radius_must_be_a_finite_non_negative_number():
    assert pf.check_radius(0) == 0. and pf.check_radius(1.5) == 1.5
    for bad in (-.1, math.nan, math.inf, True, '1'):
        with pytest.raises(RibError):
            pf.check_radius(bad)


def test_bisector_probes_straddle_the_fillet_surface():
    # a fillet of radius r in a right-angled corner crosses the bisector at r (sqrt 2 - 1) from the corner
    r = 2.
    near, far = pf.corner_offsets(r)
    crossing = r * (math.sqrt(2) - 1)
    assert near < crossing < far
    assert far < r  # still well inside the region a radius-r ball can reach


def test_smaller_radii_tried_after_a_failure_are_decreasing_fractions():
    assert all(0 < a < 1 for a in pf.TRY_SMALLER) and list(pf.TRY_SMALLER) == sorted(pf.TRY_SMALLER, reverse=True)


def test_probe_positions_keep_away_from_edge_ends():
    assert pf.probe_positions(40., 1.) == [10., 20., 30.]
    assert pf.probe_positions(6., 1.) == [3.]           # 1/4 and 3/4 lie within 2 r of an end
    assert pf.probe_positions(1.5, 1.) == []            # shorter than 2 r: no probe
    assert pf.probe_positions(10., 1.) == [2.5, 5., 7.5]


def test_chamfer_probes_straddle_the_45_degree_face():
    # a chamfer with legs d in a right-angled corner crosses the bisector at d / sqrt 2 from the corner
    d = 2.
    near, far = pf.corner_offsets(d, 'chamfer')
    assert near < d / math.sqrt(2) < far < d
    assert pf.corner_offsets(d) == pf.corner_offsets(d, 'fillet')


def test_unknown_kind_is_rejected_and_labels_follow_machining_notation():
    with pytest.raises(RibError):
        pf.check_kind('round')
    with pytest.raises(RibError):
        pf.corner_offsets(1., 'bevel')
    assert pf.size_label('fillet', .5) == 'R0.5' and pf.size_label('chamfer', 1.) == 'C1'


def test_straight_edge_volume_estimates():
    # measured in real Rhino 8.26 (rhino_chamfer_api_smoke): two 80 mm root edges, C1 -> 80 mm3, C2 -> 320 mm3
    assert pf.straight_estimate(1., 160., 'chamfer') == 80. and pf.straight_estimate(2., 160., 'chamfer') == 320.
    assert pf.straight_estimate(1., 1.) == pytest.approx(1 - math.pi / 4)
