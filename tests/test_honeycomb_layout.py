import math

import pytest

from experiments import honeycomb_layout as hl


def test_full_hexagon_has_six_walls_and_area():
    lay = hl.layout(200., 100., 10., 'auto')
    full = [c for c in lay['cells'] if len(c) == 6 and abs(hl.polygon_area(c) - 1.5 * math.sqrt(3) * 100) < 1e-3]
    assert full, 'expected interior full hexagons'
    assert hl.check_conformal(lay)


@pytest.mark.parametrize('a,b,side,offset', [(200., 100., 10., (0., 0.)), (150., 150., 12., (3., 1.)),
                                             (300., 120., 8., (0., 2.)), (100., 60., 6., (1.5, 0.))])
def test_layout_is_conformal(a, b, side, offset):
    lay = hl.layout(a, b, side, offset, min_wall=0.)
    assert hl.check_conformal(lay)
    assert abs(lay['band_length'] - 2 * (a + b)) < 1e-6


def test_wall_length_density_matches_regular_hexagon():
    lay = hl.layout(400., 400., 5., min_wall=0.)
    density = lay['wall_length'] / (400. * 400.)
    assert density == pytest.approx(2 / (math.sqrt(3) * 5.), rel=.03)


def test_walls_end_on_boundary_or_on_other_walls():
    lay = hl.layout(200., 100., 10., 'auto')
    count = {}
    for w in lay['walls']:
        for p in w:
            count[p] = count.get(p, 0) + 1
    for p, k in count.items():
        assert hl.on_boundary(p, 200., 100.) or k == 3


def test_band_pieces_break_at_wall_ends():
    lay = hl.layout(200., 100., 10., 'auto')
    ends = {p for w in lay['walls'] for p in w if hl.on_boundary(p, 200., 100.)}
    nodes = {p for piece in lay['band'] for p in piece}
    assert ends <= nodes
    assert {(0., 0.), (200., 0.), (200., 100.), (0., 100.)} <= nodes


def test_short_stub_is_rejected_not_repaired():
    with pytest.raises(hl.LayoutError, match='太短'):
        hl.layout(200., 100., 10., offset=(0., 4.6), min_wall=3.)


def test_bad_inputs():
    with pytest.raises(hl.LayoutError):
        hl.layout(0., 100., 10.)
    with pytest.raises(hl.LayoutError):
        hl.layout(100., 100., 60.)


def test_mass_terms():
    lay = hl.layout(200., 100., 10., 'auto')
    m = hl.sheet_mass_terms(lay, 20., 1., .2, .5)
    assert m['sheets'] == pytest.approx(2 * 200 * 100 * 1.)
    assert m['band'] == pytest.approx(600 * 20 * .5)
    assert m['total'] == pytest.approx(m['sheets'] + m['core'] + m['band'])


def test_sandwich_frequency_reduces_to_bending_when_core_is_stiff():
    stiff = hl.sandwich_ss_frequency(.2, .1, .02, .001, 1e6, .01, 2e11, .3, 7850)
    assert stiff['f'] == pytest.approx(stiff['f_bending'], rel=1e-3)
    soft = hl.sandwich_ss_frequency(.2, .1, .02, .001, 1e-5, .01, 2e11, .3, 7850)
    assert soft['f'] < soft['f_bending']


# --- quad / tri cells and the polar array ------------------------------------------------------------------------

DENSITY = {'hex': lambda s: 2 / (math.sqrt(3) * s), 'quad': lambda s: 2 / s, 'tri': lambda s: 2 * math.sqrt(3) / s}
JUNCTION = {'hex': 3, 'quad': 4, 'tri': 6}


@pytest.fixture(scope='module')
def auto_layouts():
    return {cell: hl.layout(200., 100., 10., 'auto', cell=cell) for cell in ('quad', 'tri')}


@pytest.mark.parametrize('cell', ['quad', 'tri'])
@pytest.mark.parametrize('a,b,side,offset', [(200., 100., 10., (0., 0.)), (150., 150., 12., (3., 1.)),
                                             (300., 120., 8., (0., 2.)), (100., 60., 6., (1.5, .7))])
def test_quad_tri_layout_is_conformal(cell, a, b, side, offset):
    lay = hl.layout(a, b, side, offset, min_wall=0., cell=cell)
    assert hl.check_conformal(lay)
    assert abs(lay['band_length'] - 2 * (a + b)) < 1e-6


@pytest.mark.parametrize('cell', ['hex', 'quad', 'tri'])
def test_wall_length_density_matches_tiling(cell):
    lay = hl.layout(400., 400., 5., (.3, .2), min_wall=0., cell=cell)
    assert lay['wall_length'] / (400. * 400.) == pytest.approx(DENSITY[cell](5.), rel=.03)


def test_full_cells_have_the_right_shape(auto_layouts):
    full = {'quad': (4, 100.), 'tri': (3, math.sqrt(3) / 4 * 100.)}
    for cell, lay in auto_layouts.items():
        n, area = full[cell]
        assert any(len(c) == n and abs(hl.polygon_area(c) - area) < 1e-3 for c in lay['cells']), cell
        assert hl.check_conformal(lay)


def test_quad_auto_offset_aligns_lattice_with_band(auto_layouts):
    lay = auto_layouts['quad']
    assert lay['offset'] == (5., 5.)
    assert lay['min_wall'] == pytest.approx(10.) and lay['min_band'] == pytest.approx(10.)
    assert len(lay['cells']) == 200


@pytest.mark.parametrize('cell', ['quad', 'tri'])
def test_interior_junctions_have_the_tiling_degree(cell, auto_layouts):
    lay = auto_layouts[cell]
    count = {}
    for w in lay['walls']:
        for p in w:
            count[p] = count.get(p, 0) + 1
    interior = [k for p, k in count.items() if not hl.on_boundary(p, 200., 100.)]
    assert interior and all(k == JUNCTION[cell] for k in interior)


@pytest.mark.parametrize('cell', ['quad', 'tri'])
def test_quad_tri_band_breaks_at_wall_ends(cell, auto_layouts):
    lay = auto_layouts[cell]
    ends = {p for w in lay['walls'] for p in w if hl.on_boundary(p, 200., 100.)}
    nodes = {p for piece in lay['band'] for p in piece}
    assert ends <= nodes
    assert {(0., 0.), (200., 0.), (200., 100.), (0., 100.)} <= nodes
    assert len(lay['band']) == len(ends) + 4


@pytest.mark.parametrize('cell,offset', [('quad', (5., 4.)), ('tri', (0., 49.5 - 5 * 5 * math.sqrt(3)))])
def test_quad_tri_short_stub_is_rejected_not_repaired(cell, offset):
    # quad: a lattice line at y = 99; tri: a lattice row at y = 99.5 -> wall stubs of 1 mm / 0.58 mm under the band
    with pytest.raises(hl.LayoutError, match='太短'):
        hl.layout(200., 100., 10., offset, cell=cell)


@pytest.mark.parametrize('cell', ['quad', 'tri'])
@pytest.mark.parametrize('offset', [(0., 0.), (2.5, 4.), (-7., 3.)])
def test_polar_array_is_conformal(cell, offset):
    lay = hl.layout(200., 100., 10., offset, min_wall=0., cell=cell, array='polar')
    assert hl.check_conformal(lay)
    assert abs(lay['band_length'] - 600.) < 1e-6
    # rings around the centre: the centre cell (quad) / its six triangles (tri) are whole
    cx, cy = 100. + offset[0], 50. + offset[1]
    hexagon_area = 1.5 * math.sqrt(3) * 100.
    inside = [c for c in lay['cells'] if all(math.dist(p, (cx, cy)) <= 10. + 1e-6 for p in c)]
    assert sum(map(hl.polygon_area, inside)) == pytest.approx(hexagon_area)
    assert len(inside) == (1 if cell == 'quad' else 6)


def test_polar_ring_counts_double_outwards():
    counts = hl.polar_rings(100., 10.)
    assert counts[0] == hl.POLAR_CENTER_SIDES and len(counts) == 10
    assert all(m in (n, 2 * n) for n, m in zip(counts, counts[1:]))
    assert all(2 * math.pi * (k + .5) / m <= math.sqrt(2) * 1.0001 or k == 1 for k, m in enumerate(counts, start=1))


@pytest.mark.parametrize('cell', ['quad', 'tri'])
def test_polar_short_stubs_on_rectangle_are_rejected(cell):
    # rings crossing the rectangle leave stubs; they are reported, not repaired
    with pytest.raises(hl.LayoutError, match='太短|太碎'):
        hl.layout(200., 100., 10., (0., 0.), cell=cell, array='polar')


def test_cell_and_array_inputs_are_checked():
    with pytest.raises(hl.LayoutError, match='格类型'):
        hl.layout(200., 100., 10., cell='pent')
    with pytest.raises(hl.LayoutError, match='阵列方式'):
        hl.layout(200., 100., 10., array='spiral')
    with pytest.raises(hl.LayoutError, match='环形阵列'):
        hl.layout(200., 100., 10., array='polar')
