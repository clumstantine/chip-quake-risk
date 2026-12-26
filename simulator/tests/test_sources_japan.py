"""Tests for the Japan sources, on tiny made-up files laid out the way J-SHIS lays its out."""

import numpy as np
import pytest
from openquake.hazardlib.geo import Mesh, Point
from openquake.hazardlib.geo.geodetic import point_at
from openquake.hazardlib.geo.surface import PlanarSurface
from openquake.hazardlib.geo.surface.gridded import GriddedSurface

import chipquake_sim.sources_japan as japan
from chipquake_sim.parts import ANY_BRANCH, KINDS

SITE = ("here", 131.0, 33.0)


def cell(lon, lat, rate, zone, depth, strike=0.0, dip=90.0):
    return f"1,0,0,{lon},{lat},{rate},0.9,5.0,{zone},{depth},{strike},{dip}"


# A vertical fault running 20 km north from the site, top at 3 km. The last one has two pieces.
FAULTS = """LND_A98F, 3
F1,-7.0,   1,Steady fault
   1,0,0,131.0,33.0,3.0,20.0,10.0,0.0,90.0
F2,-6.5,   1,Overdue fault
   1,0,0,131.5,33.0,3.0,20.0,10.0,0.0,45.0
F3,-7.2,   2,Bent fault
   1,0,0,131.3,33.0,3.0,20.0,10.0,0.0,90.0
   2,0,0,131.3,33.0,1.0,20.0,10.0,180.0,90.0"""
FILES = {
    "SHP_TYPE1_LND_A98F_EN": FAULTS,
    "ACT_AVR_LND_A98F_EN": "F1,POI,1000,-,0,2.9554e-02,0,x\nF2,BPT,9,9,0.24,0.03,0,x\n"
    "F3,XXX,-,-,0,0.0,0,x",
    "ACT_MAX_LND_A98F_EN": "F1,POI,1000,-,0,2.9554e-02,0,x\nF2,BPT,9,9,0.24,0.06,0,x\n"
    "F3,BPT,9,9,0.24,0.3,0,x",
    "AVR_LND_A98F_EQTHR_EN": "LND_A98F,1\nF1,2000,6.8,7.0,0.9,1,Steady fault,1.0\n"
    "1,0,0,131.0,33.0,3.0,20.0,10.0,0.0,90.0",
    "MAX_LND_A98F_EQTHR_EN": "LND_A98F,1\nF1,2000,6.8,7.0,0.9,1,Steady fault,1.0\n"
    "1,0,0,131.0,33.0,3.0,20.0,10.0,0.0,90.0",
    "ACT_LND_CGR5_CRUST_CV_SM": cell(131.1, 33.0, 0.01, 21, 3.0),
    # no plate-boundary quakes at all in zone 3, which the report gives no largest size
    "ACT_PSE_CPHL_INTER_CV_SM": cell(131.0, 33.0, 0.0, 3, 40.0, dip=20.0),
    "ACT_PSE_CPHL_INTRA_CV_SM": cell(131.0, 33.0, 0.02, 4, 100.0, dip=0.0)
    + "\n"
    + cell(131.0, 33.0, 0.02, 1, 50.0, dip=0.0),
    "SHP_TYPE4_PSE_CPHL_INTRA_01": "PSE_CPHL,2,3\n1,7.6,0.003,1\n2,7.7,0.001,1\n"
    "3,8.0,0.0005,2\n1,80.0,80.0,2\n1,0,0,131.0,33.0,40.0,0.0,10.0\n"
    "2,0,0,131.2,33.0,40.0,0.0,10.0\n2,170.0,120.0,1\n1,0,0,131.0,33.0,30.0,0.0,10.0",
    "ACT_AVR_PME_MTTL_EN": "ACHSM,BPT,-,-,0,0.1,0,x\nBHGNL,POI,200,-,0,0.139292,0,x\n"
    "ANNKI,BPT,88,78,0.2,0.6,0,x",
    "ACT_MAX_PME_MTTL_EN": "ACHSM,BPT,-,-,0,0.4,0,x\nBHGNL,POI,200,-,0,0.139292,0,x\n"
    "ANNKI,BPT,88,78,0.2,0.6,0,x",
    "SHP_TYPE2_PLE_ACHSM_EN": "PLE_ACHSM,3\n"
    "A1,-8.7,30.0,2,x\n1,0,0,132.0,33.0,20.0\n2,0,0,132.1,33.0,25.0\n"
    "A2,-8.7,30.0,2,x\n1,0,0,132.0,33.0,20.0\n2,0,0,132.1,33.0,25.0\n"
    "A3,-8.8,30.0,2,x\n1,0,0,132.0,33.0,20.0\n2,0,0,132.1,33.0,25.0",
    "SHP_TYPE3_PSE_BHGNL": "PSE_BHGNL,1,1,1\n1,-7.6,1.0,1\n1,65.0,65.0,2\n"
    "1,0,0,132.0,33.0,10.0,190.0,20.0\n2,0,0,132.2,33.0,10.0,190.0,20.0",
    # Pattern 1 breaks region 8 at once; pattern 2 breaks regions 24 and 50 one after the other
    "SHP_TYPE2_PLE_ANNKI_AN001": "PLE_ANNKI,AN001,1\n1,-8.7,20.0,1,8\n1,0,0,133.0,33.0,10.0",
    "SHP_TYPE2_PLE_ANNKI_AN002": "PLE_ANNKI,AN002,2\n1,-8.6,20.0,1,24\n1,0,0,133.0,33.0,10.0\n"
    "2,-8.0,20.0,1,50\n1,0,0,134.0,33.0,10.0",
}


@pytest.fixture(scope="module")
def quakes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("jshis")
    for name in [*japan.needed_files(), *FILES]:
        text = FILES.get(name, "")
        (folder / f"P-Y2024-PRM-{name}.csv").write_text(f"# VER. = 1.0\n#\n{text}\n")
    return japan.read_jshis(folder, "kyushu", [SITE], reach_km=400)


def named(quakes, text):
    wanted = [i for i, name in enumerate(quakes.source_names) if text in name]
    return quakes.pick(np.isin(quakes.source, wanted))


def test_chance_in_30_years_becomes_a_yearly_rate():
    # Random in time: 2.9554% in 30 years is one every 1,000 years
    assert japan.yearly_rate("POI", 0.029554) == pytest.approx(1 / 1000, rel=1e-3)
    assert japan.yearly_rate("PSI", 0.029554) == pytest.approx(1 / 1000, rel=1e-3)
    # On a cycle: it happens once at most, so 60% in 30 years is 0.6 quakes in 30 years
    assert japan.yearly_rate("BPT", 0.6) == pytest.approx(0.02)


def test_average_and_highest_cases_are_two_branches(quakes):
    steady, overdue, bent = (named(quakes, f"F{i} ") for i in (1, 2, 3))
    assert set(steady.branch) == {ANY_BRANCH}
    assert dict(zip(overdue.branch.tolist(), overdue.rate, strict=True)) == pytest.approx(
        {0: 0.001, 1: 0.002}
    )
    assert bent.branch.tolist() == [1]  # no chance at all in the average case
    assert sum(quakes.branch_weights) == pytest.approx(1)


def test_fault_shapes_and_distances(quakes):
    steady = named(quakes, "F1 Steady fault").pick(np.array([0]))
    assert steady.mag[0] == 7.0
    assert steady.rrup[0, 0] == pytest.approx(3.0, abs=0.01)  # the site is on top of its end
    assert steady.rjb[0, 0] == pytest.approx(0.0, abs=0.01)
    assert steady.hypo_depth[0] == pytest.approx(8.0)
    assert steady.rake[0] == 0
    bent = named(quakes, "F3 ")
    assert bent.ztor[0] == 1.0  # the higher of its two pieces
    overdue = named(quakes, "F2 ")
    assert overdue.rake[0] == -90  # Kyushu is being pulled apart
    lower = 3 + 10 * np.sin(np.radians(45))
    corners = [Point(131.5, 33.0, 3.0), Point(*point_at(131.5, 33.0, 0.0, 20.0), 3.0)]
    corners += [Point(*point_at(p.longitude, p.latitude, 90.0, lower - 3), lower) for p in corners]
    plane = PlanarSurface.from_corner_points(corners[0], corners[1], corners[3], corners[2])
    site = Mesh(np.array([131.0]), np.array([33.0]))
    assert overdue.rrup[0, 0] == pytest.approx(plane.get_min_distance(site)[0], abs=0.05)
    assert overdue.rx[0, 0] == pytest.approx(plane.get_rx_distance(site)[0], abs=0.05)


def test_a_dip_over_90_is_turned_round():
    flipped = japan._upright(np.array([[131.0, 33.0, 9.0, 20.0, 18.0, 164.0, 150.0]]))[0]
    lon, lat = point_at(131.0, 33.0, 164.0, 20.0)
    assert flipped == pytest.approx([lon, lat, 9.0, 20.0, 18.0, 344.0, 30.0])


def test_hidden_quakes_on_a_fault_share_out_its_rate(quakes):
    hidden = named(quakes, "hidden")
    assert hidden.rate.sum() == pytest.approx(1 / 2000)
    # Japanese magnitudes 6.8, 6.9 and 7.0 as moment magnitudes
    assert hidden.mag == pytest.approx([6.384, 6.462, 6.54])
    assert hidden.rate[0] / hidden.rate[1] == pytest.approx(10**0.09)


def test_background_quakes_keep_their_rate_and_follow_gutenberg_richter(quakes):
    crust = named(quakes, "LND_CGR5")
    assert crust.rate.sum() == pytest.approx(0.01)
    assert len(crust) == 24  # magnitude 5.0 to 7.3 in steps of 0.1
    assert crust.mag.max() == pytest.approx(0.78 * 7.3 + 1.08)
    assert (crust.ztor >= 3).all() and (crust.ztor + crust.width <= 18.001).all()
    assert (crust.kind == KINDS.index("crust")).all()


def test_big_background_quakes_come_from_their_own_table(quakes):
    slab = named(quakes, "PSE_CPHL inside")
    assert (slab.kind == KINDS.index("slab")).all()
    assert {"PSE_CPHL inside the plate, zone 1", "PSE_CPHL inside the plate, zone 4"} == {
        quakes.source_names[i] for i in set(slab.source)
    }
    here = slab.ztor < 60  # zone 1, which has a table of its big ones
    assert slab.rate[here & (slab.mag > 7.55)].sum() == pytest.approx(0.0035)
    assert slab.width[here & np.isclose(slab.mag, 8.0)] == pytest.approx([120])
    assert (here & np.isclose(slab.mag, 7.6)).sum() == 2
    assert slab.rate[here & np.isclose(slab.mag, 7.7)].sum() == pytest.approx(0.001)
    deep = slab.pick(~here)  # zone 4 has none, so its small ones go up to magnitude 8
    assert deep.mag.max() == 8.0 and deep.rate.sum() == pytest.approx(0.02)
    # A flat patch right under the site: the nearest point is straight down. The Earth curves, so
    # the middle of a flat patch 100 km wide is 70^2 / (2 x 6371) = 0.39 km deeper than its corners
    assert deep.rrup[0, 0] == pytest.approx(100.0, abs=0.01)
    assert deep.rrup[-1, 0] == pytest.approx(100.39, abs=0.01)


def test_plate_boundary_quakes_share_out_their_chance(quakes):
    kuril = named(quakes, "PLE_ACHSM")
    assert kuril.rate[kuril.branch == 0].sum() == pytest.approx(0.1 / 30)
    assert kuril.rate[kuril.branch == 1].sum() == pytest.approx(0.4 / 30)
    average = kuril.rate[kuril.branch == 0]
    assert average[0] == average[1]  # two models of magnitude 8.7 share equally
    assert average[0] * 2 / average[2] == pytest.approx(10**0.09)
    points = GriddedSurface.from_points_list([Point(132.0, 33.0, 20.0), Point(132.1, 33.0, 25.0)])
    site = Mesh(np.array([131.0]), np.array([33.0]), np.zeros(1))
    assert kuril.rrup[0, 0] == pytest.approx(points.get_min_distance(site)[0], abs=0.1)
    hyuga = named(quakes, "PSE_BHGNL")
    assert hyuga.rate == pytest.approx([1 / 400, 1 / 400], rel=1e-4)


def test_nankai_patterns_add_up(quakes):
    nankai = named(quakes, "PLE_ANNKI")
    assert len(nankai) == 3
    big = nankai.mag == 8.7
    # Pattern 1 is far likelier than pattern 2 (0.0697 against 0.0030)
    assert nankai.rate[big] == pytest.approx(0.02 * 0.0697 / 1.0015, rel=1e-3)
    assert nankai.rate[~big] == pytest.approx(0.02 * 0.0030 / 1.0015, rel=1e-3)


def test_reach_and_smallest_magnitude_cut_quakes_off(tmp_path):
    for name in [*japan.needed_files(), *FILES]:
        text = FILES.get(name, "")
        (tmp_path / f"P-Y2024-PRM-{name}.csv").write_text(f"# VER. = 1.0\n{text}\n")
    near = japan.read_jshis(tmp_path, "kyushu", [SITE], reach_km=60, min_mag=6.5)
    assert near.rrup.max() <= 60 and near.mag.min() >= 6.45
    assert not any("ANNKI" in near.source_names[i] for i in set(near.source))


def test_two_sites_get_their_own_distances(tmp_path):
    for name in [*japan.needed_files(), *FILES]:
        text = FILES.get(name, "")
        (tmp_path / f"P-Y2024-PRM-{name}.csv").write_text(f"# VER. = 1.0\n{text}\n")
    both = japan.read_jshis(tmp_path, "hokkaido", [SITE, ("there", 131.5, 33.0)], reach_km=400)
    assert both.sites == ("here", "there") and both.rrup.shape == (len(both), 2)
    fault = named(both, "F1 ")
    assert fault.rrup[0, 1] == pytest.approx(46.8, abs=0.3)  # half a degree of longitude away
    assert named(both, "F2 ").rake[0] == 90  # Hokkaido is being squeezed
