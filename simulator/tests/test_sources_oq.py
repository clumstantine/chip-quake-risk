"""A tiny made-up model near 0 degrees east, 0 degrees north, where distances are easy by hand."""

import numpy as np
import pytest
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib.imt import PGA

from chipquake_sim.parts import ANY_BRANCH, KINDS
from chipquake_sim.sources_oq import merge_alike, read_model

KM = 1 / 111.195  # one km in degrees, for an earth with a radius of 6371 km
SITES = [("east", 30 * KM, 0.0), ("west", -20 * KM, 0.0)]
HEAD = '<nrml xmlns:gml="http://www.opengis.net/gml" xmlns="http://openquake.org/xmlns/nrml/0.5">'

TREE = """<logicTree logicTreeID="t">
<logicTreeBranchSet uncertaintyType="sourceModel" branchSetID="s">
 <logicTreeBranch branchID="b"><uncertaintyModel>fault.xml</uncertaintyModel>
 <uncertaintyWeight>1</uncertaintyWeight></logicTreeBranch></logicTreeBranchSet>
<logicTreeBranchSet uncertaintyType="extendModel" branchSetID="e">
 <logicTreeBranch branchID="e1"><uncertaintyModel>near.xml</uncertaintyModel>
 <uncertaintyWeight>0.7</uncertaintyWeight></logicTreeBranch>
 <logicTreeBranch branchID="e2"><uncertaintyModel>far.xml</uncertaintyModel>
 <uncertaintyWeight>0.2</uncertaintyWeight></logicTreeBranch>
 <logicTreeBranch branchID="e3"><uncertaintyModel>farther.xml</uncertaintyModel>
 <uncertaintyWeight>0.1</uncertaintyWeight></logicTreeBranch>
</logicTreeBranchSet></logicTree>"""

# straight up and down, from 10 to 20 km deep, right under the line from 0 to 0.2 degrees north
FAULT = """<simpleFaultSource id="F" name="Made-up fault"><simpleFaultGeometry>
<gml:LineString><gml:posList>0 -0.1 0 0.1</gml:posList></gml:LineString><dip>90</dip>
<upperSeismoDepth>10</upperSeismoDepth><lowerSeismoDepth>20</lowerSeismoDepth>
</simpleFaultGeometry><magScaleRel>WC1994</magScaleRel><ruptAspectRatio>2</ruptAspectRatio>
<incrementalMFD binWidth="0.1" minMag="7"><occurRates>0.01 0</occurRates></incrementalMFD>
<rake>0</rake></simpleFaultSource>"""

AREA = """<areaSource id="A" name="Zone"><areaGeometry><gml:Polygon><gml:exterior>
<gml:LinearRing><gml:posList>{w} -0.2 {w} 0.2 {e} 0.2 {e} -0.2</gml:posList></gml:LinearRing>
</gml:exterior></gml:Polygon><upperSeismoDepth>0</upperSeismoDepth>
<lowerSeismoDepth>30</lowerSeismoDepth></areaGeometry><magScaleRel>WC1994</magScaleRel>
<ruptAspectRatio>1</ruptAspectRatio>
<truncGutenbergRichterMFD aValue="4" bValue="1" minMag="4" maxMag="7"/><nodalPlaneDist>
<nodalPlane probability="0.5" strike="0" dip="90" rake="0"/>
<nodalPlane probability="0.5" strike="90" dip="45" rake="90"/></nodalPlaneDist><hypoDepthDist>
<hypoDepth probability="0.4" depth="8"/><hypoDepth probability="0.6" depth="15"/>
</hypoDepthDist></areaSource>"""

JOB = """[erf]
rupture_mesh_spacing = 2
width_of_mfd_bin = {width}
area_source_discretization = 10
[calculation]
source_model_logic_tree_file = tree.xml
"""


def group(kind, source):
    return f"""{HEAD}<sourceModel name="m"><sourceGroup name="g" tectonicRegion="{kind}">
    {source}</sourceGroup></sourceModel></nrml>"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "tree.xml").write_text(f"{HEAD}{TREE}</nrml>")
    (tmp_path / "job.ini").write_text(JOB.format(width=0.5))
    (tmp_path / "fault.xml").write_text(group("Subduction Interface", FAULT))
    for name, west in ("near", -0.3), ("far", 3), ("farther", 5):
        area = AREA.format(w=west, e=west + 0.6)
        (tmp_path / f"{name}.xml").write_text(group("Active Shallow Crust", area))
    return tmp_path


def read(folder, **options):
    return read_model(folder, "here", SITES, reach_km=200, **options)


def test_distances_to_a_fault_match_the_ones_worked_out_by_hand(folder):
    quakes = read(folder)
    fault = quakes.pick(quakes.source == quakes.source_names.index("F Made-up fault"))
    # magnitude 7 needs more room than this fault has, so it breaks all of it, in one way only
    assert len(fault) == 1 and fault.rate[0] == pytest.approx(0.01)
    assert fault.rjb[0] == pytest.approx([30, 20], abs=0.1)
    assert fault.rrup[0] == pytest.approx([np.hypot(30, 10), np.hypot(20, 10)], abs=0.1)
    assert fault.rhypo[0] == pytest.approx([np.hypot(30, 15), 25], abs=0.6)
    assert fault.rx[0] == pytest.approx([30, -20], abs=0.1)
    assert (fault.ztor[0], fault.dip[0]) == pytest.approx((10, 90), abs=0.1)
    assert fault.width[0] == pytest.approx(10, abs=0.1)
    assert KINDS[fault.kind[0]] == "interface"


def test_the_distances_in_one_row_are_all_for_the_same_quake(folder):
    """Work out where each quake starts from its own row, and measure to each site ourselves."""
    quakes = read(folder)
    for column, (_, lon, lat) in enumerate(SITES):
        flat = np.hypot(quakes.hypo_lon - lon, quakes.hypo_lat - lat) / KM
        assert quakes.rhypo[:, column] == pytest.approx(np.hypot(flat, quakes.hypo_depth), abs=0.1)


def test_a_file_in_every_branch_is_shared_and_branches_that_look_the_same_are_joined(folder):
    quakes = read(folder)
    # the two far zones are out of reach, so those two branches hold the same quakes: only F
    assert quakes.branch_weights == pytest.approx((0.7, 0.3))
    is_fault = quakes.source == quakes.source_names.index("F Made-up fault")
    assert (quakes.branch[is_fault] == ANY_BRANCH).all()
    assert (quakes.branch[~is_fault] == 0).all()
    assert len(quakes.in_branch(1)) == 1


def test_rival_views_that_hardly_matter_can_be_averaged(folder):
    apart = read_model(folder, "here", SITES, reach_km=400)
    joined = read_model(folder, "here", SITES, reach_km=400, average="far.xml")
    is_far = joined.source == joined.source_names.index("A Zone")
    is_far &= (joined.hypo_lon > 2) & (joined.hypo_lon < 4)
    # the view with the far zone had a chance of 0.2, so its quakes now count for a fifth, always
    assert (joined.branch[is_far] == ANY_BRANCH).all()
    assert joined.rate[is_far].sum() == pytest.approx(0.2 * (10**-1 - 10**-3), rel=0.01)
    on_average = [
        sum(w * q.in_branch(b).rate.sum() for b, w in enumerate(q.branch_weights))
        for q in (apart, joined)
    ]
    assert on_average[0] == pytest.approx(on_average[1])


def test_the_number_of_quakes_a_year_is_the_one_in_the_file(folder):
    quakes = read(folder).in_branch(0)
    zone = quakes.pick(quakes.source == quakes.source_names.index("A Zone"))
    # Gutenberg-Richter: 10^(4 - magnitude) quakes a year are at least that big
    assert zone.rate.sum() == pytest.approx(10**-1 - 10**-3)
    assert sorted(set(zone.mag.round(2))) == [5.25, 5.75, 6.25, 6.75]  # steps from the job file
    assert zone.rate[zone.hypo_depth == 8].sum() == pytest.approx(0.4 * zone.rate.sum())


def test_far_quakes_are_not_replaced_by_an_average_one(folder):
    """OpenQuake does that by default, to save time, for quakes over 100 km from every site."""
    far = read_model(folder, "here", SITES, reach_km=400).in_branch(1)
    zone = far.pick(far.source == far.source_names.index("A Zone"))
    assert set(zone.hypo_depth) == {8, 15} and set(zone.dip) == {90, 45}


def test_a_very_long_break_is_never_nearer_than_the_ground_above_it(folder):
    """OpenQuake is up to 1% short there: a flat fault can't follow the curve of the earth."""
    longer = (folder / "far.xml").read_text().replace('maxMag="7"', 'maxMag="8.5"')
    (folder / "far.xml").write_text(longer)
    far = read_model(folder, "here", SITES, reach_km=400).in_branch(1)
    long = far.pick((far.mag > 8) & (far.dip == 90))  # north to south, about 340 km long
    by_hand = [(long.hypo_lon - lon) / KM for _, lon, _ in SITES]
    assert long.rjb == pytest.approx(np.transpose(by_hand), rel=0.002)
    assert (long.rrup >= long.rjb).all()


def test_merging_keeps_the_rate_of_every_source_and_size_exactly(folder):
    every, fewer = read(folder), read(folder, alike=0.1)
    assert len(fewer) < 0.7 * len(every)
    for source in range(len(every.source_names)):
        for mag in np.unique(every.mag):
            a, b = (q.rate[(q.source == source) & (q.mag == mag)].sum() for q in (every, fewer))
            assert a == pytest.approx(b, rel=1e-12)
    assert rate_of_strong_shaking(fewer) == pytest.approx(rate_of_strong_shaking(every), rel=0.05)


def test_quakes_are_merged_only_if_every_site_is_as_far_away():
    quake = dict(mag=np.full(3, 6.0), rate=np.array([1.0, 2.0, 4.0]), source=np.zeros(3, int))
    quake["rrup"] = np.array([[50.0, 80.0], [50.1, 80.1], [50.0, 95.0]])
    left = merge_alike(quake, 0.1, np.random.default_rng(0))
    assert sorted(left["rate"]) == [3, 4]


def rate_of_strong_shaking(quakes, level=0.1):
    """How often a year each site gets over `level` g on rock, in branch 0."""
    return sum_of_odds(quakes.in_branch(0), level)


def sum_of_odds(q, level):
    from scipy.stats import norm

    formula, answer = BooreEtAl2014(), []
    for s in range(len(q.sites)):
        ctx = np.zeros(len(q), [(n, float) for n in ("mag", "rake", "rjb", "vs30", "z1pt0")])
        ctx["mag"], ctx["rake"], ctx["rjb"] = q.mag, q.rake, q.rjb[:, s]
        ctx["vs30"], ctx["z1pt0"] = 760, 40
        mean, sigma, tau, phi = (np.zeros((1, len(q))) for _ in range(4))
        formula.compute(ctx.view(np.recarray), [PGA()], mean, sigma, tau, phi)
        answer.append(q.rate @ norm.sf((np.log(level) - mean[0]) / sigma[0]))
    return np.array(answer)


def test_the_hazard_is_the_same_as_openquake_works_out_itself(folder):
    from openquake.hazardlib.calc.hazard_curve import calc_hazard_curves
    from openquake.hazardlib.geo import Point
    from openquake.hazardlib.nrml import to_python
    from openquake.hazardlib.site import Site, SiteCollection
    from openquake.hazardlib.sourceconverter import SourceConverter

    ground = [Site(Point(lon, lat), vs30=760.0, z1pt0=40.0) for _, lon, lat in SITES]
    steps = SourceConverter(1.0, 2.0, None, 0.5, 10.0)
    groups = [g for f in ("near", "fault") for g in to_python(str(folder / f"{f}.xml"), steps)]
    formulas = {g.trt: BooreEtAl2014() for g in groups}
    theirs = calc_hazard_curves(groups, SiteCollection(ground), {"PGA": [0.1]}, formulas)
    ours = rate_of_strong_shaking(read(folder, min_mag=4))
    assert ours == pytest.approx(-np.log(1 - theirs["PGA"][:, 0]), rel=0.02)


def test_a_logic_tree_we_cannot_read_is_refused_instead_of_misread(folder):
    tree = (folder / "tree.xml").read_text().replace("extendModel", "bGRRelative")
    for number, name in enumerate(("near.xml", "far.xml", "farther.xml")):
        tree = tree.replace(name, f"0.{number + 1}")
    (folder / "tree.xml").write_text(tree)
    with pytest.raises(ValueError, match="bGRRelative"):
        read(folder)
