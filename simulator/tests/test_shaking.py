import dataclasses

import numpy as np
import pytest
from openquake.hazardlib import valid
from openquake.hazardlib.contexts import simple_cmaker
from openquake.hazardlib.geo import Mesh, Point
from openquake.hazardlib.scalerel import WC1994
from openquake.hazardlib.site import Site as OqSite
from openquake.hazardlib.site import SiteCollection
from openquake.hazardlib.source.rupture import get_planar
from scipy.stats import norm
from test_parts import quakes

from chipquake_sim import shaking
from chipquake_sim.parts import KINDS, ShakingOdds, Site

REGIONS = "taiwan korea kyushu hokkaido arizona texas oregon ohio ireland".split()
FIRM = Site("a", 121.0, 24.8, 500, 400, 600, "taiwan")
SOFT = Site("b", 120.3, 23.1, 220, 200, 240, "taiwan")


def some_set(**formulas):
    names = dict(crust="Lin2009", interface="LinLee2008SInter", slab="LinLee2008SSlab")
    return shaking.FormulaSet("taiwan", "test", 1.0, **(names | formulas))


def odds(tau=0.3, phi=0.4, n=1, s=2):
    one = np.ones((n, s))
    return ShakingOdds("test", one * np.log(0.2), one * tau, one * phi)


@pytest.mark.parametrize("region", REGIONS)
def test_every_region_has_three_rivals_whose_weights_add_up_to_1(region):
    sets = shaking.formula_sets(region)
    assert len({(s.crust, s.interface, s.slab) for s in sets}) >= 3
    assert sum(s.weight for s in sets) == pytest.approx(1)


def test_taiwan_keeps_each_formulas_published_weight():
    sets = shaking.formula_sets("taiwan")
    for kind, name, published in (
        ("crust", "CampbellBozorgnia2014", 0.15),
        ("interface", "PhungEtAl2020SInter", 0.28),
        ("interface", "AbrahamsonGulerce2020SInterTaiwan", 0.24),
        ("interface", "ChaoEtAl2020SInter", 0.23),
        ("slab", "LinLee2008SSlab", 0.26),
    ):
        got = sum(s.weight for s in sets if getattr(s, kind) == name)
        assert got == pytest.approx(published, abs=0.02)


def test_an_unknown_region_is_refused():
    with pytest.raises(ValueError):
        shaking.formula_sets("atlantis")


def test_the_mean_and_spread_match_the_formula_worked_out_by_hand():
    """Lin and Lee (2008): firm and soft ground, plate boundary (first) and slab (second)."""
    q = quakes(2, mag=np.array([7.0, 6.0]), kind=np.array([1, 2]), hypo_depth=np.array([20, 50.0]))
    r = q.rhypo[0, 0]
    firm = -2.5 + 1.205 * 7 - 1.90499 * np.log(r + 0.51552 * np.exp(0.63255 * 7)) + 0.0075 * 20
    soft = -0.9 + 6 - 1.9 * np.log(r + 0.99178 * np.exp(0.52632 * 6)) + 0.004 * 50 + 0.31
    got = shaking.expected_shaking(q, [FIRM, SOFT], some_set())
    assert got.mean[0, 0] == pytest.approx(firm) and got.mean[1, 1] == pytest.approx(soft)
    assert got.phi[0, 0] / got.tau[0, 0] == pytest.approx(1.3)
    assert np.hypot(got.phi, got.tau)[0, 0] == pytest.approx(0.5268)


def real_quake(kind):
    """One real slanted fault patch near both sites, as OpenQuake holds it and as Ruptures."""
    depth = {"crust": 10.0, "interface": 25.0, "slab": 60.0}[kind]
    start = OqSite(Point(120.8, 24.0, depth))
    rup = get_planar(start, WC1994(), 7.1, 1.5, 20.0, 40.0, 90.0, "*")
    mesh = Mesh(np.array([FIRM.lon, SOFT.lon]), np.array([FIRM.lat, SOFT.lat]))
    face, ones = rup.surface, np.ones(1)
    ours = quakes(
        1,
        mag=ones * 7.1,
        dip=ones * face.get_dip(),
        ztor=ones * face.get_top_edge_depth(),
        width=ones * face.get_width(),
        hypo_lon=ones * 120.8,
        hypo_lat=ones * 24.0,
        hypo_depth=ones * depth,
        kind=np.array([KINDS.index(kind)]),
        rrup=face.get_min_distance(mesh)[None],
        rjb=face.get_joyner_boore_distance(mesh)[None],
        rx=face.get_rx_distance(mesh)[None],
        ry0=face.get_ry0_distance(mesh)[None],
        rhypo=rup.hypocenter.distance_to_mesh(mesh)[None],
    )
    return rup, ours


def openquakes_answer(formula, rup, region):
    """Mean, total spread and its two parts, with OpenQuake measuring the distances itself."""
    extras = dict(z1pt4=300.0, xvf=0.0, region=0, vs30measured=False, backarc=region == "korea")
    ground = [OqSite(Point(p.lon, p.lat), p.vs30, -999, -999, **extras) for p in (FIRM, SOFT)]
    maker = simple_cmaker([valid.gsim(formula.replace("; ", "\n"))], ["PGA"], truncation_level=5.0)
    return maker.get_mean_stds(list(maker.get_ctxs([rup], SiteCollection(ground))))[:, 0, 0]


def test_every_formula_in_every_set_matches_openquake():
    done = set()
    for one in (s for region in [*REGIONS, "taiwan_2020"] for s in shaking.formula_sets(region)):
        for kind in KINDS:
            formula = getattr(one, kind)
            if (formula, one.region == "korea") in done:
                continue
            done.add((formula, one.region == "korea"))
            rup, ours = real_quake(kind)
            mean, total, tau, phi = openquakes_answer(formula, rup, one.region)
            places = [dataclasses.replace(p, region=one.region) for p in (FIRM, SOFT)]
            got = shaking.expected_shaking(ours, places, one)
            assert np.allclose(got.mean[0], mean, atol=1e-3), formula
            if tau.all():  # the two parts, because a paper's rounded total can be a little off
                assert np.allclose([got.tau[0], got.phi[0]], [tau, phi], atol=1e-3), formula
            else:
                assert np.allclose(np.hypot(got.tau, got.phi)[0], total, atol=1e-3), formula
    assert len(done) > 50


@pytest.mark.parametrize("region", ["taiwan", "texas"])
def test_the_batches_and_the_order_of_the_quakes_change_nothing(region, monkeypatch):
    rng = np.random.default_rng(1)
    n = 60
    q = quakes(n, mag=rng.uniform(5, 8, n), kind=rng.integers(0, 3, n), branch=np.zeros(n, int))
    one = shaking.formula_sets(region)[0]
    alone = [shaking.expected_shaking(q.pick([i]), [FIRM, SOFT], one) for i in range(n)]
    monkeypatch.setattr(shaking, "BATCH", 7)
    mixed = rng.permutation(n)
    together = shaking.expected_shaking(q.pick(mixed), [FIRM, SOFT], one)
    for part in ("mean", "tau", "phi"):
        expected = np.concatenate([getattr(a, part) for a in alone])
        assert np.allclose(getattr(together, part), expected[mixed])


def test_sites_in_the_wrong_order_are_refused():
    with pytest.raises(ValueError):
        shaking.expected_shaking(quakes(), [SOFT, FIRM], some_set())


def test_the_link_falls_with_distance():
    near = dataclasses.replace(FIRM, id="c", lat=FIRM.lat + 13.392 / 111.195)
    far = dataclasses.replace(FIRM, id="d", lon=-112.0)
    link = shaking.site_link([FIRM, near, far])
    assert np.allclose(np.diag(link), 1) and np.allclose(link, link.T)
    assert link[0, 1] == pytest.approx(np.exp(-1), abs=1e-3)  # by hand
    assert link[0, 2] < 1e-6
    other = shaking.site_link([FIRM, near], "JB2009")
    assert other[0, 1] == pytest.approx(np.exp(-3 * 13.392 / 40.7), abs=1e-3)


def test_drawn_shaking_has_the_right_middle_spread_and_link():
    rng = np.random.default_rng(2)
    link = np.array([[1, 0.5], [0.5, 1]])
    got = np.log(shaking.draw_shaking(odds(), np.zeros(200_000, int), link, rng))
    assert got.mean(0) == pytest.approx(np.log(0.2), abs=0.005)
    assert got.std(0) == pytest.approx(0.5, abs=0.005)
    # shared 0.3 squared, plus half of 0.4 squared, over 0.5 squared
    assert np.corrcoef(got.T)[0, 1] == pytest.approx((0.09 + 0.08) / 0.25, abs=0.01)


def test_shaking_stops_5_spreads_from_the_middle():
    class Wild:
        def standard_normal(self, shape):
            return np.full(shape, 100.0)

    got = shaking.draw_shaking(odds(), np.array([0]), np.eye(2), Wild())
    assert got == pytest.approx(0.2 * np.exp(5 * 0.5))
    assert (shaking.chance_above(odds(), 0.2 * np.exp(5.01 * 0.5)) == 0).all()


def test_the_exact_chance_matches_the_normal_curve_and_the_draws():
    level = 0.2 * np.exp(0.5)  # one spread above the middle
    exact = shaking.chance_above(odds(), level)
    assert exact == pytest.approx(norm.sf(1))
    drawn = shaking.draw_shaking(
        odds(), np.zeros(200_000, int), np.eye(2), np.random.default_rng(3)
    )
    assert (drawn > level).mean(0) == pytest.approx(norm.sf(1), abs=0.004)


def test_the_hazard_curve_weighs_the_branches():
    """At the middle value each quake has a 1 in 2 chance. The first is in both branches."""
    curve = shaking.hazard_curve(quakes(), odds(n=3), [0.2, 1e-6])
    assert curve.shape == (2, 2)
    assert curve[1] == pytest.approx(0.01 * (1 + 0.4 + 0.6))
    assert curve[0] == pytest.approx(0.01)
