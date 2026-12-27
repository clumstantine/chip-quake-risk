"""How hard the ground shakes at each site, for every quake that could happen.

A shaking formula gives the middle value and the spread at one place. OpenQuake holds hundreds of
them. No single one is right, so each region gets several rival sets, each with a weight.

What a formula wants to know and nobody measured at the plants:
- how deep the soft layers go (z1pt0, z2pt5): each formula uses its own usual depth for that vs30
- the same for Japan's formula (z1pt4): 300 m, the depth at which it changes nothing
- whether vs30 was measured at the plant: no, which makes a few formulas spread wider
- which side of the volcanoes the site is on: only Korea's formulas ask, and Korea is behind them
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openquake.hazardlib import valid
from openquake.hazardlib.contexts import simple_cmaker
from openquake.hazardlib.correlation import hmcorrelation, jbcorrelation
from openquake.hazardlib.geo.geodetic import geodetic_distance
from openquake.hazardlib.imt import PGA
from scipy.stats import norm

from chipquake_sim.parts import KINDS, PER_QUAKE, PER_SITE, Ruptures, ShakingOdds, Site

FORMULAS = Path(__file__).parents[2] / "data" / "formulas.csv"
BATCH = 50_000  # quakes at a time, to keep memory low
CUT = 5.0  # shaking never lands further than this many spreads from the middle
# Within-quake spread over between-quake spread, for formulas that only give the total.
# Crust: Taiwan's records (Sokolov et al. 2010, https://doi.org/10.3319/tao.2010.05.03.01(t)).
# The other two are our guess, from the formulas that do give both parts.
WITHIN_OVER_BETWEEN = {"crust": 1.5, "interface": 1.3, "slab": 1.3}


@dataclass(frozen=True)
class FormulaSet:
    """One rival view of how the ground shakes: an OpenQuake formula for each kind of quake."""

    region: str
    name: str
    weight: float  # chance that this set is the best one. A region's weights add up to 1
    crust: str
    interface: str
    slab: str


def formula_sets(region: str) -> list[FormulaSet]:
    """The rival sets for a region. "taiwan_2020" gives the older model's, for checks only."""
    with FORMULAS.open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["region"] == region]
    if not rows:
        raise ValueError(f"no formulas for {region}")
    total = sum(float(row["weight"]) for row in rows)  # published weights are rounded
    return [
        FormulaSet(region, row["name"], float(row["weight"]) / total, *(row[k] for k in KINDS))
        for row in rows
    ]


def _site_facts(site: Site) -> dict:
    """What formulas ask about the ground. -999 tells OpenQuake to use the formula's own guess."""
    return dict(
        lon=site.lon,
        lat=site.lat,
        vs30=site.vs30,
        vs30measured=False,
        z1pt0=-999,
        z2pt5=-999,
        z1pt4=300,
        backarc=site.region == "korea",
        region=0,  # Europe's formula: no adjustment for a particular area
        xvf=0,  # Europe's subduction formulas, which never matter in Ireland
    )


def _run(maker, ruptures: Ruptures, rows: np.ndarray, facts: dict) -> np.ndarray:
    """Mean, total spread, between-quake and within-quake spread, each (quakes, sites).

    The rows have to run from the smallest quake to the biggest.
    """
    n, s = len(rows), len(ruptures.sites)
    ctx = maker.new_ctx(n * s)
    for name in ctx.dtype.names:
        if name in PER_SITE:
            ctx[name] = getattr(ruptures, name)[rows].ravel()
        elif name in PER_QUAKE:
            ctx[name] = np.repeat(getattr(ruptures, name)[rows], s)
        elif name in facts:
            ctx[name] = np.tile(facts[name], n)
    # The eastern US tables take one size at a time. OpenQuake splits them, smallest size first
    return maker.get_mean_stds([ctx], split_by_mag=True)[:, 0, 0].reshape(4, n, s)


def expected_shaking(
    ruptures: Ruptures, sites: Sequence[Site], formula_set: FormulaSet
) -> ShakingOdds:
    """The middle value and spread of the shaking, for every quake at every site."""
    if tuple(site.id for site in sites) != ruptures.sites:
        raise ValueError("the sites have to be the quakes' own sites, in the same order")
    each = [_site_facts(site) for site in sites]
    facts = {name: [one[name] for one in each] for name in each[0]}
    mean, tau, phi = np.empty((3, len(ruptures), len(sites)))
    for number, kind in enumerate(KINDS):
        found = np.flatnonzero(ruptures.kind == number)
        if not len(found):
            continue
        found = found[np.argsort(ruptures.mag[found])]
        formula = valid.gsim(getattr(formula_set, kind).replace("; ", "\n"))
        maker = simple_cmaker([formula], ["PGA"], truncation_level=CUT)
        for start in range(0, len(found), BATCH):
            rows = found[start : start + BATCH]
            mean[rows], total, between, within = _run(maker, ruptures, rows, facts)
            if not between.any():
                ratio = WITHIN_OVER_BETWEEN[kind]
                between = total / np.hypot(1, ratio)
                within = ratio * between
            tau[rows], phi[rows] = between, within
    if not (np.isfinite(mean).all() and (tau > 0).all() and (phi > 0).all()):
        raise ValueError(f"{formula_set.name} gives shaking that isn't a number")
    return ShakingOdds(formula_set.name, mean, tau, phi)


def site_link(sites: Sequence[Site], how: str = "HM2018") -> np.ndarray:
    """How alike the within-quake part is at each pair of sites, from 0 (unlinked) to 1.

    HM2018 fits Taiwan's records best. JB2009 is there to test how much the choice matters.
    """
    lon, lat = np.array([(site.lon, site.lat) for site in sites]).T
    km = geodetic_distance(lon[:, None], lat[:, None], lon, lat)
    if how == "HM2018":
        return hmcorrelation(km, PGA())
    if how == "JB2009":
        return jbcorrelation(km, PGA(), vs30_clustering=True)
    raise ValueError(f"no link called {how}")


# Our formulas give a middle direction of the shaking. USGS's maps of past quakes, which the
# recovery models learned from, give the stronger of the two horizontal directions. For PGA that is
# 1.107 times as much on average (Boore and Kishida 2017, https://doi.org/10.1785/0120160250).
LARGER_DIRECTION = 1.107


def draw_shaking(
    odds: ShakingOdds, quake: np.ndarray, link: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """One throw of the dice for each quake number in `quake`: PGA in g, (len(quake), sites)."""
    mean, tau, phi = odds.mean[quake], odds.tau[quake], odds.phi[quake]
    shared = rng.standard_normal((len(mean), 1))
    own = rng.standard_normal(mean.shape) @ np.linalg.cholesky(link).T
    most = CUT * np.hypot(tau, phi)
    return np.exp(mean + np.clip(tau * shared + phi * own, -most, most))


def chance_above(odds: ShakingOdds, level: float) -> np.ndarray:
    """The exact chance that shaking passes `level` (in g), for every quake at every site."""
    spreads = (np.log(level) - odds.mean) / np.hypot(odds.tau, odds.phi)
    return np.where(spreads < -CUT, 1.0, np.where(spreads < CUT, norm.sf(spreads), 0.0))


def hazard_curve(ruptures: Ruptures, odds: ShakingOdds, levels: Sequence[float]) -> np.ndarray:
    """How many times a year shaking passes each level, (levels, sites), averaged over branches."""
    # ANY_BRANCH is -1, so the 1 at the end is the share for quakes that belong to every branch
    share = np.append(ruptures.branch_weights, 1.0)[ruptures.branch]
    return np.array([(ruptures.rate * share) @ chance_above(odds, level) for level in levels])
