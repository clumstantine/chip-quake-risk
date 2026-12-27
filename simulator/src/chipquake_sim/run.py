"""Join the parts: every rival view of one region, from its quakes to the bad event's rate.

A view is one mix of choices: which quake model (and which branch of it), which shaking formula, how
soft the ground is, how plants recover, and how the world's output is split. Nobody knows which view
is right, so each one is run on its own and the results stay apart until the end.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .loss import cut_off, days_of_output_lost
from .odds import choose_quakes
from .parts import Ruptures, Site
from .recovery import Fitted, RecoveryModel
from .shaking import (
    LARGER_DIRECTION,
    FormulaSet,
    chance_above,
    draw_shaking,
    expected_shaking,
    site_link,
)

STRONG = 0.2  # in g. A quake is worth drawing often if it can shake a big site this hard
TYPICAL = 0.3  # in g. The shaking of a typical bad event, used to line up mild and harsh
CHOICES = ("quakes", "formula", "ground", "recovery", "shares")


@dataclass(frozen=True)
class RegionResult:
    """What one region's quakes can do, for each named map of who makes what.

    `rate` and `error` have one direction for each of CHOICES: how many bad events a year, and the
    standard error from simulation. `pool` has every drawn quake of every view: the days of world
    output it cost, its weight in events a year (with the view's own weight in there) and the number
    of its draw. The recovery models share draws, and `yearly_loss` has to know that.
    """

    weights: dict[str, np.ndarray]
    names: dict[str, list[str]]
    rate: dict[str, np.ndarray]
    error: dict[str, np.ndarray]
    pool: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def run_region(
    models: Sequence[tuple[str, float, Ruptures]],
    sites: Sequence[Site],
    formulas: Sequence[FormulaSet],
    recoveries: Sequence,
    maps: dict[str, Sequence[dict[str, float]]],
    *,
    grounds: dict[str, float],
    draws: int,
    rng: np.random.Generator,
    day: float = 30,
    least: float = 0.25,
) -> RegionResult:
    """Run every view of one region.

    `models` are rival quake models: name, chance of being the right one, quakes. Each of the
    `maps` is a list of possible worlds, all as likely: a share of world output for each site id.
    `grounds` gives a chance to each end of the ground's range: "low", "best" and "high".
    """
    branches = [
        (f"{name}, branch {b}", chance * share, ruptures, b)
        for name, chance, ruptures in models
        for b, share in enumerate(ruptures.branch_weights)
    ]
    names = {
        "quakes": [b[0] for b in branches],
        "formula": [f.name for f in formulas],
        "ground": list(grounds),
        "recovery": [r.name for r in recoveries],
    }
    weights = {
        "quakes": np.array([b[1] for b in branches]),
        "formula": np.array([f.weight for f in formulas]) / sum(f.weight for f in formulas),
        "ground": np.array(list(grounds.values())),
        "recovery": np.array([r.weight for r in recoveries]),
    }
    count = len(next(iter(maps.values())))
    if not count or any(len(worlds) != count for worlds in maps.values()):
        raise ValueError("every map needs the same number of versions, and at least one")
    for name, w in weights.items():
        if (w <= 0).any() or abs(w.sum() - 1) > 1e-6:
            raise ValueError(f"the weights of {name} have to be above 0 and add up to 1")
    shares_of = {
        m: np.array([[float(world[s.id]) for world in worlds] for s in sites])
        for m, worlds in maps.items()
    }
    shape = tuple(len(w) for w in weights.values())
    rate = {m: np.zeros((*shape, count)) for m in maps}
    error = {m: np.zeros_like(r) for m, r in rate.items()}
    pool = {m: ([], [], []) for m in maps}
    drawn = 0
    link = site_link(sites)
    taiwan = np.array([s.region.startswith("taiwan") for s in sites])
    matters = np.max([shares.mean(axis=1) for shares in shares_of.values()], axis=0)

    for f, formula in enumerate(formulas):
        for g, ground in enumerate(grounds):
            here = [replace(s, vs30=_ground(s, ground)) for s in sites]
            odds_of = {id(r): expected_shaking(r, here, formula) for _, _, r in models}
            for q, (_, _, ruptures, branch) in enumerate(branches):
                odds = odds_of[id(ruptures)]
                going = (ruptures.branch == branch) | (ruptures.branch < 0)
                score = np.sqrt(chance_above(odds, STRONG) @ matters)
                quake, worth = choose_quakes(ruptures.rate * going, score, draws, rng)
                _check_weights(ruptures.rate * going @ score, score[quake] * worth)
                pga = LARGER_DIRECTION * draw_shaking(odds, quake, link, rng)
                number = np.arange(drawn, drawn + draws)
                drawn += draws
                for r, recovery in enumerate(recoveries):
                    downtime = recovery.draw(pga, rng, taiwan)
                    view = weights["quakes"][q] * weights["formula"][f]
                    view *= weights["ground"][g] * weights["recovery"][r]
                    for m, shares in shares_of.items():
                        parts = cut_off(downtime, shares, day, least) * worth[:, None]
                        rate[m][q, f, g, r] = parts.sum(axis=0)
                        error[m][q, f, g, r] = parts.std(axis=0, ddof=1) * np.sqrt(draws)
                        lost = days_of_output_lost(downtime, shares.mean(axis=1))
                        pool[m][0].append(lost[lost > 0])
                        pool[m][1].append(worth[lost > 0] * view)
                        pool[m][2].append(number[lost > 0])

    weights["shares"] = np.full(count, 1 / count)
    names["shares"] = [f"version {n}" for n in range(count)]
    joined = {m: tuple(np.concatenate(part) for part in parts) for m, parts in pool.items()}
    return RegionResult(weights, names, rate, error, joined)


def add_regions(regions: Sequence[RegionResult]) -> RegionResult:
    """The whole world: the first region's views, with the other regions' danger added.

    Regions are far apart, so no quake hits two of them and their rates add up. All regions have to
    be run with the same recovery models and the same share maps, because those choices are about
    the whole world. The quake models and formulas of the other regions are averaged by weight.
    That keeps the number of views small, and it's fine as long as the first region has most of the
    danger, which is Taiwan here.
    """
    first, *others = regions
    rate = {m: r.copy() for m, r in first.rate.items()}
    square = {m: e**2 for m, e in first.error.items()}
    pool = {m: [parts] for m, parts in first.pool.items()}
    used = max((int(p[2].max(initial=-1)) for p in first.pool.values()), default=-1) + 1
    for other in others:
        if other.names["recovery"] != first.names["recovery"] or other.rate.keys() != rate.keys():
            raise ValueError("regions need the same recovery models and the same maps")
        each = [other.weights[c] for c in ("quakes", "formula", "ground")]
        for m in rate:
            rate[m] += np.einsum("q,f,g,qfgrs->rs", *each, other.rate[m])
            square[m] += np.einsum("q,f,g,qfgrs->rs", *(w**2 for w in each), other.error[m] ** 2)
            days, weights, draw = other.pool[m]
            pool[m].append((days, weights, draw + used))
        used += max(int(p[2].max(initial=-1)) for p in other.pool.values()) + 1
    joined = {
        m: tuple(np.concatenate(c) for c in zip(*parts, strict=True)) for m, parts in pool.items()
    }
    error = {m: np.sqrt(s) for m, s in square.items()}
    return RegionResult(first.weights, first.names, rate, error, joined)


def split(models: Sequence[RecoveryModel], versions: int) -> list[RecoveryModel]:
    """Swap each fitted model for a few of its own sets of numbers, so the range over views also
    shows how unsure each model is about itself.

    The sets are lined up from mild to harsh and cut into equal slices, and the middle one of each
    slice is used. Picking at random instead moved the main number by a fifth from one try to the
    next. For the middle value, use the models whole: that uses every set.
    """
    out = []
    for model in models:
        if not isinstance(model, Fitted):
            out.append(model)
            continue
        harsh = np.argsort(model.chances(np.array([TYPICAL]), 30)[:, 0], kind="stable")
        middles = (np.arange(versions) + 0.5) * len(model) / versions
        for k in harsh[middles.astype(int)]:
            one = model.only(int(k))
            out.append(replace(one, name=f"{model.name}, {k}", weight=model.weight / versions))
    return out


def _ground(site: Site, end: str) -> float:
    return {"low": site.vs30_low, "best": site.vs30, "high": site.vs30_high}[end]


def _check_weights(exact: float, parts: np.ndarray) -> None:
    """The weighted draws have to give back a number we also know exactly, or something is wrong."""
    error = parts.std(ddof=1) * np.sqrt(len(parts))
    if abs(parts.sum() - exact) > max(6 * error, 1e-9 * exact):
        raise RuntimeError(f"the weights of the draws are off: {parts.sum():.4g}, not {exact:.4g}")
