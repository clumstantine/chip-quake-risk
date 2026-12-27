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
from .shaking import FormulaSet, chance_above, draw_shaking, expected_shaking, site_link

STRONG = 0.2  # in g. A quake is worth drawing often if it can shake a big site this hard
CHOICES = ("quakes", "formula", "ground", "recovery", "shares")


@dataclass(frozen=True)
class RegionResult:
    """What one region's quakes can do, for each named map of who makes what.

    `rate` and `error` have one direction for each of CHOICES: how many bad events a year, and the
    standard error from simulation. `pool` has every drawn quake of every view: the days of world
    output it cost, and its weight in events a year. The view's own weight is already in there.
    """

    weights: dict[str, np.ndarray]
    names: dict[str, list[str]]
    rate: dict[str, np.ndarray]
    error: dict[str, np.ndarray]
    pool: dict[str, tuple[np.ndarray, np.ndarray]]


def run_region(
    models: Sequence[tuple[str, float, Ruptures]],
    sites: Sequence[Site],
    formulas: Sequence[FormulaSet],
    recoveries: Sequence,
    maps: dict[str, np.ndarray],
    *,
    grounds: dict[str, float],
    draws: int,
    rng: np.random.Generator,
    day: float = 30,
    least: float = 0.25,
) -> RegionResult:
    """Run every view of one region.

    `models` are rival quake models: name, chance of being the right one, quakes. `maps` gives
    shares of world output, (sites, versions), and every version counts the same. `grounds` gives
    a chance to each end of the ground's range: "low", "best" and "high".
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
    shape = tuple(len(w) for w in weights.values())
    rate = {m: np.zeros((*shape, shares.shape[1])) for m, shares in maps.items()}
    error = {m: np.zeros_like(r) for m, r in rate.items()}
    pool = {m: ([], []) for m in maps}
    link = site_link(sites)
    taiwan = np.array([s.region.startswith("taiwan") for s in sites])
    matters = np.max([shares.mean(axis=1) for shares in maps.values()], axis=0)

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
                pga = draw_shaking(odds, quake, link, rng)
                for r, recovery in enumerate(recoveries):
                    downtime = recovery.draw(pga, rng, taiwan)
                    view = weights["quakes"][q] * weights["formula"][f]
                    view *= weights["ground"][g] * weights["recovery"][r]
                    for m, shares in maps.items():
                        parts = cut_off(downtime, shares, day, least) * worth[:, None]
                        rate[m][q, f, g, r] = parts.sum(axis=0)
                        error[m][q, f, g, r] = parts.std(axis=0, ddof=1) * np.sqrt(draws)
                        lost = days_of_output_lost(downtime, shares.mean(axis=1))
                        pool[m][0].append(lost[lost > 0])
                        pool[m][1].append(worth[lost > 0] * view)

    versions = {m: s.shape[1] for m, s in maps.items()}
    if len(set(versions.values())) != 1:
        raise ValueError("every map needs the same number of versions")
    count = next(iter(versions.values()))
    weights["shares"] = np.full(count, 1 / count)
    names["shares"] = [f"version {n}" for n in range(count)]
    joined = {m: (np.concatenate(d), np.concatenate(w)) for m, (d, w) in pool.items()}
    return RegionResult(weights, names, rate, error, joined)


def split(models: Sequence[RecoveryModel], versions: int, rng) -> list[RecoveryModel]:
    """Swap each fitted model for a few of its own sets of numbers, so the range over views also
    shows how unsure each model is about itself."""
    out = []
    for model in models:
        if not isinstance(model, Fitted):
            out.append(model)
            continue
        for k in rng.choice(len(model), versions, replace=False):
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
