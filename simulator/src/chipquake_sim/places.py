"""Where the plants are, how soft their ground is, and how much of the world's chips each makes.

Shares are of advanced logic (below 10 nm), counted in wafers a month. There's a map for what runs
at the end of 2025 (`end_2025`), one for the plans for 2028 and one for a 2032 forecast. Output
with no site in our list is called `elsewhere`. The simulator never shakes it.

We count Samsung's 8 nm but not Intel 7, which is Intel's name for its 10 nm chips. The low end of
a share also allows for the world being as big as SEMI, the industry's trade group, says. That's
982,000 wafers a month in 2025 and 1.4 million in 2028, and we could only place 682,000 and
1,116,000 of them.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .parts import Site

DATA = Path(__file__).parents[2] / "data"
TRIES = 100_000


def load_sites(vs30: str = "best") -> list[Site]:
    """Every site, with its ground. `vs30` picks the "best" guess, the "low" end or the "high"."""
    ground = {
        row["site"]: {end: float(row[f"vs30_{end}"]) for end in ("best", "low", "high")}
        for row in _rows("ground")
    }
    return [
        Site(
            id=row["id"],
            lon=float(row["lon"]),
            lat=float(row["lat"]),
            vs30=ground[row["id"]][vs30],
            vs30_low=ground[row["id"]]["low"],
            vs30_high=ground[row["id"]]["high"],
            region=row["region"],
        )
        for row in _rows("sites")
    ]


def load_shares(map: str, which: str = "best") -> dict[str, float]:
    """Each site's share of the world. Only the "best" shares add up to 1, not "low" or "high"."""
    rows = _rows("shares")
    if map not in (known := sorted({row["map"] for row in rows})):
        raise ValueError(f"there's no map called {map}, only {', '.join(known)}")
    return {row["site"]: float(row[which]) for row in rows if row["map"] == map}


def draw_shares(map: str, rng: np.random.Generator) -> dict[str, float]:
    """One possible world: random shares inside the ranges that add up to 1.

    It draws every site on its own, with values near the best guess the most likely, then scales
    them all to add up to 1. If that pushes a site out of its range, it starts again.
    """
    low, best, high = (load_shares(map, which) for which in ("low", "best", "high"))
    sites, low, best, high = list(best), *(np.array(list(d.values())) for d in (low, best, high))
    unsure = high > low
    for _ in range(TRIES):
        drawn = best.copy()
        drawn[unsure] = rng.triangular(low[unsure], best[unsure], high[unsure])
        drawn /= drawn.sum()
        if ((low <= drawn) & (drawn <= high)).all():
            return dict(zip(sites, drawn.tolist(), strict=True))
    raise ValueError(f"the ranges in map {map} leave no room for shares that add up to 1")


def _rows(name: str) -> list[dict[str, str]]:
    with open(DATA / f"{name}.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
