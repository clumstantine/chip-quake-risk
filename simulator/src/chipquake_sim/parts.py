"""The shapes that pass between the parts of the simulator. Every part reads and writes these.

quake sources -> Ruptures -> shaking -> Shaking -> plants stop -> Downtime -> loss -> yearly odds

n = quakes that could happen, m = quakes simulated, s = sites. Shaking is always peak ground
acceleration (PGA) in g. Distances and depths are in km, angles in degrees, times in days.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

KINDS = ("crust", "interface", "slab")  # shallow, on the plate boundary, inside the sinking plate
ANY_BRANCH = -1
PER_QUAKE = "rate mag rake dip ztor width hypo_lon hypo_lat hypo_depth kind branch source".split()
PER_SITE = "rrup rjb rx ry0 rhypo".split()


@dataclass(frozen=True)
class Site:
    """A place with one or more plants. Its ground is a range, because it is rarely measured."""

    id: str
    lon: float
    lat: float
    vs30: float  # best guess of how fast shaking travels in the top 30 m (m/s). Low means soft
    vs30_low: float
    vs30_high: float
    region: str  # which quake model covers it, for example "taiwan"


@dataclass(frozen=True)
class Ruptures:
    """Every quake that one region's model says could happen, and how far each is from each site.

    `rate` is how many a year, if the quake's branch of the model is the true one. A branch is one
    of several rival views of where quakes happen. Exactly one of them is true, with the chances
    in `branch_weights`. A quake with branch ANY_BRANCH belongs to all of them.
    """

    region: str
    sites: tuple[str, ...]
    branch_weights: tuple[float, ...]
    source_names: tuple[str, ...]  # `source` counts into this
    rate: np.ndarray
    mag: np.ndarray
    rake: np.ndarray
    dip: np.ndarray
    ztor: np.ndarray  # depth of the top of the broken patch
    width: np.ndarray
    hypo_lon: np.ndarray
    hypo_lat: np.ndarray
    hypo_depth: np.ndarray
    kind: np.ndarray  # counts into KINDS
    branch: np.ndarray
    source: np.ndarray
    rrup: np.ndarray  # (n, s): nearest point of the broken patch
    rjb: np.ndarray  # (n, s): nearest point of its outline on the map
    rx: np.ndarray  # (n, s): across the fault from its top edge, positive on the side it dips to
    ry0: np.ndarray  # (n, s): along the fault, past its end
    rhypo: np.ndarray  # (n, s): where the quake starts

    def __post_init__(self) -> None:
        n, s = len(self.rate), len(self.sites)
        for name in PER_QUAKE:
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} should have {n} values")
        for name in PER_SITE:
            if getattr(self, name).shape != (n, s):
                raise ValueError(f"{name} should have {n} rows and {s} columns")
        for name in PER_QUAKE + PER_SITE:
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} has a value that isn't a number")
        if (self.rate <= 0).any():
            raise ValueError("every quake needs a rate above 0")
        if abs(sum(self.branch_weights) - 1) > 1e-6:
            raise ValueError("the chances of the branches have to add up to 1")
        if not np.isin(self.branch, [ANY_BRANCH, *range(len(self.branch_weights))]).all():
            raise ValueError("a quake belongs to a branch that isn't there")
        if not np.isin(self.kind, range(len(KINDS))).all():
            raise ValueError("a quake is of a kind that isn't there")
        if n and not (0 <= self.source.min() and self.source.max() < len(self.source_names)):
            raise ValueError("a quake comes from a source that isn't there")
        # rjb can't be more than rrup, apart from rounding
        if (self.rjb > self.rrup + 0.5).any() or (self.rrup < 0).any() or (self.rjb < 0).any():
            raise ValueError("a distance is impossible")

    def __len__(self) -> int:
        return len(self.rate)

    def pick(self, which: np.ndarray) -> Ruptures:
        """Only some of the quakes. `which` is a mask or a list of positions."""
        chosen = {f.name: getattr(self, f.name) for f in fields(self)}
        chosen |= {name: chosen[name][which] for name in PER_QUAKE + PER_SITE}
        return Ruptures(**chosen)

    def in_branch(self, branch: int) -> Ruptures:
        """The quakes that could happen if this branch is the true one."""
        return self.pick((self.branch == branch) | (self.branch == ANY_BRANCH))

    def save(self, file: Path) -> None:
        np.savez_compressed(file, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, file: Path) -> Ruptures:
        with np.load(file, allow_pickle=False) as d:
            kept = {f.name: d[f.name] for f in fields(cls)}
        kept["region"] = str(kept["region"])
        for name in ("sites", "source_names"):
            kept[name] = tuple(map(str, kept[name]))
        kept["branch_weights"] = tuple(map(float, kept["branch_weights"]))
        return cls(**kept)


@dataclass(frozen=True)
class ShakingOdds:
    """What one shaking formula expects at each site for each quake.

    The log of the shaking is mean + tau * a + phi * b. `a` is one draw per quake, shared by every
    site. `b` is one draw per site, and near sites get similar ones.
    """

    formula: str
    mean: np.ndarray  # (n, s): average of ln(PGA in g)
    tau: np.ndarray  # (n, s)
    phi: np.ndarray  # (n, s)


@dataclass(frozen=True)
class Downtime:
    """How long each site is down. Output is 0 for `stopped` days, then climbs in a straight line
    and is back to normal on day `full`. Both are 0 where nothing happened."""

    stopped: np.ndarray  # (m, s)
    full: np.ndarray  # (m, s)

    def __post_init__(self) -> None:
        if self.stopped.shape != self.full.shape:
            raise ValueError("stopped and full should have the same shape")
        # written so that a missing number (NaN) fails too
        if not ((self.stopped >= 0) & (self.full >= self.stopped)).all():
            raise ValueError("a plant can't be back to normal before it restarts")
