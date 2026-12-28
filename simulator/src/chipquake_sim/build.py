"""Where to build: move a little output from Taiwan to another site and see what it saves.

Every site gets the same amount and faces the same simulated quakes. So the difference between two
sites comes from the sites and not from luck.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .odds import PARTS, YearlyLoss, _worst_years


def move(
    shares: dict[str, float], source: Sequence[str], to: str, amount: float
) -> dict[str, float]:
    """A new share map with `amount` of world output moved to one site. 0.01 is 1% of the world.
    Each plant in `source` gives up the same part of what it makes."""
    there = sum(shares[s] for s in source)
    if not 0 <= amount <= there:
        raise ValueError(f"can't move {amount:.1%} of the world out of {there:.1%}")
    out = {s: v * (1 - amount / there) if s in source else v for s, v in shares.items()}
    out[to] += amount
    return out


def cut(
    before: np.ndarray,
    after: np.ndarray,
    weights: np.ndarray,
    worst: float = 0.01,
    draw: np.ndarray | None = None,
) -> YearlyLoss:
    """How many days a year are saved, on average and in the worst 1% of years.

    `before` and `after` are what the same quakes cost with two share maps. The errors are those of
    the difference: a twentieth of the draws is left out of both maps at once. `draw` is as in
    `yearly_loss`.
    """
    part = (np.arange(len(before)) if draw is None else np.asarray(draw)) % PARTS

    def saved(keep: np.ndarray, scale: float) -> tuple[float, float]:
        b, a, w = before[keep], after[keep], weights[keep] * scale
        return ((b - a) * w).sum(), _worst_years(b, w, worst) - _worst_years(a, w, worst)

    less = np.array([saved(part != p, PARTS / (PARTS - 1)) for p in range(PARTS)])
    mean, in_worst = saved(np.ones(len(before), bool), 1)
    mean_error, worst_error = np.sqrt((PARTS - 1) * less.var(axis=0))
    return YearlyLoss(float(mean), float(mean_error), float(in_worst), float(worst_error))


def subsidy(parts: Iterable[tuple[float, float]], wafers: float, percent: float) -> float:
    """The public money behind 1% of world output at one site.

    Each part is an amount and how much of it counts as a gift: 1 for a grant, less for a loan or
    for shares. For a tax credit it's what can claim the credit, and the credit's rate. `wafers` is
    what the money builds and `percent` is 1% of the world, both in wafers a month.
    """
    if not wafers > 0:
        raise ValueError("the money has to build something")
    return sum(amount * counts for amount, counts in parts) * percent / wafers


def how_often_first(scores: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """How often each site has the highest score. One row per view, one column per site.
    Sites that tie share the point."""
    first = scores == scores.max(axis=1, keepdims=True)
    return np.average(first / first.sum(axis=1, keepdims=True), axis=0, weights=weights)
