"""What insurance against the bad event would cost.

Two made-up contracts. We found nobody selling either, though some private quake cover for chip
suppliers exists:

- One pays its full sum if the bad event happens. Its average yearly payout, as a share of the
  sum, is the yearly chance itself. So no guess of what a chip is worth is needed.
- One pays by the day of world output lost, up to a most.

Insurers want more than the average payout, and proportionally more for rare events. How much more
comes from what investors were really paid for earthquake bonds. Those bonds cover property. None
covers chips, so this is a guide to the price and not a quote.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .odds import YEAR


@dataclass(frozen=True)
class Bonds:
    """A line through real bonds: log(yearly cost) = start + slope x log(average payout)."""

    start: float
    slope: float
    off: np.ndarray  # each bond's cost over the line's: 1.2 is 20% dearer
    rarest: float
    commonest: float

    def price(self, payout: float) -> tuple[float, float, float]:
        """The yearly cost as a share of the sum insured: like the cheapest bond, on the line, and
        like the dearest. `payout` is the average yearly payout, also as a share of the sum."""
        middle = np.exp(self.start) * payout**self.slope
        return float(middle * self.off.min()), float(middle), float(middle * self.off.max())

    def covers(self, payout: float) -> bool:
        """Was there a bond this rare and one this common? If not, the price is a stretch."""
        return self.rarest <= payout <= self.commonest


def fit_bonds(payout: np.ndarray, cost: np.ndarray) -> Bonds:
    """Fit the line. Both are a share of the sum insured each year, with one value per bond."""
    payout, cost = np.asarray(payout, float), np.asarray(cost, float)
    if (payout <= 0).any() or (cost <= 0).any() or len(np.unique(payout)) < 2:
        raise ValueError("bonds need costs above 0 and at least two different average payouts")
    slope, start = np.polyfit(np.log(payout), np.log(cost), 1)
    off = cost / np.exp(start + slope * np.log(payout))
    return Bonds(float(start), float(slope), off, float(payout.min()), float(payout.max()))


def paid_a_year(days: np.ndarray, weights: np.ndarray, most: float) -> float:
    """The average yearly payout of the contract that pays by the day, as a share of its full sum.

    `days` and `weights` are a region's `pool`. After each quake the contract pays for the days of
    world output lost, up to `most` days, and then starts afresh.
    """
    return float((np.minimum(days, most) / most * weights).sum())


def day_value(wafers_a_month: float, price: float) -> float:
    """What the world's output of one day sells for, from wafers a month and dollars a wafer."""
    return wafers_a_month * 12 / YEAR * price
