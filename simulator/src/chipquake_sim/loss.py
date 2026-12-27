"""From how long each site is down to how much of the world's output is lost.

`shares` is each site's share of world output, in the same order as the columns of the downtime.
It may add up to less than 1, because some of the world's plants aren't in the list. To try
several rival share maps at once, give one column per map: the answers get one column per map too.
"""

from __future__ import annotations

import numpy as np

from .parts import Downtime

ROUNDING = 1e-9  # ten sites of 2.5% count as 25%, even if the computer adds up to a hair less


def lost_on_day(downtime: Downtime, shares: np.ndarray, day: float) -> np.ndarray:
    """The share of world output that is lost on one day after each quake, from 0 to 1."""
    return site_lost(downtime, day) @ checked_shares(shares, downtime.full.shape[1])


def site_lost(downtime: Downtime, day: float | np.ndarray) -> np.ndarray:
    """The share of each site's own output that is lost on one day after each quake.

    A site that jumps from nothing to normal on day 30 still counts as stopped on day 30. That way
    a stop of exactly 30 days counts as 30 days.
    """
    stopped, full = downtime.stopped, downtime.full
    climb = np.where(full > stopped, full - stopped, 1)  # the 1 only avoids dividing by 0
    return np.where(day <= stopped, full > 0, np.clip((full - day) / climb, 0, 1))


def world_loss(downtime: Downtime, shares: np.ndarray, days: np.ndarray) -> np.ndarray:
    """The whole curve: the share of world output lost, with one row per quake and one column per
    day (and then one per share map, if there are several)."""
    return np.stack([lost_on_day(downtime, shares, day) for day in days], axis=1)


def cut_off(
    downtime: Downtime, shares: np.ndarray, day: float = 30, least: float = 0.25
) -> np.ndarray:
    """Is at least `least` of world output lost for at least `day` days? The project's bad event.

    After a quake every site only gets better, so the loss never rises again. If it's still big
    enough on day 30, it was big enough on every day before. So one look at day 30 is enough.
    """
    return lost_on_day(downtime, shares, day) >= least - ROUNDING


def days_of_output_lost(downtime: Downtime, shares: np.ndarray) -> np.ndarray:
    """The total loss, in days of the whole world's output: the area under the curve.

    For one site that's the stopped days plus half of the climbing days: (stopped + full) / 2.
    """
    return (downtime.stopped + downtime.full) / 2 @ checked_shares(shares, downtime.full.shape[1])


def checked_shares(shares: np.ndarray, sites: int) -> np.ndarray:
    shares = np.asarray(shares, dtype=float)
    if len(shares) != sites:
        raise ValueError(f"there are {sites} sites but {len(shares)} shares")
    if not ((shares >= 0).all() and (shares.sum(axis=0) <= 1 + 1e-6).all()):
        raise ValueError("shares can't be below 0 or add up to more than the world")
    return shares
