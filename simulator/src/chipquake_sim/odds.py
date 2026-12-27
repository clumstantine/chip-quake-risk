"""From single quakes to yearly odds, with the errors of simulation under control.

Quakes are taken to strike at random moments, so a kind of quake with rate r happens in a year
with chance 1 - exp(-r). The bad event's rate is the sum over quakes of rate x chance that this
quake causes it. So there's no need to simulate empty years: we only draw quakes.

Most quakes do nothing to the plants. So we draw the ones that matter more often than they really
happen, and give each draw a weight that takes this back out. The weights are in events a year: a
draw with weight 0.001 stands for a quake that happens once in 1,000 years.

    score = something cheap that's higher for dangerous quakes, for example the share of output
            where strong shaking is likely
    quake, weights = choose_quakes(rate, score, 10_000, rng)       # a small first pass
    ... shaking, downtime and loss for those quakes: did the bad event happen? ...
    importance = first_pass(rate, score, quake, weights, hit)
    quake, weights = choose_quakes(rate, importance, 200_000, rng)  # new draws, not the old ones
    ... the same again ...
    rate_a_year, error = yearly_rate(hit, weights)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.fft import next_fast_len
from scipy.stats import poisson

from .loss import ROUNDING, checked_shares, site_lost
from .parts import Downtime

YEAR = 365.25
PLAIN_SHARE = 0.2  # this part of the draws ignores `importance`, in case it's wrong somewhere
FEW = 100  # below this many full-weight hits, the error is over about 10%
JUMP = 0.2  # no single hit should be able to move the answer by more than this part of it
POWERS = (0, 0.25, 0.5, 0.75, 1)  # the first pass tries score ** power for each of these
CELLS = 2**15  # how finely `yearly_loss` cuts up the size of a loss. 2**12 was 1.5% off
PARTS = 20  # `yearly_loss` leaves out one part of the draws at a time to find its error


def choose_quakes(
    rate: np.ndarray, importance: np.ndarray, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw quakes in proportion to rate x importance. Gives their numbers and their weights.

    A fifth of the draws goes by rate alone. So every quake with a rate can be drawn even if its
    importance is 0, and no weight is more than 5 times what plain drawing would give. That's what
    keeps a bad `importance` from doing harm: it can waste draws, but not hide a quake for good.
    """
    rate, importance = np.asarray(rate, float), np.asarray(importance, float)
    if not (np.isfinite(rate).all() and (rate >= 0).all() and rate.sum() > 0):
        raise ValueError("rates can't be below 0, and at least one has to be above 0")
    if importance.shape != rate.shape or not (np.isfinite(importance) & (importance >= 0)).all():
        raise ValueError("every quake needs an importance of 0 or more")
    chance = _chances(rate, importance)
    quake = rng.choice(len(rate), size=draws, p=chance)
    return quake, rate[quake] / (draws * chance[quake])


def _chances(rate: np.ndarray, importance: np.ndarray) -> np.ndarray:
    """The chance that one draw picks each quake: a fifth by rate, the rest by importance too."""
    plain = rate / rate.sum()
    wanted = rate * importance
    if wanted.sum() == 0:
        return plain
    return PLAIN_SHARE * plain + (1 - PLAIN_SHARE) * wanted / wanted.sum()


def first_pass(
    rate: np.ndarray, score: np.ndarray, quake: np.ndarray, weights: np.ndarray, size: np.ndarray
) -> np.ndarray:
    """Turn a cheap score into the importance to use for the real run, with a small trial run.

    `quake` and `weights` are the trial's draws and `size` is what came out: did the bad event
    happen (0 or 1), or how much was lost. The best importance is the root of a quake's chance of
    being bad, but a cheap score only goes up and down with that chance. So this tries the score
    raised to several powers, uses the trial to work out how big the error would be with each, and
    keeps the best. Power 0 is plain drawing, so a useless score does no harm.
    Powers above 1 are left out: the trial's few hits would favour them by luck.
    """
    squares = np.asarray(size, float) ** 2 * weights * rate[quake]
    if not squares.any():
        raise ValueError("nothing happened in the first pass: draw more, or use a better score")
    guesses = [score**power for power in POWERS]
    errors = [(squares / _chances(rate, guess)[quake]).sum() for guess in guesses]
    return guesses[int(np.argmin(errors))]


def yearly_rate(hit: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """How many times a year something happens, and the standard error of that from simulation.

    `hit` is one value per draw: 0 or 1 for a bad event, or an amount such as days lost, which
    gives the average amount a year. There are two warnings, because the error can't be trusted if
    it's worked out from too few draws: when a few hits carry most of the answer, and when one more
    hit on a quake that was thought harmless would move it a lot, even if no such hit turned up.
    """
    parts = np.asarray(hit, float) * weights
    draws, total = len(parts), parts.sum()
    if total == 0:
        # with no hit in n tries, 3 / n is the most the chance could be, with 95% confidence
        limit = 3 * np.max(weights)
        warnings.warn(f"no hits at all: the rate could still be up to {limit:.2g}", stacklevel=2)
        return 0.0, float("nan")
    worth = total**2 / (parts**2).sum()  # how many hits of equal weight would be as good
    jump = np.max(weights) / weights[parts > 0].sum()
    if worth < FEW:
        warnings.warn(f"the answer hangs on about {worth:.0f} draws: draw more", stacklevel=2)
    elif jump > JUMP:
        warnings.warn(f"one more hit could add {jump:.0%} to the answer: draw more", stacklevel=2)
    return float(total), float(parts.std(ddof=1) * np.sqrt(draws))


def yearly_chance(rate: float, error: float = 0.0) -> tuple[float, float]:
    """The chance of at least one such event in a year, and its standard error."""
    return float(-np.expm1(-rate)), float(np.exp(-rate) * error)


@dataclass(frozen=True)
class YearlyLoss:
    """In days of world output lost a year, each with its standard error from simulation."""

    mean: float
    mean_error: float
    worst: float  # the mean of the worst years
    worst_error: float


def yearly_loss(
    days: np.ndarray, weights: np.ndarray, worst: float = 0.01, draw: np.ndarray | None = None
) -> YearlyLoss:
    """The mean loss in a year, and the mean loss in the worst 1% of years.

    `days` is what each drawn quake costs. Years with no quake and with several both count. All of
    a loss counts in the year of its quake, even if the plants are still down at New Year.

    The mean needs no years at all: it's the sum of weight x days. For the worst years we need
    how the yearly total is spread, and `_worst_years` works that out without throwing more dice.
    Its error comes from leaving out a twentieth of the draws at a time and seeing how much the
    answer moves (the "jackknife"). If several rows come from one draw, for example because every
    recovery model saw the same shaking, give each row the number of its `draw`, so that they're
    left out together. Otherwise the error looks too small.
    """
    days, weights = np.asarray(days, float), np.asarray(weights, float)
    mean, mean_error = yearly_rate(days, weights)  # this also warns if there are too few draws
    parts = days * weights
    part = (np.arange(len(days)) if draw is None else np.asarray(draw)) % PARTS
    less = [
        _worst_years(days[part != p], weights[part != p] * PARTS / (PARTS - 1), worst)
        for p in range(PARTS)
    ]
    if draw is not None and mean:
        means = [parts[part != p].sum() * PARTS / (PARTS - 1) for p in range(PARTS)]
        mean_error = float(np.sqrt((PARTS - 1) * np.var(means)))
    error = float(np.sqrt((PARTS - 1) * np.var(less))) if mean else float("nan")
    return YearlyLoss(mean, mean_error, _worst_years(days, weights, worst), error)


def _worst_years(days: np.ndarray, weights: np.ndarray, worst: float) -> float:
    """The mean of the worst years, from the exact spread of the yearly total.

    The number of damaging quakes in a year is 0, 1, 2 ... with Poisson chances, and the total is
    the sum of their losses. A Fourier transform turns adding up separate losses into multiplying,
    so the sum over all numbers of quakes shrinks to exp(rate x (transform - 1)).
    """
    harm = days > 0
    if not harm.any():
        return 0.0
    days, weights = days[harm], weights[harm]
    rate, step = weights.sum(), days.max() / CELLS
    # Share each loss between the two nearest cells, so that the mean stays exactly right
    place = days / step
    below = np.minimum(place.astype(int), CELLS - 1)
    above = np.bincount(below + 1, weights * (place - below), minlength=CELLS + 1)
    one_quake = above + np.bincount(below, weights * (below + 1 - place), minlength=CELLS + 1)
    most = int(poisson.isf(1e-12, rate)) + 1  # more damaging quakes than this never fall in a year
    size = next_fast_len(most * CELLS + 1, real=True)
    chance = np.fft.irfft(np.exp(np.fft.rfft(one_quake, size) - rate), size).clip(0)
    # Fill the worst 1% from the top down
    from_the_top = np.minimum(np.cumsum(chance[::-1]), worst)
    filled = np.diff(from_the_top, prepend=0)
    return float((filled * np.arange(size)[::-1]).sum() * step / worst)


def simulate_years(
    rate: np.ndarray, years: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Plain simulation: which quakes happen in this many years, and on which day, in time order.

    No weights and no tricks. It's slow, but it checks everything else in this file.
    """
    count = rng.poisson(np.sum(rate) * years)
    quake = rng.choice(len(rate), size=count, p=rate / np.sum(rate))
    return quake, np.sort(rng.random(count) * years * YEAR)


def bad_spells(
    when: np.ndarray, downtime: Downtime, shares: np.ndarray, day: float = 30, least: float = 0.25
) -> np.ndarray:
    """Which quakes start a spell of at least `day` days with at least `least` of output lost,
    when quakes can overlap. `when` is the day of each quake, in time order.

    The rest of this file looks at one quake at a time. This checks what that leaves out. A plant
    hit twice is back when the slower of its two repairs is done. Leave out quakes that stop
    nothing, or it's slow. A bad quake during a bad spell doesn't start a new one.
    """
    shares = checked_shares(shares, downtime.full.shape[1])
    longest = downtime.full.max(initial=0)

    def lost_at(moments: np.ndarray, before: np.ndarray) -> np.ndarray:
        """Loss at each moment, from all quakes with a number below `before`."""
        lost = np.zeros((len(moments), len(shares)))
        for back in range(1, len(when) + 1):
            last = before - back
            since = moments - when[last]
            going = np.flatnonzero((last >= 0) & (since <= longest))
            if not len(going):
                break
            one = Downtime(downtime.stopped[last[going]], downtime.full[last[going]])
            lost[going] = np.maximum(lost[going], site_lost(one, since[going, None]))
        return lost @ shares

    # Loss only jumps up at a quake, so it's enough to look just before each quake and at the end
    enough = least - ROUNDING
    dip = lost_at(when, np.arange(len(when))) < enough
    before_end = np.searchsorted(when, when + day)
    dips = np.cumsum(dip)
    no_dip_since = dips[before_end - 1] == dips
    return dip & no_dip_since & (lost_at(when + day, before_end) >= enough)


@dataclass(frozen=True)
class Views:
    """An answer over all rival views, for example a yearly chance."""

    mean: float  # each view counts by its weight
    low: float  # 5% of the weight is below this
    high: float  # 5% is above this
    least: float  # the lowest view, whatever its weight
    most: float
    swings: dict[str, tuple[float, float]]  # per choice, the biggest swing first
    dice: float  # the error from simulation alone


def range_over_views(
    results: np.ndarray, weights: dict[str, np.ndarray], errors: np.ndarray
) -> Views:
    """Combine rival views, such as quake models x formulas x recovery models x share maps.

    `results` has one direction per choice, in the order of `weights`, which gives the chance that
    each option of that choice is the right one. A swing is how far the answer moves when only that
    choice is changed: its lowest and highest option, each averaged over all the other choices.

    Two kinds of doubt stay apart. The range is there because we don't know which view is right,
    and more simulation won't shrink it. `dice` is the average standard error of one view, from
    `errors`, and more draws do shrink it. It's also the most the standard error of the mean can
    be, which happens if every view used the same draws. Dice also widen the range a little, so
    there's a warning if they aren't small next to it.
    """
    parts = [np.asarray(w, float) for w in weights.values()]
    if results.shape != tuple(len(w) for w in parts) or errors.shape != results.shape:
        raise ValueError("there should be one result and one error for every mix of options")
    if any((w <= 0).any() or abs(w.sum() - 1) > 1e-6 for w in parts):
        raise ValueError("the weights of each choice have to be above 0 and add up to 1")
    chance = np.ones(())
    for w in parts:
        chance = np.multiply.outer(chance, w)

    swings = {}
    for i, (name, w) in enumerate(zip(weights, parts, strict=True)):
        others = tuple(j for j in range(len(parts)) if j != i)
        option = (results * chance).sum(axis=others) / w
        swings[name] = (float(option.min()), float(option.max()))
    swings = dict(sorted(swings.items(), key=lambda s: s[1][0] - s[1][1]))

    order = np.argsort(results, axis=None)
    ranked, below = results.ravel()[order], np.cumsum(chance.ravel()[order])
    low, high = ranked[np.searchsorted(below, [0.05 - 1e-9, 0.95 - 1e-9])]
    mean = float((results * chance).sum())
    dice = float((errors * chance).sum())
    if dice > np.sqrt(((results - mean) ** 2 * chance).sum()) / 3:
        warnings.warn("much of the range is simulation error: draw more", stacklevel=2)
    return Views(mean, float(low), float(high), float(ranked[0]), float(ranked[-1]), swings, dice)
