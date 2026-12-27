"""The yearly odds, checked three ways: by hand, against plain simulation, and with mistakes made on
purpose to see that the checks notice."""

import warnings
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import gamma, poisson

from chipquake_sim import odds
from chipquake_sim.loss import cut_off, days_of_output_lost
from chipquake_sim.odds import (
    YEAR,
    bad_spells,
    choose_quakes,
    first_pass,
    range_over_views,
    simulate_years,
    yearly_chance,
    yearly_loss,
    yearly_rate,
)
from chipquake_sim.parts import Downtime

# ---------------------------------------------------------------- a world small enough for paper
# Two sites with 60% and 20% of the world's output. Quake A strikes once in 100 years and quake B
# once in 50. A always stops site 0 for 20 days (normal on day 60) and site 1 for 10 (normal on 20).
# B always stops site 1 for 40 days, and half the time also site 0 for 10 (normal on day 40).
#   A:           loss on day 30 = 0.6 x 30/40            = 0.45, bad.     27 days of output lost
#   B with both: loss on day 30 = 0.6 x 10/30 + 0.2      = 0.40, bad.     15 + 8 = 23 days
#   B with one:  loss on day 30 = 0.2                    = 0.20, not bad.  8 days
# Bad events a year = 0.01 + 0.02 / 2 = 0.02, so the yearly chance is 1 - exp(-0.02) = 1.980%.
# Mean loss = 0.01 x 27 + 0.01 x 23 + 0.01 x 8 = 0.58 days a year.
# Worst 1% of years: the three kinds are equally likely, 0.03 a year in all.
#   2 quakes: chance 0.03^2 / 2 x exp(-0.03) = 0.00043670. Of the 9 pairs all but B-one twice cost
#     more than 27. They add up to 54 + 2x50 + 46 + 2x35 + 2x31 = 332, so 0.00043670 x 332/9
#   3 quakes: chance 0.0000043670, 58 days on average (all 27 threes, near enough)
#   1 quake of kind A fills the rest: 0.01 - 0.00043670 x 8/9 - 0.0000043670 = 0.00960745 of years
#   (0.01610938 + 0.00025329 + 0.00960745 x 27) / 0.01 = 27.576 days
RATE = np.array([0.01, 0.02])
SHARES = np.array([0.6, 0.2])
WORST = 27.576


def hand_world(quake, rng):
    both = (quake == 0) | (rng.random(len(quake)) < 0.5)
    stopped = np.where(quake[:, None] == 0, [20.0, 10], [10.0, 40]) * np.c_[both, both | True]
    full = np.where(quake[:, None] == 0, [60.0, 20], [40.0, 40]) * np.c_[both, both | True]
    return Downtime(stopped, full)


def test_two_quakes_and_two_sites_by_hand():
    days, weights = np.array([27.0, 23, 8]), np.full(3, 0.01)
    with pytest.warns(UserWarning, match="hangs on"):  # three draws, and it says so
        assert yearly_rate(np.array([1, 1, 0]), weights)[0] == pytest.approx(0.02)
        loss = yearly_loss(days, weights)
    assert yearly_chance(0.02)[0] == pytest.approx(0.0198013, abs=1e-7)
    assert loss.mean == pytest.approx(0.58)
    assert loss.worst == pytest.approx(WORST, abs=0.01)


def test_drawing_quakes_finds_the_answers_worked_out_by_hand():
    rng = np.random.default_rng(3)
    quake, weights = choose_quakes(RATE, np.array([1.0, 3.0]), 100_000, rng)
    down = hand_world(quake, rng)
    rate, error = yearly_rate(cut_off(down, SHARES), weights)
    assert error < 0.0002 and abs(rate - 0.02) < 4 * error
    loss = yearly_loss(days_of_output_lost(down, SHARES), weights)
    assert abs(loss.mean - 0.58) < 4 * loss.mean_error
    assert abs(loss.worst - WORST) < 4 * loss.worst_error + 0.01


def test_plain_simulation_finds_them_too():
    rng = np.random.default_rng(4)
    years = 200_000
    quake, when = simulate_years(RATE, years, rng)
    assert (np.diff(when) >= 0).all() and when[-1] < years * YEAR
    assert np.bincount(quake) / years == pytest.approx(RATE, rel=0.09)
    down = hand_world(quake, rng)
    year = (when // YEAR).astype(int)
    bad_years = len(np.unique(year[cut_off(down, SHARES)])) / years
    assert bad_years == pytest.approx(0.0198013, abs=4 * np.sqrt(0.0198 / years))
    total = np.bincount(year, days_of_output_lost(down, SHARES), minlength=years)
    assert total.mean() == pytest.approx(0.58, abs=4 * total.std() / np.sqrt(years))
    assert np.sort(total)[-years // 100 :].mean() == pytest.approx(WORST, abs=0.4)


# ------------------------------------------------- a made-up world with 14 sites, 100,000 quakes


@dataclass
class World:
    """Seven places with one to four sites. Its numbers are invented, but of a sensible size."""

    rate: np.ndarray
    middle: np.ndarray  # average ln(PGA) of each quake at each site
    shares: np.ndarray

    def shake(self, quake, rng):
        shared, own = rng.standard_normal((len(quake), 1)), rng.standard_normal((len(quake), 14))
        pga = np.exp(self.middle[quake] + 0.4 * shared + 0.5 * own)
        luck = np.exp(0.8 * rng.standard_normal(pga.shape))
        stopped = np.where(pga > 0.2, 7 * (pga / 0.2) ** 2 * luck, 0)
        return Downtime(stopped, 2.5 * stopped)

    def bad(self, quake, rng):
        return cut_off(self.shake(quake, rng), self.shares)

    def score(self):
        """Cheap: how much output sits where the shaking is likely to pass 0.25 g."""
        return ndtr((self.middle - np.log(0.25)) / 0.64) @ self.shares

    def mean_days(self):
        """The mean days lost a year, without dice. The loss is a bell curve in logs, cut off at
        0.2 g, and the mean of its square has a formula. 0.41 is 0.4^2 + 0.5^2."""
        above = ndtr((self.middle + 2 * 0.41 - np.log(0.2)) / np.sqrt(0.41))
        square = np.exp(2 * self.middle + 2 * 0.41) * above / 0.2**2
        stopped = 7 * square * np.exp(0.8**2 / 2)
        return self.rate @ (stopped * (1 + 2.5) / 2 @ self.shares)


def made_up_world(n=100_000):
    rng = np.random.default_rng(2026)
    place = np.array([0, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 6, 6])
    along = np.array([0, 60, 190, 240, 0, 20, 0, 0, 0, 60, 0, 0, 50, 90.0])  # km
    shares = np.array([25, 12, 22, 6, 8, 6, 2, 2, 4, 3, 3, 3, 2, 2]) / 100
    mag = 5.5 + rng.exponential(1 / np.log(10), n).clip(max=2.5)
    where = rng.integers(0, 7, n)
    apart = np.hypot(rng.uniform(-150, 400, n)[:, None] - along, rng.uniform(5, 150, n)[:, None])
    middle = 2.0 + 1.1 * (mag[:, None] - 6) - 1.3 * np.log(np.hypot(apart, 10))
    middle[where[:, None] != place] = -12
    return World(rate=rng.gamma(2, 1, n) * 2 / (2 * n), middle=middle, shares=shares)


@pytest.fixture(scope="module")
def world():
    return made_up_world()


@pytest.fixture(scope="module")
def plain(world):
    """The bad event's rate by plain simulation of 500,000 years, and its error."""
    rng = np.random.default_rng(5)
    years, parts = 500_000, 5
    bad = 0
    for _ in range(parts):  # in parts, to save memory
        bad += world.bad(simulate_years(world.rate, years / parts, rng)[0], rng).sum()
    return bad / years, np.sqrt(bad) / years


def weighted_runs(world, runs=20, draws=60_000, weigh=None):
    """Repeat the whole weighted method, first pass included. `weigh` can put a mistake in."""
    answers, score = [], world.score()
    for seed in range(runs):
        rng = np.random.default_rng(100 + seed)
        trial = choose_quakes(world.rate, score, draws // 4, rng)
        importance = first_pass(world.rate, score, *trial, world.bad(trial[0], rng))
        quake, weights = choose_quakes(world.rate, importance, draws, rng)
        if weigh:
            weights = weigh(world.rate, importance, quake)
        answers.append(yearly_rate(world.bad(quake, rng), weights))
    return np.array(answers).T


def agrees(rates, errors, plain):
    """Is the average of the runs within 4 standard errors of plain simulation?"""
    assert np.isfinite(rates).all() and np.isfinite(errors).all()
    error = np.hypot(np.sqrt((errors**2).mean() / len(rates)), plain[1])
    return abs(rates.mean() - plain[0]) < 4 * error


def test_weighted_draws_agree_with_plain_simulation_20_times(world, plain):
    assert 0.0005 < plain[0] < 0.002  # about 0.1% a year
    rates, errors = weighted_runs(world)
    assert agrees(rates, errors, plain)
    # The stated error is right if it's the same size as the scatter between runs. With 20 runs
    # the ratio falls between 0.55 and 1.5 all but about once in 1,000 times
    assert 0.55 < rates.std(ddof=1) / errors.mean() < 1.5
    # Plain draws would need this many times more to get the same error
    assert plain[0] * world.rate.sum() / 60_000 / (errors**2).mean() > 10


def forgot_the_weights(rate, importance, quake):
    return np.full(len(quake), rate.sum() / len(quake))


def forgot_the_plain_fifth(rate, importance, quake):
    return (rate @ importance) / importance[quake] / len(quake)


def used_the_rate_twice(rate, importance, quake):
    chance = 0.2 / rate.sum() + 0.8 * importance[quake] / (rate @ importance)
    return rate[quake] / rate.mean() / chance / len(quake)


MISTAKES = [forgot_the_weights, forgot_the_plain_fifth, used_the_rate_twice]


def test_wrong_weights_do_not_agree_with_plain_simulation(world, plain):
    rates, errors = weighted_runs(world, runs=5, weigh=forgot_the_weights)
    assert not agrees(rates, errors, plain)


def test_weights_give_back_a_rate_that_is_known_exactly(world):
    """Sharper than plain simulation, which can miss a mistake of 10%: the average of the score has
    no dice in it, because it's rate x score added up over all quakes."""
    score = world.score()
    known = world.rate @ score
    quake, weights = choose_quakes(world.rate, score, 100_000, np.random.default_rng(11))
    found, error = yearly_rate(score[quake], weights)
    assert error < 0.01 * known
    assert abs(found - known) < 4 * error
    for mistake in MISTAKES:
        found, error = yearly_rate(score[quake], mistake(world.rate, score, quake))
        assert abs(found - known) > 8 * error, mistake.__name__


def test_the_worst_years_agree_with_plain_simulation(world):
    rng = np.random.default_rng(6)
    years, tries = 100_000, 4
    plain = []
    for _ in range(tries):
        quake, when = simulate_years(world.rate, years, rng)
        lost = days_of_output_lost(world.shake(quake, rng), world.shares)
        total = np.bincount((when // YEAR).astype(int), lost, minlength=years)
        plain.append([total.mean(), np.sort(total)[-years // 100 :].mean()])
    plain, error = np.mean(plain, axis=0), np.std(plain, axis=0, ddof=1) / np.sqrt(tries)
    trial = choose_quakes(world.rate, world.score(), 5_000, rng)
    lost = days_of_output_lost(world.shake(trial[0], rng), world.shares)
    importance = first_pass(world.rate, world.score(), *trial, lost)
    quake, weights = choose_quakes(world.rate, importance, 50_000, rng)
    loss = yearly_loss(days_of_output_lost(world.shake(quake, rng), world.shares), weights)
    assert abs(loss.mean - world.mean_days()) < 4 * loss.mean_error
    assert abs(loss.mean - plain[0]) < 4 * np.hypot(loss.mean_error, error[0])
    assert abs(loss.worst - plain[1]) < 4 * np.hypot(loss.worst_error, error[1])


# --------------------------------------------------------------------------------- the sampler


def test_worst_years_match_a_formula_from_outside_this_code():
    """If losses are exponential, the total after k quakes follows a gamma curve. So the chance of
    passing x is known, and so is the mean of the worst 1%."""
    rate, mean = 0.7, 5.0
    k = np.arange(1, 40)
    levels = np.linspace(0, 200, 20_001)
    above = sum(poisson.pmf(i, rate) * gamma.sf(levels, i, scale=mean) for i in k)
    edge = np.argmax(above < 0.01)
    known = levels[edge] + above[edge:].sum() * (levels[1] - levels[0]) / 0.01
    draws = 20_000
    losses = -mean * np.log1p(-(np.arange(draws) + 0.5) / draws)  # evenly spread, no dice
    found = yearly_loss(losses, np.full(draws, rate / draws))
    assert found.mean == pytest.approx(rate * mean, rel=1e-3)
    assert found.worst == pytest.approx(known, rel=1e-3)


def test_the_stated_error_of_the_worst_years_is_the_real_scatter(monkeypatch):
    monkeypatch.setattr(odds, "CELLS", 2048)  # rough but fast
    rng = np.random.default_rng(12)
    runs = [yearly_loss(rng.exponential(5, 2000), np.full(2000, 0.7 / 2000)) for _ in range(40)]
    scatter = np.std([r.worst for r in runs], ddof=1)
    # With 40 runs the ratio falls between 0.65 and 1.4 all but about once in 1,000 times
    assert 0.65 < scatter / np.mean([r.worst_error for r in runs]) < 1.4


def test_one_colossal_loss_does_not_blur_the_others():
    """The losses are put on a grid. Its cells used to be so wide, because of one huge loss, that
    the worst years came out 3% too high in the made-up world."""
    days, weights = np.array([27.0, 23, 8, 20_000]), np.array([0.01, 0.01, 0.01, 1e-9])
    with pytest.warns(UserWarning, match="hangs on"):
        loss = yearly_loss(days, weights)
    assert loss.worst == pytest.approx(WORST + 1e-9 * 20_000 / 0.01, abs=0.02)


def test_an_importance_of_zero_cannot_hide_a_quake():
    rate = np.array([0.5, 0.5, 0.0])
    rng = np.random.default_rng(7)
    quake, weights = choose_quakes(rate, np.array([1.0, 0, 1]), 50_000, rng)
    assert set(quake) == {0, 1}  # quake 1 is drawn, and quake 2 never happens
    assert weights.max() <= 5 * rate.sum() / 50_000 * (1 + 1e-9)
    found, error = yearly_rate(quake == 1, weights)
    assert abs(found - 0.5) < 4 * error


def test_it_warns_when_a_few_draws_carry_the_answer():
    weights = np.ones(1000) / 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yearly_rate(np.ones(1000), weights)  # all alike: nothing to warn about
    weights[0] = 1
    with pytest.warns(UserWarning, match="hangs on about 4 draws"):  # 1.999^2 / 1.000999
        yearly_rate(np.ones(1000), weights)


def test_it_warns_about_a_hit_that_did_not_turn_up():
    """1,000 good hits, but one draw of a quake thought harmless would count as much as 500."""
    weights = np.append(np.full(1000, 0.001), 0.5)
    with pytest.warns(UserWarning, match="one more hit could add 50%"):
        yearly_rate(np.append(np.ones(1000), 0), weights)


def test_no_hits_is_not_the_same_as_no_risk():
    with pytest.warns(UserWarning, match="could still be up to 0.003"):
        rate, error = yearly_rate(np.zeros(1000), np.full(1000, 0.001))
    assert rate == 0 and np.isnan(error)
    with pytest.warns(UserWarning, match="no hits"):
        assert np.isnan(yearly_loss(np.zeros(1000), np.full(1000, 0.001)).worst_error)


@pytest.mark.parametrize(
    "rate, importance", [([1, -1], [1, 1]), ([0, 0], [1, 1]), ([1, 1], [1, np.nan]), ([1, 1], [1])]
)
def test_impossible_rates_and_importances_are_refused(rate, importance):
    with pytest.raises(ValueError):
        choose_quakes(np.array(rate), np.array(importance), 10, np.random.default_rng(0))


def test_the_first_pass_picks_the_best_power_and_drops_a_useless_score():
    rng = np.random.default_rng(10)
    score = rng.random(5000) ** 4
    rate = 0.001 / (score + 0.001)  # dangerous quakes are rare

    def pick(chance):
        quake, weights = choose_quakes(rate, score, 200_000, rng)
        return first_pass(rate, score, quake, weights, rng.random(200_000) < chance[quake])

    assert (pick(score) == score**0.5).all()  # the best importance is the root of the chance
    assert (pick(score**2) == score).all()
    assert (pick(np.full(5000, 0.3)) == 1).all()  # the score says nothing, so draw plainly
    with pytest.raises(ValueError, match="nothing happened"):
        pick(np.zeros(5000))


# ------------------------------------------------------------------- two quakes close together


def test_two_small_quakes_close_together_can_make_a_big_one():
    """Two sites with 20% each. One quake stops each for 40 days. Alone neither is bad."""
    one_each = Downtime(np.array([[40.0, 0], [0, 40]]), np.array([[40.0, 0], [0, 40]]))
    shares = np.array([0.2, 0.2])
    assert not cut_off(one_each, shares).any()
    # 5 days apart: both sites are down for 35 days. 15 days apart: for 25 days
    assert list(bad_spells(np.array([100.0, 105]), one_each, shares)) == [False, True]
    assert not bad_spells(np.array([100.0, 115]), one_each, shares).any()


def test_a_second_quake_can_stretch_a_spell_but_not_count_it_twice():
    stop = Downtime(np.array([[20.0], [20]]), np.array([[20.0], [20]]))
    shares = np.array([0.5])
    assert not cut_off(stop, shares).any()
    assert list(bad_spells(np.array([0.0, 15]), stop, shares)) == [True, False]  # down for 35 days
    assert not bad_spells(np.array([0.0, 21]), stop, shares).any()  # a day of rest in between
    long = Downtime(np.array([[50.0], [50]]), np.array([[50.0], [50]]))
    assert cut_off(long, shares).all()  # two bad quakes, but it's one long spell
    assert list(bad_spells(np.array([0.0, 15]), long, shares)) == [True, False]


def test_without_overlap_the_spells_are_the_bad_quakes(world):
    rng = np.random.default_rng(8)
    quake = rng.choice(len(world.rate), size=20_000, p=world.rate / world.rate.sum())
    down = world.shake(quake, rng)
    far_apart = np.arange(len(quake)) * 1e5
    assert (bad_spells(far_apart, down, world.shares) == cut_off(down, world.shares)).all()


# ----------------------------------------------------------------------------------- rival views


def test_views_by_hand():
    # rows: two quake models (75% and 25%), columns: two recovery models (half each)
    results = np.array([[1.0, 3], [2, 9]]) / 1000
    chances = {"quakes": [0.75, 0.25], "recovery": [0.5, 0.5]}
    views = range_over_views(results, chances, errors=np.full((2, 2), 0.0001))
    assert views.mean == pytest.approx(0.75 * 0.002 + 0.25 * 0.0055)
    assert (views.least, views.most) == pytest.approx((0.001, 0.009))
    assert (views.low, views.high) == pytest.approx((0.001, 0.009))
    assert views.swings["quakes"] == pytest.approx((0.002, 0.0055))
    assert views.swings["recovery"] == pytest.approx((0.00125, 0.0045))
    assert list(views.swings) == ["quakes", "recovery"]  # the biggest swing comes first
    assert views.dice == pytest.approx(0.0001)


def test_the_range_leaves_out_5_percent_at_each_end():
    results = np.arange(1, 101.0)[::-1]  # 100 views, 1 to 100, in the wrong order
    views = range_over_views(results, {"model": np.full(100, 0.01)}, errors=np.zeros(100))
    assert (views.low, views.high, views.least, views.most) == (5, 95, 1, 100)


def test_dice_are_not_mistaken_for_rival_views():
    """Four models that all say 0.001. Only the dice make them differ, and it says so."""
    errors = np.full(4, 0.0002)
    results = 0.001 + errors * np.random.default_rng(9).standard_normal(4)
    with pytest.warns(UserWarning, match="simulation"):
        range_over_views(results, {"model": np.full(4, 0.25)}, errors)


def test_views_need_weights_that_fit():
    zeros = np.zeros((2, 2))
    with pytest.raises(ValueError):
        range_over_views(zeros, {"quakes": [0.5, 0.5], "recovery": [1.0]}, zeros)
    with pytest.raises(ValueError):
        range_over_views(zeros, {"quakes": [0.5, 0.4], "recovery": [0.5, 0.5]}, zeros)


def test_draws_that_were_used_twice_do_not_make_the_error_look_smaller():
    # four recovery models that share the same draws know no more than one of them
    rng = np.random.default_rng(3)
    days, weights = rng.exponential(5, 4000), np.full(4000, 0.7 / 4000)
    once = yearly_loss(days, weights, draw=np.arange(4000))
    again = yearly_loss(np.tile(days, 4), np.tile(weights / 4, 4), draw=np.tile(np.arange(4000), 4))
    assert again.mean == pytest.approx(once.mean)
    assert again.mean_error == pytest.approx(once.mean_error)
    assert again.worst_error == pytest.approx(once.worst_error, rel=0.01)
