"""Where to build, checked by hand and on made-up quakes."""

import numpy as np
import pytest

from chipquake_sim import odds
from chipquake_sim.build import cut, how_often_first, move, subsidy
from chipquake_sim.odds import yearly_loss


def test_moving_output_takes_it_from_each_plant_by_its_size():
    before = {"a": 0.3, "b": 0.1, "far": 0.2, "elsewhere": 0.4}
    after = move(before, ["a", "b"], "far", 0.04)
    assert after == pytest.approx({"a": 0.27, "b": 0.09, "far": 0.24, "elsewhere": 0.4})
    assert before["a"] == 0.3
    with pytest.raises(ValueError):
        move(before, ["a", "b"], "far", 0.5)


def test_the_cut_by_hand():
    # One quake a century that costs 40 days, then 30. Far less than 1% of years have two
    days, weights = np.full(2000, 40.0), np.full(2000, 0.01 / 2000)
    saved = cut(days, days * 0.75, weights)
    assert saved.mean == pytest.approx(0.1)
    whole = yearly_loss(days, weights)
    assert saved.worst == pytest.approx(whole.worst / 4, rel=1e-3)
    assert saved.mean_error == pytest.approx(0, abs=1e-9)


def test_the_error_of_a_small_cut_is_far_smaller_than_that_of_the_total():
    rng = np.random.default_rng(1)
    days, weights = rng.exponential(30, 4000), np.full(4000, 0.05 / 4000)
    saved, whole = cut(days, days * 0.99, weights), yearly_loss(days, weights)
    assert saved.worst == pytest.approx(whole.worst / 100, rel=0.01)
    assert saved.worst_error < whole.worst_error / 50


def test_the_error_of_the_cut_is_right(monkeypatch):
    """Do the whole thing 200 times and see how much the cut really jumps about."""
    monkeypatch.setattr(odds, "CELLS", 2**10)  # coarser, so that it takes seconds
    rng = np.random.default_rng(2)
    tries = []
    for _ in range(200):
        days = rng.exponential(30, 1000)
        tries.append(cut(days, days * rng.uniform(0.8, 1, 1000), np.full(1000, 0.05 / 1000)))
    for part in ("mean", "worst"):
        real = np.std([getattr(t, part) for t in tries])
        said = np.mean([getattr(t, part + "_error") for t in tries])
        assert said == pytest.approx(real, rel=0.25)


def test_rows_of_one_draw_are_left_out_together():
    rng = np.random.default_rng(3)
    days, weights = rng.exponential(30, 1000), np.full(1000, 0.05 / 1000)
    after = days * rng.uniform(0.8, 1, 1000)
    one = cut(days, after, weights)
    twice = [np.tile(x, 2) for x in (days, after, weights / 2)]
    assert cut(*twice, draw=np.tile(np.arange(1000), 2)).worst_error == pytest.approx(
        one.worst_error
    )


def test_subsidy_by_hand():
    # 6 billion in full, half of 2 billion in shares, and 30% back on 20 billion: 13 billion
    # for 26,000 wafers a month. So 1% of the world, 10,000 wafers, costs 5 billion
    parts = [(6e9, 1), (2e9, 0.5), (20e9, 0.3)]
    assert subsidy(parts, wafers=26_000, percent=10_000) == pytest.approx(5e9)
    with pytest.raises(ValueError):
        subsidy(parts, wafers=0, percent=10_000)


def test_how_often_each_site_comes_first():
    scores = np.array([[1, 2, 0], [3, 2, 0], [1, 2, 0], [5, 5, 0]])
    assert how_often_first(scores) == pytest.approx([0.375, 0.625, 0])  # a tie is shared
    assert how_often_first(scores, np.array([0.1, 0.7, 0.1, 0.1])) == pytest.approx([0.75, 0.25, 0])
