"""Downtime -> share of world output lost, checked against answers worked out by hand."""

import numpy as np
import pytest

from chipquake_sim.loss import cut_off, days_of_output_lost, lost_on_day, world_loss
from chipquake_sim.parts import Downtime

SHARES = np.array([0.6, 0.2])  # the other 20% of the world is somewhere no quake here reaches
# row 0: site 0 climbs from day 20 to day 60, site 1 from day 10 to day 20
# row 1: site 0 climbs from day 10 to day 40, site 1 jumps back on day 40
# row 2: nothing happened
HAND = Downtime(
    stopped=np.array([[20.0, 10], [10, 40], [0, 0]]), full=np.array([[60.0, 20], [40, 40], [0, 0]])
)


def random_downtime(rng, m=400, s=5):
    stopped = rng.exponential(25, (m, s)) * (rng.random((m, s)) < 0.7)
    full = stopped * (1 + rng.exponential(1, (m, s)) * (rng.random((m, s)) < 0.8))
    return Downtime(stopped, full)


def test_loss_on_a_day_by_hand():
    # row 0, day 30: site 0 has 30 of its 40 climbing days left, so 0.6 x 3/4. Site 1 is back
    # row 1, day 30: 0.6 x 10/30, and all of site 1
    assert lost_on_day(HAND, SHARES, 30) == pytest.approx([0.45, 0.4, 0])
    assert lost_on_day(HAND, SHARES, 0) == pytest.approx([0.8, 0.8, 0])
    assert lost_on_day(HAND, SHARES, 60) == pytest.approx([0, 0, 0])


def test_a_plant_stopped_for_exactly_30_days_counts_as_30_days():
    jump = Downtime(np.array([[30.0, 0]]), np.array([[30.0, 0]]))
    assert lost_on_day(jump, SHARES, 30) == pytest.approx([0.6])
    assert lost_on_day(jump, SHARES, 30.001) == pytest.approx([0])


def test_days_lost_by_hand_and_by_adding_up_the_curve():
    # row 0: 0.6 x (20 + 40/2) + 0.2 x (10 + 10/2) = 27. Row 1: 0.6 x 25 + 0.2 x 40 = 23
    assert days_of_output_lost(HAND, SHARES) == pytest.approx([27, 23, 0])
    down = random_downtime(np.random.default_rng(1))
    share = np.full(5, 0.15)
    step = 0.05
    middles = np.arange(step / 2, down.full.max(), step)
    added_up = sum(lost_on_day(down, share, d) for d in middles) * step
    assert days_of_output_lost(down, share) == pytest.approx(added_up, abs=0.02)


def test_only_day_30_has_to_be_looked_at():
    """The long way: walk along the whole curve and time how long at least 25% is lost."""
    down = random_downtime(np.random.default_rng(2), m=3000)
    share = np.array([0.3, 0.1, 0.1, 0.05, 0.2])
    days = np.arange(0, 60.01, 0.25)
    curve = world_loss(down, share, days)
    assert curve.shape == (3000, len(days))
    assert (np.diff(curve, axis=1) <= 1e-12).all()  # it never rises, so there's only one spell
    in_the_spell = np.minimum.accumulate(curve >= 0.25, axis=1)
    lasts = np.where(in_the_spell[:, 0], days[in_the_spell.sum(axis=1) - 1], -1)
    short_cut = cut_off(down, share, day=30, least=0.25)
    assert 300 < short_cut.sum() < 2700  # both answers happen often, so this is a real test
    assert (short_cut == (lasts >= 30)).all()


def test_exactly_a_quarter_is_enough_whatever_the_rounding():
    ten_sites = Downtime(np.full((1, 10), 31.0), np.full((1, 10), 31.0))
    share = np.full(10, 0.025)
    assert cut_off(ten_sites, share * (1 - 1e-13)).all()
    assert not cut_off(ten_sites, share * 0.999).any()


def test_several_share_maps_at_once():
    maps = np.array([[0.6, 0.1], [0.2, 0.7]])  # sites down the side, maps across
    both = lost_on_day(HAND, maps, 30)
    assert both.shape == (3, 2)
    assert both[:, 1] == pytest.approx(lost_on_day(HAND, maps[:, 1], 30))
    assert days_of_output_lost(HAND, maps)[:, 0] == pytest.approx([24 + 3, 15 + 8, 0])


@pytest.mark.parametrize("wrong", [[0.6], [0.8, 0.3], [0.5, -0.1], [0.5, np.nan]])
def test_impossible_shares_are_refused(wrong):
    with pytest.raises(ValueError):
        lost_on_day(HAND, np.array(wrong), 30)
