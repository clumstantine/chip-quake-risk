"""The insurance price, checked by hand. The bonds here are made up."""

import numpy as np
import pytest

from chipquake_sim.price import day_value, fit_bonds, paid_a_year


def test_bonds_on_a_curve_give_the_curve_back():
    chance = np.array([0.005, 0.01, 0.04])
    bonds = fit_bonds(chance, 0.2 * chance**0.5)  # 1% costs 2% a year, 4% costs 4%
    assert bonds.price(0.01) == pytest.approx((0.02, 0.02, 0.02))
    assert bonds.price(0.0225) == pytest.approx((0.03, 0.03, 0.03))


def test_the_range_is_the_cheapest_and_the_dearest_bond():
    # Same chance twice at each end, one bond at half and one at double the middle
    chance = np.array([0.01, 0.01, 0.04, 0.04])
    bonds = fit_bonds(chance, np.array([0.01, 0.04, 0.02, 0.08]))
    assert bonds.price(0.01) == pytest.approx((0.01, 0.02, 0.04))
    assert bonds.price(0.04) == pytest.approx((0.02, 0.04, 0.08))


def test_it_says_when_no_bond_was_that_rare():
    bonds = fit_bonds(np.array([0.01, 0.04]), np.array([0.02, 0.04]))
    assert bonds.covers(0.01) and bonds.covers(0.03)
    assert not bonds.covers(0.003) and not bonds.covers(0.05)


@pytest.mark.parametrize(
    "chance, cost", [([0.01], [0.02]), ([0.01, 0.01], [0.02, 0.03]), ([0, 0.01], [0.02, 0.03])]
)
def test_bonds_that_cannot_give_a_line_are_refused(chance, cost):
    with pytest.raises(ValueError):
        fit_bonds(np.array(chance), np.array(cost))


def test_paying_by_the_day_by_hand():
    # Once in 100 years 20 days, once in 50 years 80 days, of which 50 are paid
    days, weights = np.array([20.0, 80, 0]), np.array([0.01, 0.02, 0.5])
    assert paid_a_year(days, weights, most=50) == pytest.approx(0.01 * 20 / 50 + 0.02)
    assert paid_a_year(days, weights, most=100) == pytest.approx(0.01 * 0.2 + 0.02 * 0.8)


def test_the_value_of_a_day_by_hand():
    # 365,250 wafers a month are 4,383,000 a year, or 12,000 a day
    assert day_value(365_250, 10_000) == pytest.approx(120e6)
