import math

import pytest

from chipquake_sim.cases import load_cases


@pytest.fixture(scope="module")
def cases():
    return load_cases().set_index(["event", "plant"])


def test_a_plant_that_stopped_carries_its_days(cases):
    one = cases.loc[("1995 Kobe earthquake", "Mitsubishi Electric Kita-Itami")]
    assert one.stopped and (one.full_low, one.full_high) == (53, 108)
    assert one.pga == 0.706


def test_a_plant_that_kept_running_lost_no_days(cases):
    kept = cases[~cases.stopped]
    assert len(kept) > 50 and kept.country.notna().all()
    assert (kept[["stop_low", "stop_high", "full_low", "full_high"]] == 0).all().all()


def test_not_knowing_the_full_date_leaves_only_a_lower_limit(cases):
    # stopped for 2 to 7 days, and nobody said when output was back to normal
    row = cases.loc[("1995 Kobe earthquake", "KTI Nishiwaki")]
    assert (row.stop_low, row.stop_high, row.full_low, row.full_high) == (2, 7, 2, math.inf)


def test_every_range_makes_sense(cases):
    assert (cases.stop_low <= cases.stop_high).all()
    assert (cases.full_low <= cases.full_high).all()
    assert (cases.full_high >= cases.stop_low).all()
    assert ((cases.pga_low <= cases.pga) & (cases.pga <= cases.pga_high)).all()


def test_parts_of_a_bigger_record_and_power_cuts_are_left_out(cases):
    assert not cases.index.duplicated().any()
    assert not cases.record.str.contains("renesas_ome").any()


def test_plants_that_stopped_on_14_april_2016_show_that_quakes_shaking(cases):
    first = cases[cases.start == "2016-04-14"]
    assert len(first) == 3 and (first.pga < first.pga_biggest).all()


def test_a_plant_held_back_only_by_power_rationing_is_left_out(cases):
    assert ("2011 Tohoku earthquake", "Renesas Tsuruoka") not in cases.index


def test_ninety_percent_on_a_day_means_full_output_came_no_earlier(cases):
    assert cases.loc[("1995 Kobe earthquake", "NEC Otsu")].full_low == 1


def test_limits_that_follow_from_a_record_are_used(cases):
    noto = cases.loc[("2024 Noto earthquake", "Sanken Noto")]
    assert (noto.full_low, noto.full_high) == (70, math.inf)
    naka = cases.loc[("2011 Tohoku earthquake", "Renesas Naka")]
    assert (naka.stop_low, naka.full_low, naka.full_high) == (82, 174, math.inf)
