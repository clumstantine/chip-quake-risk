"""Checks the ShakeMap reader on a tiny made-up map, with answers worked out by hand."""

import math

import pytest

from chipquake_sim.past_shaking import read_grid, shaking_at, value_at

# Three columns (120.0, 120.1, 120.2 E) by two rows. The first row of numbers is the NORTH one.
MAP = """<?xml version="1.0" encoding="UTF-8"?>
<shakemap_grid xmlns="http://earthquake.usgs.gov/eqcenter/shakemap" event_id="made-up">
<grid_specification lon_min="120.0" lat_min="23.0" lon_max="120.2" lat_max="23.1" nlon="3"
 nlat="2" nominal_lon_spacing="0.1" nominal_lat_spacing="0.1"/>
<grid_field index="1" name="LON" units="dd" />
<grid_field index="2" name="LAT" units="dd" />
{fields}
<grid_data>
{rows}
</grid_data>
</shakemap_grid>
"""


def make_map(tmp_path, name, fields, columns):
    """Write a map file. `columns` holds the six values of each field, north row first."""
    header = "\n".join(
        f'<grid_field index="{i}" name="{field}" units="{units}" />'
        for i, (field, units) in enumerate(fields, start=3)
    )
    places = [(lon, lat) for lat in (23.1, 23.0) for lon in (120.0, 120.1, 120.2)]
    rows = "\n".join(
        " ".join(map(str, place + values))
        for place, values in zip(places, zip(*columns, strict=True), strict=True)
    )
    path = tmp_path / name
    path.write_text(MAP.format(fields=header, rows=rows))
    return read_grid(path)


@pytest.fixture
def pga(tmp_path):
    """PGA is the second field here on purpose: maps differ in the order of their fields."""
    fields = [("MMI", "intensity"), ("PGA", "%g")]
    return make_map(tmp_path, "grid.xml", fields, [(5, 5, 6, 6, 7, 7), (10, 20, 30, 40, 50, 60)])


@pytest.fixture
def spread(tmp_path):
    return make_map(tmp_path, "uncertainty.xml", [("STDPGA", "ln(g)")], [(0.5,) * 6])


def test_grid_points_keep_their_own_value_and_north_is_up(pga):
    assert value_at(pga, "PGA", 120.0, 23.1) == pytest.approx(10)
    assert value_at(pga, "PGA", 120.2, 23.0) == pytest.approx(60)
    assert value_at(pga, "MMI", 120.1, 23.0) == pytest.approx(7)


def test_between_points_it_is_the_weighted_average(pga):
    # A quarter of the way east and halfway down:
    # north 10 + 10/4 = 12.5, south 40 + 10/4 = 42.5, and the average of those is 27.5.
    assert value_at(pga, "PGA", 120.025, 23.05) == pytest.approx(27.5)


def test_shaking_is_in_g_with_one_standard_deviation_each_way(pga, spread):
    mid, low, high = shaking_at(pga, spread, 120.0, 23.0)
    assert mid == pytest.approx(0.40)
    assert low == pytest.approx(0.40 * math.exp(-0.5))  # 0.2426
    assert high == pytest.approx(0.40 * math.exp(0.5))  # 0.6595


def test_a_place_off_the_map_gives_nothing(pga, spread):
    assert value_at(pga, "PGA", 119.99, 23.05) is None
    assert shaking_at(pga, spread, 120.1, 23.2) is None


def test_older_maps_spell_the_units_another_way_and_hold_both_in_one_file(tmp_path):
    # An sd of ln(PGA) is the same number whatever unit PGA is in.
    fields = [("PGA", "pctg"), ("STDPGA", "ln(pctg)")]
    old = make_map(tmp_path, "old.xml", fields, [(20,) * 6, (0.5,) * 6])
    mid, low, high = shaking_at(old, old, 120.1, 23.05)
    assert (mid, low, high) == pytest.approx((0.2, 0.2 * math.exp(-0.5), 0.2 * math.exp(0.5)))


def test_other_units_are_refused(tmp_path, spread):
    wrong = make_map(tmp_path, "cm.xml", [("PGA", "cm/s2")], [(1,) * 6])
    with pytest.raises(ValueError, match="cm/s2"):
        shaking_at(wrong, spread, 120.1, 23.05)


def test_a_cut_off_file_is_refused(tmp_path):
    path = tmp_path / "short.xml"
    field = '<grid_field index="3" name="PGA" units="%g" />'
    path.write_text(MAP.format(fields=field, rows="120.0 23.1 10"))
    with pytest.raises(ValueError, match="1 rows"):
        read_grid(path)
