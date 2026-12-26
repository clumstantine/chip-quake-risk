import csv

import numpy as np
import pytest

from chipquake_sim import places

SITES = "id,name,country,lon,lat,region\na,A,X,1,2,here\nb,B,Y,3,4,there\n"
GROUND = "site,vs30_best,vs30_low,vs30_high\nb,300,200,400\na,500,450,600\n"
SHARES = """map,site,low,best,high
now,a,0.3,0.5,0.7
now,b,0,0,0
now,elsewhere,0.2,0.5,0.6
later,a,0.1,1,1
later,b,0,0,0
later,elsewhere,0,0,0.9
"""


@pytest.fixture
def small(tmp_path, monkeypatch):
    for name, text in {"sites": SITES, "ground": GROUND, "shares": SHARES}.items():
        (tmp_path / f"{name}.csv").write_text(text)
    monkeypatch.setattr(places, "DATA", tmp_path)


def test_each_site_gets_its_own_ground_even_if_the_tables_differ_in_order(small):
    a, b = places.load_sites()
    assert (a.id, a.lon, a.lat, a.region) == ("a", 1, 2, "here")
    assert (a.vs30, a.vs30_low, a.vs30_high) == (500, 450, 600)
    assert (b.id, b.vs30) == ("b", 300)


def test_the_softest_or_firmest_ground_can_be_picked(small):
    assert [s.vs30 for s in places.load_sites("low")] == [450, 200]
    assert [s.vs30 for s in places.load_sites("high")] == [600, 400]


def test_a_site_with_no_ground_is_an_error(small):
    (places.DATA / "ground.csv").write_text(GROUND.replace("\na,", "\nc,"))
    with pytest.raises(KeyError, match="a"):
        places.load_sites()


def test_shares_come_from_the_map_that_was_asked_for(small):
    assert places.load_shares("now") == {"a": 0.5, "b": 0, "elsewhere": 0.5}
    assert places.load_shares("later", "high") == {"a": 1, "b": 0, "elsewhere": 0.9}


def test_a_map_that_is_not_there_is_an_error(small):
    with pytest.raises(ValueError, match="2050.*now"):
        places.load_shares("2050")


def test_drawn_shares_add_up_to_1_and_stay_in_their_ranges(small):
    rng = np.random.default_rng(1)
    drawn = [places.draw_shares("now", rng) for _ in range(200)]
    a = np.array([d["a"] for d in drawn])
    assert all(sum(d.values()) == pytest.approx(1) for d in drawn)
    # by hand: elsewhere is at most 0.6, so a is at least 0.4 although its own low is 0.3
    assert a.min() >= 0.4 and a.max() <= 0.7
    assert a.std() > 0.03 and {d["b"] for d in drawn} == {0}


def test_the_same_seed_draws_the_same_shares(small):
    one, two = (places.draw_shares("now", np.random.default_rng(7)) for _ in range(2))
    assert one == two


def test_ranges_that_cannot_add_up_to_1_are_an_error(small):
    (places.DATA / "shares.csv").write_text("map,site,low,best,high\nnow,a,0.1,0.2,0.3\n")
    with pytest.raises(ValueError, match="add up to 1"):
        places.draw_shares("now", np.random.default_rng(1))


# From here on, the real tables.


def rows(name):
    with open(places.DATA / f"{name}.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_every_real_site_has_ground_with_a_range_and_a_source():
    sites = places.load_sites()
    assert len(sites) == 14 == len(rows("ground"))
    assert all(100 < s.vs30_low < s.vs30 < s.vs30_high < 1500 for s in sites)
    assert {r["how"] for r in rows("ground")} <= {"measured nearby", "official map", "guess"}


@pytest.mark.parametrize("name", ["end_2025", "2028", "2032"])
def test_every_real_map_covers_the_world(name):
    low, best, high = (places.load_shares(name, which) for which in ("low", "best", "high"))
    assert set(best) == {s.id for s in places.load_sites()} | {"elsewhere"}
    assert sum(best.values()) == pytest.approx(1, abs=1e-9)
    assert all(0 <= low[site] <= best[site] <= high[site] <= 1 for site in best)
    drawn = places.draw_shares(name, np.random.default_rng(0))
    assert sum(drawn.values()) == pytest.approx(1)


def test_every_real_row_has_a_short_quote_and_a_link():
    for row in rows("ground") + rows("shares"):
        assert 0 < len(row["quote"]) < 300
        assert row["source_url"].startswith("http")


def test_the_2032_map_adds_up_to_the_published_forecast_by_country():
    share = places.load_shares("2032")
    forecast = {
        0.47: ["hsinchu", "taichung", "tainan", "kaohsiung"],
        0.28: ["phoenix", "chandler", "taylor", "hillsboro", "new_albany"],
        0.09: ["hwaseong", "pyeongtaek"],
        0.06: ["leixlip"],
        0.05: ["kumamoto", "chitose"],
    }
    for total, sites in forecast.items():
        assert sum(share[site] for site in sites) == pytest.approx(total, abs=1e-9)
