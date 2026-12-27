import json

import numpy as np
import pandas as pd
import pytest

from chipquake_sim import recovery as R

KNOWN = {"level": np.log(30), "slope": 1.0, "ln_own": np.log(0.6), "ln_shared": np.log(0.8)}
KNOWN |= {"part": 0.0, "ln_part_spread": 0.0, "small": 0.0, "back": 0.0, "taiwan": 0.0}
PLAIN = R.Fitted("plain", 1.0, {name: np.array([value]) for name, value in KNOWN.items()})


@pytest.fixture(scope="module")
def models():
    return R.load_models()


@pytest.fixture(scope="module")
def rows():
    return R.fit_rows()


def test_the_chance_matches_an_answer_worked_out_by_hand():
    # the middle is 30 days at 0.2 g and 60 at 0.4 g, with a total spread of 1 in ln(days)
    assert PLAIN.chance_full_after(0.2, 30) == pytest.approx(0.5)
    assert PLAIN.chance_full_after(0.4, 30) == pytest.approx(0.7559, abs=1e-3)  # Phi(ln 2)
    assert PLAIN.chance_full_after(5.0, 30) == PLAIN.chance_full_after(R.TOP, 30)


def test_oyo_matches_the_medians_in_its_own_column(models):
    oyo = models[-1]
    exact = R.Oyo("exact", 1.0, oyo.numbers | {"pga_spread": 0.0})
    pga = 10 ** ((np.array([5.75, 6.25, 4.9]) - 0.59) / 1.89) / 980.665
    # OYO's column gives 73 and 123 days, rounded
    assert exact.chance_full_after(pga[0], 73.4) == pytest.approx(0.5, abs=0.01)
    assert exact.chance_full_after(pga[1], 124) == pytest.approx(0.5, abs=0.01)
    assert exact.chance_full_after(pga[2], 1) == 0  # below 5.0 nothing stops


def test_weights_add_up_and_harder_shaking_is_never_better(models):
    assert sum(m.weight for m in models) == pytest.approx(1)
    pga = np.array([0.02, 0.1, 0.2, 0.4, 0.8])
    for m in models:
        chance = m.chance_full_after(pga, 30)
        assert (np.diff(chance) > 0).all() and chance[0] < 0.01
        assert (m.chance_full_after(pga, 60) <= chance).all()
        assert (m.chance_full_after(pga, R.LONGEST) == 0).all()


def test_draws_agree_with_the_chances(models):
    pga = np.tile([0.1, 0.3, 0.6], (40_000, 1))
    for m in [*models, PLAIN]:
        down = m.draw(pga, np.random.default_rng(1))
        assert down.full.max() <= R.LONGEST
        for day in (5, 30, 90):
            seen = (down.full > day).mean(axis=0)
            assert seen == pytest.approx(m.chance_full_after(pga[0], day), abs=0.015)


def test_plants_in_one_quake_share_the_right_part_of_their_luck():
    full = PLAIN.draw(np.full((40_000, 2), 0.2), np.random.default_rng(2)).full
    days = np.log(full[(full > 0).all(axis=1) & (full < R.LONGEST).all(axis=1)])
    assert np.corrcoef(days.T)[0, 1] == pytest.approx(0.64, abs=0.03)  # 0.8^2 / (0.8^2 + 0.6^2)


def test_taiwan_can_be_given_per_site(models):
    own = next(m for m in models if "Taiwan" in m.name)
    mixed = own.chance_full_after(np.array([0.3, 0.3]), 30, taiwan=np.array([True, False]))
    assert mixed[0] == pytest.approx(own.chance_full_after(0.3, 30, True))
    assert mixed[1] == pytest.approx(own.chance_full_after(0.3, 30, False))
    assert mixed[0] != pytest.approx(mixed[1])


def made_up(quakes: int, seed: int) -> pd.DataFrame:
    """Six plants in each quake, from KNOWN, with map error, rounding, gaps and silence."""
    rng = np.random.default_rng(seed)
    n = quakes * 6
    rows = pd.DataFrame({"event": np.repeat(np.arange(quakes), 6)})
    rows["pga"], rows["pga_spread"] = np.exp(rng.uniform(np.log(0.05), np.log(0.8), n)), 0.4
    real = np.log(rows.pga / R.MIDDLE) + 0.4 * rng.standard_normal(n)
    luck = 0.8 * rng.standard_normal(quakes)[rows.event] + 0.6 * rng.standard_normal(n)
    full = np.exp(KNOWN["level"] - 1.5 + real + luck)
    stop = full / (1 + np.exp(rng.standard_normal(n)))
    known = rng.random(n) < 0.6
    rows["stop_low"], rows["stop_high"] = np.maximum(stop - 0.5, 0), stop + 0.5
    rows["full_low"] = np.where(known, np.maximum(full - 0.5, 0), rows.stop_low)
    rows["full_high"] = np.where(known, full + 0.5, np.inf)
    silent = rng.random(n) > full / (full + 4)
    rows["status"] = np.where(silent, "unmentioned", "reported")
    rows.loc[silent, ["stop_low", "full_low"]] = 0.0
    rows.loc[silent, ["stop_high", "full_high"]] = np.inf
    return rows


def test_the_fit_finds_known_numbers_again_and_silence_matters():
    cases = made_up(60, seed=3)
    chance = R.Likelihood(cases, ())
    found = chance.named(R.best(chance))
    assert found["level"] == pytest.approx(KNOWN["level"] - 1.5, abs=0.35)
    assert found["slope"] == pytest.approx(1, abs=0.25)
    assert np.exp(found["ln_own"]) == pytest.approx(0.6, abs=0.2)
    assert np.exp(found["ln_shared"]) == pytest.approx(0.8, abs=0.25)
    # leaving out the plants nobody mentioned makes plants look slower to recover
    reported = R.Likelihood(cases, (), "leave out")
    assert reported.named(R.best(reported))["level"] > found["level"] + 0.1


def test_the_likelihood_matches_plain_simulation():
    two = {"event": ["a", "a"], "pga": [0.2, 0.4], "pga_spread": 0.3, "status": "reported"}
    two |= {"stop_low": [0.0, 10], "stop_high": [15.0, 40], "full_low": [10.0, 30]}
    chance = R.Likelihood(pd.DataFrame(two | {"full_high": [30.0, np.inf]}), (), "leave out")
    rng, n = np.random.default_rng(4), 400_000
    shaking = np.log([1, 2]) + 0.3 * rng.standard_normal((n, 2))
    luck = 0.8 * rng.standard_normal((n, 1)) + 0.6 * rng.standard_normal((n, 2))
    full = np.exp(KNOWN["level"] + shaking + luck)
    stop = full / (1 + np.exp(-rng.standard_normal((n, 2))))
    first = (full[:, 0] > 10) & (full[:, 0] < 30) & (stop[:, 0] < 15)
    second = (full[:, 1] > 30) & (stop[:, 1] > 10) & (stop[:, 1] < 40)
    answer = np.exp(chance.by_event([KNOWN[name] for name in chance.names]))[0]
    assert answer == pytest.approx((first & second).mean(), rel=0.03)


def test_the_cases_keep_the_plants_that_nobody_mentioned(rows):
    silent = rows[rows.status == "unmentioned"]
    assert len(silent) > 50 and np.isinf(silent.full_high).all()
    assert (rows.pga >= R.WEAKEST).all() and (rows.full_low < rows.full_high).all()
    assert not rows.duplicated(["event", "plant"]).any()
    sony = rows[(rows.event == "2016 Kumamoto earthquake") & (rows.plant == "Sony Kumamoto")]
    assert sony.pga.item() == 0.601  # the harder quake of 16 April, not the first one


def test_fitting_again_gives_the_numbers_in_the_file(rows):
    name = "big front-end plants only"
    kept = json.loads(R.FILE.read_text(encoding="utf8"))["fits"][name]
    numbers, worth = R.fit(R.Likelihood(R.fit_rows_for(name, rows), R.FITS[name][2]))
    assert worth > 400
    for what, values in kept["numbers"].items():
        assert np.mean(numbers[what]) == pytest.approx(np.mean(values), abs=0.15)


def test_shaking_weaker_than_any_case_in_the_fit_stops_nothing():
    for model in R.load_models():
        down = model.draw(np.full((2000, 1), 0.02), np.random.default_rng(0))
        assert (down.full == 0).all()
        assert model.chance_full_after(np.array([0.02]), 1) == 0
