from dataclasses import dataclass

import numpy as np
import pytest
from test_parts import quakes

from chipquake_sim.odds import choose_quakes
from chipquake_sim.parts import ANY_BRANCH, Downtime, Site
from chipquake_sim.recovery import load_models
from chipquake_sim.run import add_regions, run_region, split
from chipquake_sim.shaking import LARGER_DIRECTION, formula_sets

HERE = [
    Site("a", 120.3, 23.1, 300, 200, 400, "taiwan"),
    Site("b", 120.6, 24.2, 500, 400, 600, "taiwan"),
]


@dataclass(frozen=True)
class AlwaysDown:
    """Made-up plants: any quake stops them all for this long, whatever the shaking."""

    name: str
    weight: float
    days: float

    def draw(self, pga, rng, taiwan=True):
        days = np.full(pga.shape, self.days)
        return Downtime(days, days)


def run(ruptures, recoveries, maps, **more):
    return run_region(
        [("model", 1.0, ruptures)],
        HERE,
        formula_sets("taiwan")[:2],
        recoveries,
        maps,
        grounds={"best": 1.0},
        draws=4000,
        rng=np.random.default_rng(1),
        **more,
    )


def test_the_answer_is_the_quakes_own_rate_when_every_quake_is_bad():
    # 0.01 a year for the shared quake, plus 0.01 for the branch's own: 0.02 in either branch
    out = run(quakes(), [AlwaysDown("slow", 1.0, 60)], {"m": [{"b": 0.1, "a": 0.3}]})
    assert out.rate["m"].shape == (2, 2, 1, 1, 1)  # branch, formula, ground, recovery, share map
    assert out.rate["m"] == pytest.approx(0.02, rel=0.03)
    assert list(out.weights) == ["quakes", "formula", "ground", "recovery", "shares"]
    assert list(out.weights["quakes"]) == [0.4, 0.6]


def test_a_stop_of_under_30_days_or_under_a_quarter_of_the_world_does_not_count():
    recoveries = [AlwaysDown("slow", 0.5, 60), AlwaysDown("quick", 0.5, 29)]
    maps = {"big": [{"b": 0.1, "a": 0.3}], "small": [{"b": 0.1, "a": 0.1}]}
    out = run(quakes(), recoveries, maps)
    assert (out.rate["big"][:, :, 0, 0] > 0).all() and (out.rate["big"][:, :, 0, 1] == 0).all()
    assert (out.rate["small"] == 0).all()


def test_the_pool_of_losses_has_every_view_by_its_weight():
    # Half the world's output is lost for 60 days, 0.02 times a year: 0.6 days a year
    out = run(quakes(), [AlwaysDown("slow", 1.0, 60)], {"m": [{"b": 0.2, "a": 0.3}]})
    days, weights, _ = out.pool["m"]
    assert (days * weights).sum() == pytest.approx(0.6, rel=0.03)


def test_rival_quake_models_come_one_after_the_other():
    rare = quakes(rate=np.full(3, 0.001))
    out = run_region(
        [("common", 0.5, quakes()), ("rare", 0.5, rare)],
        HERE,
        formula_sets("taiwan")[:1],
        [AlwaysDown("slow", 1.0, 60)],
        {"m": [{"b": 0.1, "a": 0.3}]},
        grounds={"best": 1.0},
        draws=4000,
        rng=np.random.default_rng(1),
    )
    assert list(out.weights["quakes"]) == [0.2, 0.3, 0.2, 0.3]
    assert out.rate["m"].ravel() == pytest.approx([0.02, 0.02, 0.002, 0.002], rel=0.03)


def test_softer_ground_is_used_when_asked_for():
    seen = []

    class Watch(AlwaysDown):
        def draw(self, pga, rng, taiwan=True):
            seen.append(np.median(pga[:, 1]))
            return super().draw(pga, rng)

    run_region(
        [("model", 1.0, quakes(branch=np.full(3, ANY_BRANCH), branch_weights=(1.0,)))],
        HERE,
        formula_sets("taiwan")[:1],
        [Watch("slow", 1.0, 60)],
        {"m": [{"b": 0.1, "a": 0.3}]},
        grounds={"low": 0.5, "high": 0.5},
        draws=4000,
        rng=np.random.default_rng(1),
    )
    assert seen[0] > seen[1]


def test_weights_that_went_wrong_are_noticed(monkeypatch):
    from chipquake_sim import run as module

    def wrong(rate, importance, draws, rng):
        quake, worth = choose_quakes(rate, importance, draws, rng)
        return quake, worth * 1.2

    monkeypatch.setattr(module, "choose_quakes", wrong)
    with pytest.raises(RuntimeError, match="weights"):
        run(quakes(), [AlwaysDown("slow", 1.0, 60)], {"m": [{"b": 0.1, "a": 0.3}]})


def test_each_site_is_told_whether_it_is_in_taiwan():
    seen = []

    class Watch(AlwaysDown):
        def draw(self, pga, rng, taiwan=True):
            seen.append(list(taiwan))
            return super().draw(pga, rng)

    run(quakes(), [Watch("slow", 1.0, 60)], {"m": [{"b": 0.1, "a": 0.3}]})
    assert all(row == [True, True] for row in seen)


def test_a_recovery_model_splits_into_versions_that_share_its_weight():
    models = load_models()
    parts = split(models, 5)
    assert sum(p.weight for p in parts) == pytest.approx(1)
    assert len(parts) == 5 * 3 + 1  # OYO gives no range, so it stays in one piece
    assert len({p.name for p in parts}) == len(parts)
    assert len(parts[0]) == 1


def test_versions_of_a_recovery_model_run_from_mild_to_harsh():
    first = [p for p in split(load_models(), 5) if p.name.startswith("all plants alike")]
    chances = [float(p.chance_full_after(np.array([0.3]), 30)[0]) for p in first]
    assert chances == sorted(chances) and chances[0] < chances[-1]


@pytest.mark.parametrize(
    "maps, recoveries",
    [
        ({"m": [{"a": 0.3}]}, [AlwaysDown("slow", 1.0, 60)]),  # nobody said what b makes
        ({"m": [{"a": 0.3, "b": 0.1}], "n": []}, [AlwaysDown("slow", 1.0, 60)]),
        ({"m": [{"a": 0.3, "b": 0.1}]}, [AlwaysDown("slow", 0.5, 60)]),  # half the weight is gone
    ],
)
def test_wrong_input_is_refused(maps, recoveries):
    with pytest.raises((KeyError, ValueError)):
        run(quakes(), recoveries, maps)


def test_plants_feel_the_stronger_of_the_two_directions(monkeypatch):
    from chipquake_sim import run as module

    seen = []

    class Watch(AlwaysDown):
        def draw(self, pga, rng, taiwan=True):
            seen.append(pga)
            return super().draw(pga, rng)

    monkeypatch.setattr(module, "draw_shaking", lambda odds, quake, link, rng: np.ones((4000, 2)))
    run(quakes(), [Watch("slow", 1.0, 60)], {"m": [{"a": 0.3, "b": 0.1}]})
    assert (seen[0] == LARGER_DIRECTION).all() and pytest.approx(1.107) == LARGER_DIRECTION


def test_regions_add_up():
    recoveries = [AlwaysDown("slow", 0.5, 60), AlwaysDown("quick", 0.5, 29)]
    one = run(quakes(), recoveries, {"m": [{"a": 0.3, "b": 0.1}, {"a": 0.1, "b": 0.1}]})
    both = add_regions([one, one, one])
    # three regions with 0.02 a year each, but only where recovery is slow and the shares are big
    assert both.rate["m"].shape == one.rate["m"].shape
    assert both.rate["m"][:, :, :, 0, 0] == pytest.approx(0.06, rel=0.03)
    assert (both.rate["m"][:, :, :, 1] == 0).all() and (both.rate["m"][..., 1] == 0).all()
    days, weights, draw = both.pool["m"]
    assert (days * weights).sum() == pytest.approx(3 * np.prod(one.pool["m"][:2], axis=0).sum())
    assert len(set(draw)) == 3 * len(set(one.pool["m"][2]))  # no draw is mistaken for another


def test_regions_with_other_recovery_models_cannot_be_added():
    maps = {"m": [{"a": 0.3, "b": 0.1}]}
    slow, quick = (run(quakes(), [AlwaysDown(n, 1.0, 60)], maps) for n in ("slow", "quick"))
    with pytest.raises(ValueError):
        add_regions([slow, quick])
