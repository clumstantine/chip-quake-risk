"""From shaking to how long a plant is stopped, and how long until its output is back to normal.

The fitted models all say the same simple thing. The log of the days until output is back to
normal goes up in a straight line with the log of the shaking. Around that line there's luck: a
part that every plant in one quake shares (the power cuts, the season, how the region copes) and a
part of each plant's own. Under one day counts as "kept running". Days without any output are a
part of the days to normal, and that part is drawn too.

The numbers come from past quakes (`cases.py`) and from data/recovery_models.json, which has:
- the kind of each plant. Kinds and opening years are GUESSES from general knowledge
- the plants that were shaken but that nobody mentioned, with their shaking. Leaving them out
  would make plants look easier to stop than they are, because stops get reported
- what `fit` made of it all, so the simulator doesn't have to fit again

`python -m chipquake_sim.recovery` fits everything again and rewrites the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import multivariate_t

from .cases import load_cases
from .parts import Downtime

FILE = Path(__file__).parents[2] / "data" / "recovery_models.json"
MIDDLE = 0.2  # g. The line is written around this shaking, so its level means something
WEAKEST = 0.03  # g. A guess: weaker shaking stops nothing here, and weaker cases aren't in the fit
TOP = 1.0  # g. Nobody has seen a plant shaken harder than about 0.8, so harder counts as this
LONGEST = 730.0  # days. A guess: by then a company has moved or rebuilt the work elsewhere
KEPT_RUNNING = 1.0  # days. Back to normal sooner than this counts as never having stopped
UNNOTICED = 3.0  # days. A guess: a plant nobody mentioned was back to normal within this
HALF = 0.5  # a count of days can be half a day off either way

# Each number in the fit: what we'd believe before seeing any case, as a middle and a spread.
# ln means the number is a log, so it can't go below 0. odds means ln(p / (1 - p)).
PRIORS = {
    "level": (np.log(5), 1.5),  # ln of the days to normal at 0.2 g, for a big front-end plant
    "slope": (1.5, 1.0),  # how fast that grows with ln of the shaking
    "ln_own": (0.0, 0.5),  # spread from each plant's own luck
    "ln_shared": (np.log(0.7), 0.6),  # spread from the luck that all plants in one quake share
    "part": (0.0, 1.0),  # odds: which part of the days to normal has no output at all
    "ln_part_spread": (0.0, 0.5),
    "small": (0.0, 0.7),  # added to the level for small or old front-end plants
    "back": (0.0, 0.7),  # added for packaging and test plants
    "taiwan": (0.0, 0.7),  # added for plants in Taiwan
    "report_short": (-1.0, 1.0),  # odds that a plant with no stop at all gets mentioned
    "report_long": (2.5, 0.7),  # odds that a very long stop gets mentioned
    "ln_report_days": (np.log(7), 1.0),  # the length of stop that is halfway between the two
}
CORE = ("level", "slope", "ln_own", "ln_shared", "part", "ln_part_spread")
REPORTING = ("report_short", "report_long", "ln_report_days")
KINDS = ("small", "back", "taiwan")
CELLS = 24  # how finely a range of days is cut up
LUCK = np.linspace(-4, 4, 25)  # values of the shared luck that are averaged over
LUCK_CHANCE = np.exp(-(LUCK**2) / 2) / np.exp(-(LUCK**2) / 2).sum()
SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))

# name in the file: (weight, only big front-end plants?, extra numbers). The weights are a judgement
FITS = {
    "all plants alike": (0.15, False, ()),
    "big front-end plants only": (0.35, True, ()),
    "own level for each kind and for Taiwan": (0.4, False, KINDS),
}
OYO_NAME = "OYO's published formula"
OYO_WEIGHT = 0.1


# ---------------------------------------------------------------- the models


@dataclass(frozen=True)
class RecoveryModel:
    """One view of how a big modern front-end plant recovers. `taiwan` says which sites are there:
    True, False, or one value per site. Only one of the models uses it."""

    name: str
    weight: float

    def chance_full_after(self, pga, day, taiwan=True) -> np.ndarray:
        """The chance that the plant's output is still below normal on that day."""
        return self.chances(pga, day, taiwan).mean(axis=0)


@dataclass(frozen=True)
class Fitted(RecoveryModel):
    """`numbers` has one row for each set of numbers that fits the past, equally likely. Their
    disagreement is how unsure the model is about itself."""

    numbers: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.numbers["level"])

    def only(self, k: int) -> Fitted:
        """The model if one set of numbers were the truth. Use it to get a range for an answer."""
        return Fitted(self.name, self.weight, {n: v[k : k + 1] for n, v in self.numbers.items()})

    def _line(self, pga, taiwan, k):
        """ln of the days to normal, before any luck."""
        n = self.numbers
        shaking = np.log(np.clip(pga, 1e-6, TOP) / MIDDLE)
        return n["level"][k] + n["slope"][k] * shaking + n["taiwan"][k] * np.asarray(taiwan, float)

    def chances(self, pga, day, taiwan=True) -> np.ndarray:
        """`chance_full_after` for each set of numbers, one row each."""
        pga = np.asarray(pga, float)
        k = np.arange(len(self)).reshape(-1, *[1] * pga.ndim)
        spread = np.hypot(np.exp(self.numbers["ln_own"][k]), np.exp(self.numbers["ln_shared"][k]))
        day = max(day, KEPT_RUNNING)
        over = ndtr((self._line(pga, taiwan, k) - np.log(day)) / spread)
        return over * (day < LONGEST) * (pga >= WEAKEST)

    def draw(self, pga, rng, taiwan=True) -> Downtime:
        """How long each site is down in each quake. `pga` has a row per quake, a column per site"""
        pga = np.asarray(pga, float)
        n = self.numbers
        k = rng.integers(len(self), size=(len(pga), 1))
        luck = np.exp(n["ln_shared"][k]) * rng.standard_normal((len(pga), 1))
        luck = luck + np.exp(n["ln_own"][k]) * rng.standard_normal(pga.shape)
        full = np.exp(self._line(pga, taiwan, k) + luck) * (pga >= WEAKEST)
        odds = n["part"][k] + np.exp(n["ln_part_spread"][k]) * rng.standard_normal(pga.shape)
        return _downtime(full / (1 + np.exp(-odds)), full)


@dataclass(frozen=True)
class Oyo(RecoveryModel):
    """OYO Working Paper 14 (2026): days follow a Weibull curve whose mean grows with intensity on
    Japan's scale. It takes for granted that a plant stops at intensity 5.0 and says nothing about
    weaker shaking, so below that the plant keeps running here. OYO gives no range for its numbers
    and doesn't say how much luck is shared, so `shared` is taken from the fitted models."""

    numbers: dict[str, float]

    def _intensity(self, pga):
        gal = np.clip(pga, 1e-6, TOP) * 980.665
        return self.numbers["pga_constant"] + self.numbers["pga_slope"] * np.log10(gal)

    def _full_days(self, intensity, tail):
        """The days that a plant passes with chance `tail`, once it has stopped."""
        n = self.numbers
        mean = np.exp(n["constant_full"] + n["slope"] * intensity + n["front_end"])
        return mean * n["scale"] * (-np.log(tail)) ** (1 / n["shape"])

    def chances(self, pga, day, taiwan=True) -> np.ndarray:
        n = self.numbers
        intensity = self._intensity(np.asarray(pga, float))[..., None]
        # many steps, because the cut-off at 5.0 is sharp
        intensity = intensity + n["pga_spread"] * ndtri((np.arange(500) + 0.5) / 500)
        scale = self._full_days(intensity, np.exp(-1))
        over = np.exp(-((day / scale) ** n["shape"])) * (intensity >= n["stops_at"])
        return (over.mean(axis=-1) * (day < LONGEST))[None]

    def draw(self, pga, rng, taiwan=True) -> Downtime:
        pga, n = np.asarray(pga, float), self.numbers
        intensity = self._intensity(pga) + n["pga_spread"] * rng.standard_normal(pga.shape)
        shared = np.sqrt(n["shared"]) * rng.standard_normal((len(pga), 1))
        luck = shared + np.sqrt(1 - n["shared"]) * rng.standard_normal(pga.shape)
        full = self._full_days(intensity, np.clip(ndtr(-luck), 1e-300, 1 - 1e-16))
        full = np.where(intensity >= n["stops_at"], full, 0)
        return _downtime(full * np.exp(n["constant_stop"] - n["constant_full"]), full)


def _downtime(stopped, full) -> Downtime:
    full = np.where(full < KEPT_RUNNING, 0, np.minimum(full, LONGEST))
    return Downtime(np.where(stopped < HALF, 0, np.minimum(stopped, full)), full)


def load_models(file: Path = FILE) -> list[RecoveryModel]:
    """The rival views. Their weights add up to 1."""
    kept = json.loads(file.read_text(encoding="utf8"))
    models = [
        Fitted(name, FITS[name][0], {n: np.array(v) for n, v in fit["numbers"].items()})
        for name, fit in kept["fits"].items()
    ]
    return [*models, Oyo(OYO_NAME, OYO_WEIGHT, kept["oyo"]["numbers"])]


# ---------------------------------------------------------------- the past cases


def fit_rows(file: Path = FILE) -> pd.DataFrame:
    """Every plant shaken at WEAKEST or more: the reported ones and the ones nobody mentioned.

    `status` is "reported", "company" (only a statement about all of a company's plants covers it)
    or "unmentioned". Days are ranges with the rounding of day counts added.
    """
    kept = json.loads(file.read_text(encoding="utf8"))
    cases = load_cases()
    cases["status"] = "reported"
    # the days to normal belong to the hardest shake of the run, not to the first one
    factor = cases.pga_biggest / cases.pga
    cases["pga_high"] *= factor
    cases["pga"] = cases.pga_biggest
    missing = pd.DataFrame(kept["missing"]["rows"], columns=kept["missing"]["columns"])
    missing["stopped"] = True
    rows = pd.concat([cases, missing.fillna({"stop_high": np.inf, "full_high": np.inf})])
    rows = rows[rows.pga >= WEAKEST].reset_index(drop=True)

    plants, year = kept["plants"]["rows"], rows.event.str.extract(r"((?:19|20)\d\d)")[0].astype(int)
    kind = [_kind(plants[p], y) for p, y in zip(rows.plant, year, strict=True)]
    out = rows[["event", "plant", "status", "pga"]].copy()
    out["pga_spread"] = np.log(rows.pga_high / rows.pga)
    out["small"] = [float(k == "small") for k in kind]
    out["back"] = [float(k == "back") for k in kind]
    out["taiwan"] = [float(plants[p]["country"] == "Taiwan") for p in rows.plant]
    for what in ("stop", "full"):
        out[f"{what}_low"] = np.maximum(rows[f"{what}_low"].fillna(0) - HALF, 0)
        out[f"{what}_high"] = rows[f"{what}_high"] + HALF
    out.loc[~rows.stopped.astype(bool), "full_high"] = KEPT_RUNNING
    return out


def _kind(plant: dict, year: int) -> str:
    return "small" if year >= plant.get("small_from", 9999) else plant["kind"]


# ---------------------------------------------------------------- the fit


class Likelihood:
    """How well a set of numbers explains the cases. Every case is a range of days, never a point.

    `missing` says what to do with plants nobody mentioned: "leave out", "ran" (back to normal
    within UNNOTICED days), or "by length" (the longer the stop, the likelier it's mentioned).
    The shaking of a past case comes from a map, and a map gives the likeliest value, not the real
    one. So the spread of the map times the slope is added to the spread of the days. The simulator
    knows its own shaking exactly, so it leaves that part out.
    """

    def __init__(self, rows: pd.DataFrame, extra: tuple[str, ...], missing: str = "by length"):
        if missing not in ("leave out", "ran", "by length"):
            raise ValueError(missing)
        if missing == "leave out":
            rows = rows[rows.status == "reported"]
        self.missing = missing
        self.names = CORE + extra + (REPORTING if missing == "by length" else ())
        self.shaking = np.log(rows.pga.to_numpy() / MIDDLE)
        self.map_spread = rows.pga_spread.to_numpy()
        self.extra = {name: rows[name].to_numpy() for name in extra}
        status = rows.status.to_numpy()
        self.silent = status == "unmentioned"
        self.reported = status == "reported"
        events = pd.factorize(rows.event)[0]
        self.in_event = (events == np.arange(events.max() + 1)[:, None]).astype(float)

        low, high = rows.full_low.to_numpy(), rows.full_high.to_numpy().copy()
        if missing == "ran":
            high[self.silent] = UNNOTICED
        steps = np.linspace(0, 1, CELLS + 1)
        bottom, top = np.log(np.maximum(low, 0.02)), np.log(np.minimum(high, 5000))
        edges = bottom[:, None] + (top - bottom)[:, None] * steps
        self.days = np.exp((edges[:, 1:] + edges[:, :-1]) / 2)
        edges[low <= 0, 0], edges[np.isinf(high), -1] = -np.inf, np.inf
        self.edges = edges
        with np.errstate(divide="ignore"):
            self.stop_from = _odds(rows.stop_low.to_numpy()[:, None] / self.days)
            self.stop_to = _odds(rows.stop_high.to_numpy()[:, None] / self.days)

    def named(self, x) -> dict[str, float]:
        return dict(zip(self.names, x, strict=True))

    def by_event(self, x) -> np.ndarray:
        """The log of the chance of what was seen, one number per quake."""
        n = self.named(x)
        middle = n["level"] + n["slope"] * self.shaking
        for name, flag in self.extra.items():
            middle = middle + n[name] * flag
        spread = np.sqrt(np.exp(2 * n["ln_own"]) + (n["slope"] * self.map_spread) ** 2)
        lucky = middle[:, None] + np.exp(n["ln_shared"]) * LUCK
        chance = np.diff(ndtr((self.edges[:, None, :] - lucky[..., None]) / spread[:, None, None]))
        wide = np.exp(n["ln_part_spread"])
        fits = ndtr((self.stop_to - n["part"]) / wide) - ndtr((self.stop_from - n["part"]) / wide)
        if self.missing == "by length":
            told = _told(n, self.days)
            fits = np.where(self.silent[:, None], 1 - told, fits)
            fits = np.where(self.reported[:, None], fits * told, fits)
        seen = np.log(np.maximum((chance * fits[:, None, :]).sum(axis=2), 1e-300))
        return logsumexp(self.in_event @ seen + np.log(LUCK_CHANCE), axis=1)

    def __call__(self, x) -> float:
        """The log of (chance of the cases x what we believed before)."""
        middle, spread = np.array([PRIORS[name] for name in self.names]).T
        return float(self.by_event(x).sum() - (((x - middle) / spread) ** 2).sum() / 2)


def _odds(part):
    """ln(p / (1 - p)), with parts of 1 or more as "certain"."""
    part = np.clip(part, 0, 1)
    with np.errstate(divide="ignore"):
        return np.log(part) - np.log1p(-part)


def _told(n, days):
    """The chance that a stop of this many days gets mentioned somewhere."""
    short, long = 1 / (1 + np.exp(-n["report_short"])), 1 / (1 + np.exp(-n["report_long"]))
    return short + (long - short) * days / (days + np.exp(n["ln_report_days"]))


def best(chance: Likelihood, start=None) -> np.ndarray:
    """The single likeliest set of numbers."""
    start = np.array([PRIORS[name][0] for name in chance.names]) if start is None else start
    return minimize(lambda x: -chance(x), start, method="BFGS", options={"gtol": 0.01}).x


def fit(chance: Likelihood, keep: int = 200, tries: int = 3000, seed: int = 1, start=None):
    """Sets of numbers that fit the cases, in proportion to how well they fit.

    Draws many sets from a bell-shaped cloud around the best one, works out how much too often or
    too rarely the cloud draws each, and redraws with that as weight. Gives the sets, and how many
    independent draws they're worth: it should be in the hundreds.
    """
    rng = np.random.default_rng(seed)
    centre = best(chance, start)
    cloud = multivariate_t(centre, _curve(chance, centre), df=6, seed=rng)
    tried = cloud.rvs(tries)
    weight = np.array([chance(x) for x in tried]) - cloud.logpdf(tried)
    weight = np.exp(weight - logsumexp(weight))
    picked = tried[rng.choice(tries, size=keep, p=weight)]
    numbers = dict(zip(chance.names, picked.T, strict=True))
    for name in KINDS:
        numbers.setdefault(name, np.zeros(keep))
    return numbers, float(1 / (weight**2).sum())


def _curve(chance: Likelihood, centre: np.ndarray, step: float = 0.05) -> np.ndarray:
    """How far each number can move from the best before the fit gets clearly worse."""
    size = len(centre)
    moves = np.eye(size) * step
    second = np.empty((size, size))
    for i in range(size):
        for j in range(i, size):
            ends = [chance(centre + a * moves[i] + b * moves[j]) for a, b in SIGNS]
            second[i, j] = second[j, i] = -(ends[0] - ends[1] - ends[2] + ends[3]) / (2 * step) ** 2
    values, axes = np.linalg.eigh(second)
    return (axes / np.maximum(values, 0.05)) @ axes.T


def fit_rows_for(name: str, rows: pd.DataFrame) -> pd.DataFrame:
    only_big = FITS[name][1]
    return rows[(rows.small == 0) & (rows.back == 0)] if only_big else rows


def refit(file: Path = FILE) -> dict:
    """Everything that `load_models` needs, worked out from the cases again."""
    kept, rows = json.loads(file.read_text(encoding="utf8")), fit_rows(file)
    kept["fits"] = {}
    for name, (_, _, extra) in FITS.items():
        numbers, worth = fit(Likelihood(fit_rows_for(name, rows), extra))
        numbers = {n: [round(float(x), 3) for x in v] for n, v in numbers.items()}
        kept["fits"][name] = {"worth": round(worth), "numbers": numbers}
    every = kept["fits"]["all plants alike"]["numbers"]
    kept["oyo"]["numbers"]["shared"] = round(float(np.mean(shared_part(every))), 2)
    return kept


def shared_part(numbers: dict) -> np.ndarray:
    """Which part of the luck (as a variance) all the plants in one quake share."""
    shared, own = (np.exp(2 * np.array(numbers[n])) for n in ("ln_shared", "ln_own"))
    return shared / (shared + own)


def save(kept: dict, file: Path = FILE) -> None:
    """One line per table row, so a change shows up as a change of a few lines."""
    file.write_text(_lines(kept) + "\n", encoding="utf8")


def _lines(value, depth: int = 0) -> str:
    if depth == 4 or not isinstance(value, dict | list) or not value:
        return json.dumps(value, ensure_ascii=False)
    pad, end = "\n" + " " * (depth + 1), "\n" + " " * depth
    if isinstance(value, list):
        if not isinstance(value[0], list | dict):
            return json.dumps(value, ensure_ascii=False)
        return "[" + ",".join(pad + json.dumps(v, ensure_ascii=False) for v in value) + end + "]"
    inside = (f"{json.dumps(k)}: {_lines(v, depth + 1)}" for k, v in value.items())
    return "{" + ",".join(pad + line for line in inside) + end + "}"


if __name__ == "__main__":
    save(refit())
