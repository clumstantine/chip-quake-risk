"""Mark a reader's answers against a person's. The reader can be a keyword search or an AI model.

There are two questions: did it spot the articles that report a shutdown, and did it get the
numbers right? A number that no source gives, "made up", is counted apart from one that's wrong,
and so is one that's "too exact": 12 days, when the article only says "within a month".
"""

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from chipquake.record import MILESTONES

Span = tuple[float, float | None]  # no high end means "at least"

DAYS_ALLOWED = 1  # time zones, and whether the first day counts
SHORT, SHORT_ALLOWED = 3, 0.25  # under 3 days, a whole day either way would forgive nearly anything
SHARE_ALLOWED = 0.1


@dataclass(frozen=True)
class Stop:
    """One shutdown as a reader tells it."""

    plant: str
    company: str
    start: date | None
    cause: str
    numbers: Mapping[str, Span | None] = field(default_factory=dict)


@dataclass(frozen=True)
class Spotting:
    precision: float  # of the articles it picked, how many report a shutdown
    recall: float  # of the articles that report one, how many it picked
    f1: float  # the two together


def has_shutdown_word(text: str, language: str, words: Mapping[str, Sequence[str]]) -> bool:
    """What keyword search says. English words have to begin where a word begins."""
    text = _plain(text)
    lists = [language] if language in words else [key for key in words if key.startswith(language)]
    start = r"\b" if language == "en" else ""
    return any(
        re.search(start + re.escape(_plain(word)), text) for key in lists for word in words[key]
    )


def spotting(truth: Mapping[str, bool], said: Mapping[str, bool]) -> Spotting:
    """An article the reader gave no answer for counts against it."""
    strangers = said.keys() - truth.keys()
    if strangers:
        raise ValueError(f"nobody has read these by hand: {', '.join(sorted(strangers))}")
    return _spotting([(is_one, said.get(id, not is_one)) for id, is_one in truth.items()])


def difference(
    truth: Mapping[str, bool],
    reader: Mapping[str, bool],
    other: Mapping[str, bool],
    groups: Mapping[str, Hashable] | None = None,
    draws: int = 2000,
    seed: int = 1,
) -> tuple[float, float, float]:
    """How much higher the reader's F1 is, with a 95% range from drawing the articles again.

    `groups` says which articles are about the same disaster. They're drawn together, because
    fifty reports of one quake don't tell us as much as fifty quakes.
    """
    rows = {}
    for id, is_one in truth.items():
        row = (is_one, reader.get(id, not is_one), other.get(id, not is_one))
        rows.setdefault(groups[id] if groups else id, []).append(row)
    parts = list(rows.values())

    def gap(chosen: Sequence[list]) -> float:
        flat = [row for part in chosen for row in part]
        return (
            _spotting([(t, a) for t, a, _ in flat]).f1 - _spotting([(t, b) for t, _, b in flat]).f1
        )

    return _drawn_again(parts, gap, draws, seed)


def numbers_score(marks: Iterable[Mapping[str, Counter]]) -> float:
    """Of all the numbers the articles state or the reader gave, how many the reader got right.
    A made-up number counts against it as much as a missed one."""
    total = Counter()
    for one in marks:
        for counts in one.values():
            total += counts
    there = total.total() - total["rightly left out"]
    return total["right"] / there if there else 0


def numbers_gap(
    reader: Mapping[str, Mapping[str, Counter]],
    other: Mapping[str, Mapping[str, Counter]],
    groups: Mapping[str, Hashable],
    draws: int = 2000,
    seed: int = 1,
) -> tuple[float, float, float]:
    """How much higher the reader's score for numbers is, with a 95% range. Both hold the marks of
    each article. Articles about one disaster are drawn together, as in `difference`."""
    if reader.keys() != other.keys():
        raise ValueError("both readers need marks for the same articles")
    rows = {}
    for id in reader:
        rows.setdefault(groups[id], []).append((reader[id], other[id]))

    def gap(chosen: Sequence[list]) -> float:
        flat = [row for part in chosen for row in part]
        return numbers_score(a for a, _ in flat) - numbers_score(b for _, b in flat)

    return _drawn_again(list(rows.values()), gap, draws, seed)


def _drawn_again(
    parts: list, gap: Callable[[Sequence[list]], float], draws: int, seed: int
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    drawn = sorted(gap(rng.choices(parts, k=len(parts))) for _ in range(draws))
    return drawn[int(draws * 0.025)], gap(parts), drawn[int(draws * 0.975)]


def agreement(one: Sequence[Hashable], two: Sequence[Hashable]) -> float | None:
    """Cohen's kappa: how often two people agree, beyond what luck gives. 1 is always."""
    pairs = list(zip(one, two, strict=True))
    agreed = sum(a == b for a, b in pairs) / len(pairs)
    first, second = Counter(one), Counter(two)
    luck = sum(first[answer] * second[answer] for answer in first) / len(pairs) ** 2
    return None if luck == 1 else (agreed - luck) / (1 - luck)


def pair_up(
    truth: Sequence[Stop], said: Sequence[Stop], by_hand: Mapping[int, int] | None = None
) -> list[tuple[Stop | None, Stop | None]]:
    """Put each shutdown beside the reader's version of it. Those with no partner stay alone.

    Names in two scripts share no words, so "Naka" and "那珂" pair only if nothing else is left.
    If more are left, a person says which is which in `by_hand`: places in `truth` to places in
    `said`. They shouldn't know whose answers they're looking at.
    """
    partner = dict(by_hand or {})
    likeness = sorted(
        ((_likeness(a, b), -i, -j) for i, a in enumerate(truth) for j, b in enumerate(said)),
        reverse=True,
    )
    for score, i, j in likeness:
        named = _share_a_name(truth[-i], said[-j]) or not (_words(truth[-i]) and _words(said[-j]))
        if score >= 2 and named and -i not in partner and -j not in partner.values():
            partner[-i] = -j
    alone = [i for i in range(len(truth)) if i not in partner]
    others = [j for j in range(len(said)) if j not in partner.values()]
    if len(alone) == len(others) == 1:
        a, b = truth[alone[0]], said[others[0]]
        two_scripts = _plain(a.plant).isascii() != _plain(b.plant).isascii()
        if _likeness(a, b) >= 2 or two_scripts and a.cause == b.cause:
            partner[alone[0]] = others[0]
    pairs = [(a, said[partner[i]] if i in partner else None) for i, a in enumerate(truth)]
    return pairs + [(None, b) for j, b in enumerate(said) if j not in partner.values()]


def mark_numbers(
    truth: Sequence[Stop], said: Sequence[Stop], by_hand: Mapping[int, int] | None = None
) -> dict[str, Counter]:
    marks = {name: Counter() for name in MILESTONES}
    for a, b in pair_up(truth, said, by_hand):
        rights, givens = _numbers(a), _numbers(b)
        for name in MILESTONES:
            right, given = rights.get(name), givens.get(name)
            if a and b or right or given:
                marks[name][_mark(right, given)] += 1
    return marks


def _numbers(stop: Stop | None) -> dict[str, Span]:
    """Without what follows from an earlier number: a plant still stopped after 5 days isn't half
    back after 5 days either, and it makes no difference whether the reader says so."""
    kept, least = {}, 0
    for name in MILESTONES if stop else ():
        span = stop.numbers.get(name)
        if span is None or span[1] is None and span[0] <= least:
            continue
        kept[name] = span
        if span[1] is None:
            least = span[0]
    return kept


def _mark(right: Span | None, given: Span | None) -> str:
    if right is None:
        return "rightly left out" if given is None else "made up"
    if given is None:
        return "missed"
    if (right[1] is None) != (given[1] is None):  # "at least 21" isn't 21
        return "wrong"
    low, high = right[0], right[1] if right[1] is not None else right[0]
    ends = [end for end in given if end is not None]
    if not all(low - _allowed(low) <= end <= high + _allowed(high) for end in ends):
        return "wrong"
    same = abs(ends[0] - low) <= _allowed(low) and abs(ends[-1] - high) <= _allowed(high)
    return "right" if same else "too exact"


def _allowed(days: float) -> float:
    return max(DAYS_ALLOWED if days >= SHORT else SHORT_ALLOWED, SHARE_ALLOWED * days)


def _likeness(a: Stop, b: Stop) -> float:
    """The plant's name counts most. The date and the cause are enough if both match."""
    names = _share_a_name(a, b)
    same_day = a.start and b.start and abs((a.start - b.start).days) <= DAYS_ALLOWED
    return 2 * names + bool(same_day) + (a.cause == b.cause)


def _share_a_name(a: Stop, b: Stop) -> float:
    words, others = _words(a), _words(b)
    if not words or not others:
        return 0
    # Chinese and Japanese don't put spaces between words, so a part of the name is enough.
    if any(x in y or y in x for x in words for y in others if not (x + y).isascii()):
        return 1
    return len(words & others) / min(len(words), len(others))


def _words(stop: Stop) -> set[str]:
    company = set(re.findall(r"\w+", _plain(stop.company)))
    words = set(re.findall(r"\w+", _plain(stop.plant)))
    return words - company or words  # otherwise all of a company's plants look alike


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _spotting(pairs: Sequence[tuple[bool, bool]]) -> Spotting:
    found = sum(is_one and said for is_one, said in pairs)
    there, picked = sum(is_one for is_one, _ in pairs), sum(said for _, said in pairs)
    return Spotting(
        precision=found / picked if picked else 0,
        recall=found / there if there else 0,
        f1=2 * found / (there + picked) if there + picked else 0,
    )
