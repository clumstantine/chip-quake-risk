"""Pull recovery times out of an article with a fixed rule and no AI.

It takes the first sentence that has a word such as "restarted" and either a length of time or a
date. A date is counted from the first date in the article. The AI models have to beat this on the
numbers. It knows nothing about plans, except that a date after the article came out must be one.
"""

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import date

from chipquake.marking import Span, Stop
from chipquake.record import MILESTONES, MONTHS

WORDS = {
    "days_stopped": {
        "en": r"\b(?:restart|resum|back online|reopen)",
        "ja": r"再開|再稼働|再稼動",
        "zh": r"復工|复工|恢復生產|恢复生产|復產|复产|重啟|重启",
        "ko": r"재가동|재개",
    },
    "days_to_full": {
        "en": r"\b(?:full(?:y)? (?:recover|restor|back|production|operation|capacity)|normal)",
        "ja": r"完全復旧|全面復旧|完全に復旧|通常|震災前|地震前の",
        "zh": r"全面恢復|全面恢复|完全恢復|完全恢复|恢復正常|恢复正常",
        "ko": r"정상화|완전 복구|완전히 복구|정상 가동",
    },
}
SMALL = dict(
    zip("one two three four five six seven eight nine ten".split(), range(1, 11), strict=True)
)
UNITS = {
    "en": {r"\s*days?\b": 1, r"\s*weeks?\b": 7, r"\s*months?\b": 30},
    "ja": {r"日(?:間|後|ぶり|で)": 1, r"週間": 7, r"[かカヶケ]月": 30},
    "zh": {r"[天日](?![期本])": 1, r"個?个?(?:星期|週|周)": 7, r"[個个]月": 30},
    "ko": {r"일\s?(?:만|간|동안|후)": 1, r"\s?주(?:일|간|\s?만|\s?후)": 7, r"\s?개월": 30},
}
NOT_IN_A_DATE = {"en": "", "ja": r"(?<!月)", "zh": r"(?<!月)", "ko": r"(?<!월)(?<!월\s)"}


MONTH = "|".join(month[:3].lower() for month in MONTHS)
DATES = {
    "en": rf"\b(?P<month>{MONTH})[a-z]*\.? (?P<day>\d{{1,2}})\b(?!,? ?\d)",
    "ja": r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日",
    "zh": r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日",
    "ko": r"(?P<month>\d{1,2})월\s?(?P<day>\d{1,2})일",
}


def days_by_rule(text: str, language: str, published: date | None = None) -> dict[str, Span | None]:
    found = dict.fromkeys(MILESTONES)
    text = unicodedata.normalize("NFKC", text).lower()
    start = next(_dates(text, language, published), None)
    # A full stop after a short month, as in "Jan. 10", doesn't end a sentence.
    for sentence in re.split(rf"[。!?\n]|(?<!\b(?:{MONTH}))\.(?=\s|$)", text):
        days = _length(sentence, language)
        if days is None and start:
            days = next(
                (
                    (day - start).days
                    for day in _dates(sentence, language, published)
                    if day >= start
                ),
                None,
            )
        for name, words in WORDS.items():
            if days is not None and found[name] is None and re.search(words[language], sentence):
                found[name] = (days, days)
    return found


def one_day() -> dict[str, Span | None]:
    """The same answer every time. Most stops are short, so it shows what luck alone gets."""
    return dict.fromkeys(MILESTONES) | {"days_stopped": (1, 1)}


def until_published(text: str, language: str, published: date | None) -> dict[str, Span | None]:
    """Without a word for a restart, still stopped when the article came out. With one, but without
    a word for everything being back, not fully back by then."""
    found = dict.fromkeys(MILESTONES)
    text = unicodedata.normalize("NFKC", text).lower()
    start = next(_dates(text, language, published), None)
    if start and (days := (published - start).days) > 0:
        for name, words in WORDS.items():
            if not re.search(words[language], text):
                found[name] = (days, None)
                break
    return found


def as_stops(
    numbers: Mapping[str, Span | None], truth: Sequence[Stop], spotted: bool
) -> list[Stop]:
    """A simple method's answer, ready to mark. It can't tell plants apart, so it's told which ones
    stopped and says the same of each. That helps it, so beating it means more. `spotted` is what
    keyword search says of the article."""
    if not spotted:
        return []
    return [replace(stop, numbers=dict(numbers)) for stop in truth] or [
        Stop("", "", None, "", dict(numbers))
    ]


def _dates(text: str, language: str, published: date | None) -> Iterator[date]:
    """Dates without a year mean the last time that day came round before publication."""
    if published is None:
        return
    for match in re.finditer(DATES[language], text):
        month = match["month"]
        month = int(month) if month.isdecimal() else MONTH.split("|").index(month) + 1
        try:
            day = date(published.year, month, int(match["day"]))
            if (day - published).days > 180:  # an article from January about December
                day = day.replace(year=published.year - 1)
        except ValueError:  # 30 February
            continue
        if (day - published).days <= 1:  # later ones are plans. One day is for time zones
            yield day


def _length(sentence: str, language: str) -> float | None:
    number = rf"(?<![\d.,月])(\d+|{'|'.join(SMALL)})" if language == "en" else r"(?<![\d.,])(\d+)"
    for unit, days in UNITS[language].items():
        if match := re.search(NOT_IN_A_DATE[language] + number + unit, sentence):
            said = match.group(1)
            return (SMALL.get(said) or int(said)) * days
    return None
