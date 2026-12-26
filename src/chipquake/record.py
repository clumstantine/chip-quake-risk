"""What a shutdown record is, and the rules it has to follow.

Each shutdown is one JSON file. The rules run every time a file is loaded, so a number without a
quote, or a forecast written down as an outcome, stops everything until someone fixes it.
"""

import csv
import io
import re
import unicodedata
from calendar import monthrange
from collections.abc import Iterable, Sequence
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

NOT_STATED = "Not stated"
MILESTONES = ("days_stopped", "days_to_50", "days_to_90", "days_to_full")

MONTHS = (
    "January February March April May June July August September October November December".split()
)

# The city of Yokkaichi (四日 is "four days"), and "as soon as possible" ("even a day sooner").
NOT_NUMBERS = re.compile(r"四日市|一日も早|하루\s?(?:빨리|속히)")
NUMBER = re.compile(
    r"\d"
    # Chinese and Japanese: a number word, then a unit of time. On its own, 半 ("half") would match
    # 半導体 ("semiconductor"), which is in nearly every article.
    r"|[一二三四五六七八九十百兩两両半][個个ヶケかカヵ箇多餘余來来數数幾几半]{0,3}"
    r"(?:日|天|週|周|星期|月|年|季|小時|小时|時間)"
    # Korean: native words for a number of days or months
    r"|하루|이틀|사흘|나흘|닷새|엿새|열흘|일주일|보름|반나절|[한두세석넉]\s?달"
    # English: a number word, then a unit of time
    r"|\b(?i:(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)[-\s](?:\w+\s)?"
    r"|half\san?\s|an?\s)(?:hour|day|week|month|year)s?)\b"
    # An English month, with its capital letter so that "may" isn't May
    rf"|\b(?:{'|'.join(MONTHS)})\b"
)
# "Saturday", "today" or "yesterday". News says these more often than the date.
DAY = re.compile(
    r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b|\b(?i:today|yesterday)\b"
    r"|(?:星期|週|周)[一二三四五六日天]|[月火水木金土日]曜|本日|[今昨][天日]"
    r"|[월화수목금토일]요일|오늘|어제"
)


def _web_link(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("a quote needs a web link")
    return url


Milestone = Literal["days_stopped", "days_to_50", "days_to_90", "days_to_full"]
Cause = Literal["earthquake", "fire", "power cut", "flood", "storm", "contamination", "malware"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NumberOfDays = Annotated[int | float, Field(ge=0)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Quote(Model):
    """The source's own words, in its own language, with a link to them."""

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    url: Annotated[str, AfterValidator(_web_link)]
    language: Literal["en", "zh", "ja", "ko"]
    published: date  # if the source gives only a month or a year, the earliest day it could mean


class Range(Model):
    """A number of days after the start. No `high` means the source says "at least" `low`."""

    low: NumberOfDays
    high: NumberOfDays | None
    quotes: list[Quote] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_range(self):
        if self.high is not None and self.high < self.low:
            raise ValueError("the high end is below the low end")
        never_stopped = self.low == self.high == 0
        if not never_stopped and not any(self._is_backed_by(quote.text) for quote in self.quotes):
            raise ValueError("there is no number or date in any of the quotes")
        return self

    def _is_backed_by(self, text: str) -> bool:
        return _holds(NUMBER, text)

    def __str__(self) -> str:
        if self.high is None:
            return f"at least {self.low:g}"
        return f"{self.low:g}" if self.low == self.high else f"{self.low:g} to {self.high:g}"


class Days(Range):
    """What happened, never what someone expected."""

    about: bool = False
    measures: Literal["tools running", "wafer starts", "output", "shipments", "not stated"]
    reached: date | None = None  # the date the source gives for reaching the milestone

    def _is_backed_by(self, text: str) -> bool:
        # A day of the week is a date only if we know which one. Otherwise, "It said on Monday that
        # it may take several days" would count.
        return super()._is_backed_by(text) or (self.reached is not None and _holds(DAY, text))


class Forecast(Range):
    """What someone expected, which may not be what happened."""

    milestone: Milestone
    made_by: Literal["company", "analyst", "press", "other"]


class Check(Model):
    """A person compared the record with its sources. An AI can't sign one."""

    by: Literal["student", "second reader", "native speaker"]
    on: date
    result: Literal["agrees", "differs"]
    note: str = ""


class Shutdown(Model):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:[_-][a-z0-9]+)*$")]
    plant: Name
    company: Name
    country: Name
    event: Name  # the disaster, so that a test can hide every plant it hit
    part_of: str | None = None  # the id of a wider record that already includes this plant
    start: date = Field(ge=date(1995, 1, 1))
    start_precision: Literal["day", "month"]
    cause: Cause
    evidence: list[Quote] = Field(min_length=1)  # for the plant, the date and the cause
    days_stopped: Days | Literal["Not stated"]  # until any production restarts
    days_to_50: Days | Literal["Not stated"]
    days_to_90: Days | Literal["Not stated"]
    days_to_full: Days | Literal["Not stated"]
    forecasts: list[Forecast] = []
    checks: list[Check] = []
    notes: str = ""

    @property
    def outcomes(self) -> dict[str, Days]:
        """The milestones that a source states."""
        found = {name: getattr(self, name) for name in MILESTONES}
        return {name: days for name, days in found.items() if days != NOT_STATED}

    @property
    def quotes(self) -> list[Quote]:
        """Every quote in the record, once each."""
        numbers = [*self.outcomes.values(), *self.forecasts]
        quotes = [*self.evidence, *(quote for number in numbers for quote in number.quotes)]
        return list(dict.fromkeys(quotes))

    @model_validator(mode="after")
    def _check_dates(self):
        last_start = self.start
        if self.start_precision == "month":
            if self.start.day != 1:
                raise ValueError("when only the month is known, start is its first day")
            last_start = self.start.replace(day=monthrange(self.start.year, self.start.month)[1])
        # Everywhere below, one day either way is allowed for time zones.
        if (self.start - max(quote.published for quote in self.evidence)).days > 1:
            raise ValueError("every quote in the evidence was published before the start")
        for name, days in self.outcomes.items():
            # Nothing can be reported before it happens. Every quote has to come after the low end,
            # and at least one after the high end.
            published = sorted((quote.published - self.start).days for quote in days.quotes)
            for day, earliest in ((published[0], days.low), (published[-1], days.high or days.low)):
                if day < earliest - 1:
                    raise ValueError(
                        f"{name}: a quote published on day {day} can't show what happened by day"
                        f" {earliest:g}. If it's what someone expected, put it in forecasts"
                    )
            if days.reached:
                most = (days.reached - self.start).days
                least = (days.reached - last_start).days
                if most < days.low - 1 or (days.high is not None and least > days.high + 1):
                    counted = f"{most}" if least == most else f"{least} to {most}"
                    raise ValueError(
                        f"{name}: {days.reached} is {counted} days after the start, not {days}"
                    )
        return self

    @model_validator(mode="after")
    def _check_part_of(self):
        if self.part_of == self.id:
            raise ValueError("a record can't be part of itself")
        return self

    @model_validator(mode="after")
    def _check_order(self):
        for (earlier, a), (later, b) in combinations(self.outcomes.items(), 2):
            if b.high is not None and a.low > b.high:
                raise ValueError(f"{earlier} ({a}) and {later} ({b}) are out of order")
        return self


class KeptRunning(Model):
    """A plant that was in a disaster and didn't stop.

    Without these, it would look as if every plant that shakes stops.
    """

    event: Name  # the same name as in the shutdown records
    start: date
    plant: Name
    company: Name
    country: Name
    cause: Cause
    quote: Quote

    @property
    def id(self) -> str:
        return f"{self.event}, {self.plant}"

    @property
    def quotes(self) -> list[Quote]:
        return [self.quote]

    @model_validator(mode="after")
    def _check_date(self):
        if (self.start - self.quote.published).days > 1:  # one day is allowed for time zones
            raise ValueError("the quote was published before the start")
        return self


def load_kept_running(table: Path) -> list[KeptRunning]:
    with table.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    plants = []
    for number, row in enumerate(rows, start=2):
        quote = {name: row.pop(name) for name in ("url", "language", "published")}
        try:
            plants.append(KeptRunning(**row | {"quote": quote | {"text": row["quote"]}}))
        except ValidationError as error:
            raise ValueError(f"{table.name} row {number}: {error}") from error
    return plants


def load_shutdowns(folder: Path) -> list[Shutdown]:
    if not folder.is_dir():
        raise FileNotFoundError(f"there is no folder {folder}")
    records = []
    for path in sorted(folder.glob("*.json")):
        try:
            records.append(Shutdown.model_validate_json(path.read_text(encoding="utf-8")))
        except ValidationError as error:
            raise ValueError(f"{path.name}: {error}") from error
    return records


def ready_for_simulator(record: Shutdown) -> bool:
    """Only quakes with a recovery time, where the latest check by a person agrees."""
    return (
        record.cause == "earthquake" and bool(record.outcomes) and _person_check(record) == "agrees"
    )


def outcomes_table(records: Iterable[Shutdown]) -> str:
    """One row for each shutdown, as CSV text. It never holds a forecast."""
    facts = ["id", "event", "plant", "company", "country", "start", "start_precision", "cause"]
    rows = []
    for record in records:
        row = {name: getattr(record, name) for name in facts}
        quotes = list(record.evidence)
        for name in MILESTONES:
            days = record.outcomes.get(name)
            row[f"{name}_low"] = _cell(days.low) if days else ""
            row[f"{name}_high"] = _cell(days.high) if days else ""
            row[f"{name}_measures"] = days.measures if days else ""
            quotes += days.quotes if days else []
        row |= {"part_of": record.part_of or "", "person_check": _person_check(record)}
        rows.append(row | {"links": _links(quotes)})
    numbers = [f"{name}_{part}" for name in MILESTONES for part in ("low", "high", "measures")]
    return _csv([*facts, *numbers, "part_of", "person_check", "links"], rows)


def forecasts_table(records: Iterable[Shutdown]) -> str:
    """One row for each forecast, as CSV text."""
    facts = ["id", "event", "plant", "company", "start"]
    rows = [
        {name: getattr(record, name) for name in facts}
        | {
            "milestone": forecast.milestone,
            "low": _cell(forecast.low),
            "high": _cell(forecast.high),
            "made_by": forecast.made_by,
            "published": min(quote.published for quote in forecast.quotes),
            "links": _links(forecast.quotes),
        }
        for record in records
        for forecast in record.forecasts
    ]
    return _csv([*facts, "milestone", "low", "high", "made_by", "published", "links"], rows)


def _holds(pattern: re.Pattern, text: str) -> bool:
    text = unicodedata.normalize("NFKC", text)
    return bool(pattern.search(NOT_NUMBERS.sub(" ", text)))


def _person_check(record: Shutdown) -> str:
    return max(record.checks, key=lambda check: check.on).result if record.checks else "none"


def _cell(number: float | None) -> str:
    return "" if number is None else f"{number:g}"


def _links(quotes: Iterable[Quote]) -> str:
    return " ".join(sorted({quote.url for quote in quotes}))


def _csv(columns: Sequence[str], rows: Iterable[dict]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()
