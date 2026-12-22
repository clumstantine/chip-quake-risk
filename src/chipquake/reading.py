"""Make batches of articles for a person to read, and read back what they answered.

The reading page (`reading_page/index.html`) shows a batch and saves each answer as it's typed.
Answers follow the same rules as the records in the dataset, so a number without a quote, or a
forecast taken for what happened, is refused here too.
"""

import json
from calendar import monthrange
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from chipquake.record import MILESTONES, NOT_STATED, Model, NumberOfDays, Shutdown
from chipquake.search import in_reading_pool
from chipquake.store import Article, ArticleStore


class Reading(Shutdown):
    """A shutdown as one article tells it. The article may not say when it started."""

    start: Annotated[date, Field(ge=date(1995, 1, 1))] | Literal["Not stated"]

    @model_validator(mode="after")
    def _check_dates(self):
        return self if self.start == NOT_STATED else super()._check_dates()


class Answer(Model):
    """What one person says one article reports."""

    article_id: str
    reports_shutdown: Literal["yes", "no", "can't tell", "not an article"]
    published: date  # the person can correct the date we had
    shutdowns: list[Reading]
    note: str
    minutes: NumberOfDays
    saved_at: AwareDatetime

    @model_validator(mode="after")
    def _check_shutdowns(self):
        if self.reports_shutdown == "yes" and not self.shutdowns:
            raise ValueError("an article that reports a shutdown needs at least one shutdown")
        return self


def build_batch(
    store: ArticleStore, ids: Iterable[str], translations: Mapping[str, str]
) -> list[dict]:
    """The articles as the reading page needs them, with nothing about how each was found."""
    return [_item(store.get(id), translations.get(id)) for id in ids]


def read_answers(path: Path, store: ArticleStore) -> tuple[list[Answer], list[str]]:
    """The answers in a file that the reading page saved, and why each of the others is left out."""
    finished, left_out = [], []
    for given in json.loads(path.read_text(encoding="utf-8")):
        answer = _answer(given, store)
        if isinstance(answer, Answer):
            finished.append(answer)
        else:
            left_out += [f"{given['article_id']}: {problem}" for problem in answer]
    return finished, left_out


def _item(article: Article, translation: str | None) -> dict:
    if not in_reading_pool(article):
        raise ValueError(f"{article.id} isn't in the reading pool")
    if article.language != "en":
        if translation is None:
            raise ValueError(f"{article.id} has no translation")
        lines, translated = _lines(article.text), _lines(translation)
        if lines != translated:  # the page puts each line beside its translation
            raise ValueError(f"{article.id} has {lines} lines and its translation has {translated}")
    return {
        "id": article.id,
        "url": article.url,
        "title": article.title,
        "language": article.language,
        "published": f"{article.published:%Y-%m-%d}",
        "text": article.text,
        "translation": translation,
    }


def _lines(text: str) -> int:
    return sum(bool(line.strip()) for line in text.split("\n"))


def _answer(given: dict, store: ArticleStore) -> Answer | list[str]:
    """The answer, or everything that's wrong with it."""
    if not given["done"]:
        return ["not finished"]
    try:
        article = store.get(given["article_id"])
    except FileNotFoundError:
        return ["this article isn't in the store"]
    source = {"url": article.url, "language": article.language, "published": given["published"]}
    # Someone who changes a yes to a no leaves the old details behind.
    stops = given["shutdowns"] if given["reports_shutdown"] == "yes" else []
    readings, problems = [], []
    for n, stop in enumerate(stops, 1):
        try:
            readings.append(_reading(f"{article.id}-{n}", stop, source))
            missing = store.missing_quotes(readings[-1])
            wrong = [f"this isn't in the article word for word: {quote.text}" for quote in missing]
        except ValueError as error:
            wrong = _reasons(error)
        problems += [f"shutdown {n}: {reason}" for reason in wrong]
    if problems:
        return problems
    same = ("article_id", "reports_shutdown", "published", "note", "saved_at")
    try:
        return Answer(
            shutdowns=readings,
            minutes=given["seconds"] / 60,
            **{name: given[name] for name in same},
        )
    except ValidationError as error:
        return _reasons(error)


def _reasons(error: ValueError) -> list[str]:
    if not isinstance(error, ValidationError):
        return [str(error)]
    # A number that breaks a rule isn't "Not stated" either, but saying so doesn't help.
    wrong = [one for one in error.errors() if one.get("ctx", {}).get("expected") != "'Not stated'"]
    reasons = [": ".join([*map(str, one["loc"][:1]), one["msg"]]) for one in wrong]
    return list(dict.fromkeys(reason.replace("Value error, ", "") for reason in reasons))


def _reading(id: str, given: dict, source: dict) -> Reading:
    first = last = None  # the days on which it can have started
    if given["start_known"] == "day":
        first = last = date.fromisoformat(given["start"])
    if given["start_known"] == "month":
        first = date.fromisoformat(f"{given['start_month']}-01")
        last = first.replace(day=monthrange(first.year, first.month)[1])

    def number(given: dict) -> dict:
        found = {"quotes": [source | {"text": given["quote"]}]}
        if given["how"] != "date":
            low = given["low"]
            high = {"days": low, "between": given["high"], "at least": None}[given["how"]]
            return found | {"low": low, "high": high}
        if first is None:
            raise ValueError("a date needs the start too, to count the days")
        reached = date.fromisoformat(given["date"])
        low, high = max(0, (reached - last).days), (reached - first).days
        return found | {"low": low, "high": high, "reached": reached}

    def outcome(given: dict) -> dict | str:
        if given["how"] == "not stated":
            return NOT_STATED
        return number(given) | {"about": given["about"], "measures": given["measures"]}

    def forecast(given: dict) -> dict:
        expected = number(given) | {"milestone": given["milestone"], "made_by": given["made_by"]}
        expected.pop("reached", None)  # it hasn't happened yet
        return expected

    return Reading(
        id=id,
        event=NOT_STATED,  # the page doesn't ask which disaster it was
        start=first or NOT_STATED,
        start_precision="month" if given["start_known"] == "month" else "day",
        evidence=[source | {"text": text} for text in given["evidence"] if text.strip()],
        forecasts=[forecast(made) for made in given["forecasts"]],
        **{name: outcome(given[name]) for name in MILESTONES},
        **{name: given[name] for name in ("plant", "company", "country", "cause")},
    )
