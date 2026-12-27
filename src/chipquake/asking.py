"""Ask AI models what an article reports, keep every reply whole, and read the replies.

Each article is one question. A second question gives only the plant, the cause and the date, with
no article. A model that gets those right remembers the shutdown, so its reading score is flattered.

Any service that follows the common "chat completions" format works, open models included.
"""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from chipquake.marking import Stop
from chipquake.record import MILESTONES
from chipquake.store import Article, _is_in

SHAPE = """{"reports_shutdown": true or false,
 "shutdowns": [{"plant": "", "company": "",
   "cause": "earthquake, fire, power cut, flood, storm, contamination, malware or other",
   "start": "YYYY-MM-DD, or YYYY-MM if only the month is given, or null",
   "days_stopped": null or {"low": 0, "high": 0, "quote": ""},
   "days_to_50": null or the same, "days_to_90": null or the same,
   "days_to_full": null or the same}]}"""

RULES = """All days are counted from the start of the shutdown.
- days_stopped: until any production restarted.
- days_to_50, days_to_90, days_to_full: until output was back to half, 90% and all of normal.
- For an exact number, low and high are the same. For "at least 5 days", low is 5 and high is null.
- Only give what happened. If someone only expected it, use null."""

READING = f"""Does this article report that a computer-chip plant stopped or cut production \
without planning to? Answer from the article alone, not from anything else you know.

{RULES}
- Use null for anything the article doesn't state. Null is a good answer. Never guess.
- Each quote is copied from the article word for word, in its own language.

Reply with only this JSON. If no shutdown is reported, "shutdowns" is an empty list.
{SHAPE}
"""

MEMORY = f"""You'll get no article for this one. From what you remember, how long did this \
shutdown at a computer-chip plant last?

{RULES}
- Use null for anything you don't remember. Null is a good answer.
- Leave every quote empty.

Reply with only this JSON.
{SHAPE}
"""


class NoReply(Exception):
    """The model gave nothing we can use. The message says why."""


@dataclass(frozen=True)
class ModelAnswer:
    reports_shutdown: bool
    stops: list[Stop]
    unsupported: int  # numbers whose quote isn't in the article word for word


def reading_question(article: Article) -> str:
    published = f"{article.published:%Y-%m-%d}" if article.published else "not known"
    return f"{READING}\nPublished: {published}\nTitle: {article.title}\n\n{article.text}"


def memory_question(stop: Stop) -> str:
    return (
        f"{MEMORY}\nPlant: {stop.plant}\nCompany: {stop.company}\nCause: {stop.cause}\n"
        f"Start: {stop.start or 'not known'}"
    )


def read_reply(text: str, article_text: str) -> ModelAnswer:
    found = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        given = json.loads(found.group()) if found else None
    except ValueError as error:
        raise NoReply(f"the reply isn't JSON: {error}") from error
    if not isinstance(given, dict) or not isinstance(given.get("reports_shutdown"), bool):
        raise NoReply("the reply doesn't say whether there's a shutdown")
    unsupported = 0
    stops = []
    try:
        for stop in given.get("shutdowns") or []:
            numbers = {name: _span(stop.get(name)) for name in MILESTONES}
            quotes = [str(stop[name].get("quote") or "") for name in MILESTONES if numbers[name]]
            unsupported += sum(not q.strip() or not _is_in(q, article_text) for q in quotes)
            names = {name: str(stop.get(name) or "") for name in ("plant", "company", "cause")}
            stops.append(Stop(**names, start=_day(stop.get("start")), numbers=numbers))
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise NoReply(f"a shutdown in the reply breaks the rules: {error}") from error
    return ModelAnswer(given["reports_shutdown"], stops, unsupported)


def ask(question: str, model: str, client: httpx.Client) -> dict:
    """Everything the service sent back."""
    asked = {"model": model, "messages": [{"role": "user", "content": question}], "temperature": 0}
    try:
        response = client.post("chat/completions", json=asked)
        if response.is_error:
            raise NoReply(f"{response.status_code}: {response.text[:200]}")
        reply = response.json()
        if not reply["choices"][0]["message"]["content"]:
            raise NoReply("the reply is empty")
    except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
        raise NoReply(f"{type(error).__name__}: {error}") from error
    return reply


def run(questions: Mapping[str, str], model: str, client: httpx.Client, folder: Path) -> list[str]:
    """Ask every question that has no saved reply yet. Returns what went wrong."""
    folder = folder / model.replace("/", "_")
    folder.mkdir(parents=True, exist_ok=True)
    problems = []
    for id, question in questions.items():
        file = folder / f"{id}.json"
        if file.is_file() and json.loads(file.read_text(encoding="utf-8"))["question"] == question:
            continue
        try:
            reply = ask(question, model, client)
        except NoReply as error:
            problems.append(f"{id}: {error}")
            continue
        saved = {"question": question, "asked_at": datetime.now(UTC).isoformat(), "reply": reply}
        text = json.dumps(saved, ensure_ascii=False, indent=2) + "\n"
        file.write_text(text, encoding="utf-8")
    return problems


def _span(given: dict | None) -> tuple[float, float | None] | None:
    if given is None:
        return None
    low, high = given["low"], given.get("high")
    for number in (low, high):
        if number is None and number is not low:
            continue
        if isinstance(number, bool) or not isinstance(number, int | float):
            raise ValueError(f"{number!r} isn't a number of days")
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{number} can't be a number of days")
    if high is not None and high < low:
        raise ValueError("the high end is below the low end")
    return low, high


def _day(given: str | None) -> date | None:
    """A month alone can't be marked as a day, so it counts as not known."""
    if given is None or re.fullmatch(r"\d{4}-\d{2}", given):
        return None
    return date.fromisoformat(given)
