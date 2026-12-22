"""Search for articles in four languages, and keep what comes back in the private folder.

There are two kinds of search. A plain one uses only a plant's name and a range of dates. A targeted
one adds words such as "shutdown". The articles that people read for the test come only from plain
searches. If keywords had picked them, keyword search would look perfect.
"""

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal

import httpx

from chipquake.fetch import NoAnswer, ask, fetch_page
from chipquake.record import Model
from chipquake.store import Article, ArticleStore, is_cut_short

# Chinese is searched in both of its scripts, because plants and words are written differently.
LANGUAGES = ("en", "ja", "zh_hant", "zh_hans", "ko")
WORDS_ADDED = 3  # how many of a language's shutdown words a targeted search adds
CREDITS_FOR_A_PAGE = 1 / 5


class Query(Model):
    text: str
    language: Literal["en", "ja", "zh_hant", "zh_hans", "ko"]
    kind: Literal["plain", "targeted"]
    plant: str
    start: date
    end: date


@dataclass
class CollectReport:
    saved: int = 0  # new, readable, and not a copy
    copies: int = 0
    cut_short: int = 0  # only the first part of the page could be read
    unreadable: int = 0
    credits: float = 0
    not_run: int = 0  # searches left when the credits ran out
    problems: list[str] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return len(self.problems)


def read_rows(file: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(file.read_text(encoding="utf-8").splitlines()))


def read_words(file: Path) -> dict[str, list[str]]:
    words = {language: [] for language in LANGUAGES}
    for row in read_rows(file):
        words[row["language"]].append(row["word"])
    return words


def plain_queries(
    terms: Sequence[Mapping[str, str]], windows: Sequence[Mapping[str, str]]
) -> list[Query]:
    names = {row["plant"]: row for row in terms}
    for window in windows:
        if window["plant"] not in names:
            raise ValueError(f"there are no search terms for {window['plant']}")
    return [
        Query(text=names[window["plant"]][window["language"]], kind="plain", **window)
        for window in windows
    ]


def targeted_queries(
    terms: Sequence[Mapping[str, str]],
    words: Mapping[str, Sequence[str]],
    windows: Sequence[Mapping[str, str]],
) -> list[Query]:
    return [
        plain.model_copy(
            update={
                "kind": "targeted",
                "text": " ".join([plain.text, *words[plain.language][:WORDS_ADDED]]),
            }
        )
        for plain in plain_queries(terms, windows)
    ]


def collect(
    queries: Sequence[Query], store: ArticleStore, client: httpx.Client, max_credits: float = 200
) -> CollectReport:
    """Run the searches and save every page. One that fails is noted, and the rest carry on."""
    report = CollectReport()
    known = {article.id for article in store.all()}
    for number, query in enumerate(queries):
        if report.credits + 1 > max_credits:
            report.not_run = len(queries) - number
            break
        try:
            _, answer = ask(
                client,
                "search",
                query=query.text,
                max_results=20,
                start_date=query.start.isoformat(),
                end_date=query.end.isoformat(),
                filter_by_published_date=True,
                include_raw_content="text",
                include_usage=True,
            )
        except NoAnswer as error:
            report.problems.append(f"{query.text}: {error}")
            continue
        report.credits += answer.get("usage", {}).get("credits", 1)
        for rank, result in enumerate(answer["results"], start=1):
            _keep(result, rank, query, store, client, known, report)
    return report


def in_reading_pool(article: Article) -> bool:
    """Whether an article can be one of those people read for the test."""
    return (
        any(finding.kind == "plain" for finding in article.found_by)
        and article.status == "ok"
        and article.duplicate_of is None
        and article.published is not None
    )


def _keep(
    result: dict,
    rank: int,
    query: Query,
    store: ArticleStore,
    client: httpx.Client,
    known: set[str],
    report: CollectReport,
) -> None:
    text, raw = result.get("raw_content"), json.dumps(result, ensure_ascii=False).encode()
    if not text or is_cut_short(text):
        report.credits += CREDITS_FOR_A_PAGE
        try:
            page = fetch_page(result["url"], client)
            text, raw = page.text, page.raw
        except NoAnswer as error:
            if not text:
                report.problems.append(f"{result['url']}: {error}")
                return
    now = datetime.now(UTC)
    found = {"engine": "tavily", "kind": query.kind, "query": query.text}
    published = result.get("published_date")
    article = Article(
        url=result["url"],
        title=result.get("title") or "",
        text=text,
        published=parsedate_to_datetime(published) if published else None,
        published_from="search engine",
        fetched_at=now,
        found_by=[found | {"rank": rank, "found_at": now}],
    )
    saved = store.get(store.save(article, raw))
    if saved.id in known:
        return
    known.add(saved.id)
    if saved.status == "unreadable":
        report.unreadable += 1
    elif saved.status == "cut short":
        report.cut_short += 1
    elif saved.duplicate_of:
        report.copies += 1
    else:
        report.saved += 1
