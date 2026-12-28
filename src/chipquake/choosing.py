"""Choose the articles a person reads for the test, by drawing lots inside each group."""

import random
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping

from chipquake.search import in_reading_pool
from chipquake.store import Article


def choose(
    articles: Iterable[Article],
    wanted: Mapping[Hashable, int],
    seed: int,
    leave_out: Collection[str] = (),
    group: Callable[[Article], Hashable] = lambda article: article.language,
) -> list[Article]:
    """`wanted` says how many of each group. `leave_out` has the ids of articles already seen."""
    pool = [a for a in articles if in_reading_pool(a) and a.id not in leave_out]
    pool.sort(key=lambda article: article.id)
    rng = random.Random(seed)
    chosen = []
    for one, number in wanted.items():
        there = [article for article in pool if group(article) == one]
        if len(there) < number:
            raise ValueError(f"{one}: {number} wanted, {len(there)} in the pool")
        chosen += rng.sample(there, number)
    rng.shuffle(chosen)
    return chosen


def near_a_shutdown(
    article: Article,
    windows: Iterable[Mapping[str, str]],
    terms: Iterable[Mapping[str, str]],
    stops: Collection[tuple[str, str]],
) -> bool | None:
    """Whether it was found by searching the weeks after a known shutdown. None if we can't tell.

    `stops` has the plant and first day of each known shutdown. Only dates decide, never words, so
    keyword search gets no help from how the test was made.
    """
    queries = {finding.query for finding in article.found_by if finding.kind == "plain"}
    searched = {
        (row["plant"], column) for row in terms for column, term in row.items() if term in queries
    }
    day = f"{article.published:%Y-%m-%d}" if article.published else ""
    found = [
        (window["plant"], window["start"]) in stops
        for window in windows
        if (window["plant"], window["language"]) in searched
        and window["start"] <= day <= window["end"]
    ]
    return any(found) if found else None
