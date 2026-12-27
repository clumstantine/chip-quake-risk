"""Choose the articles a person reads for the test, by drawing lots inside each language."""

import random
from collections.abc import Collection, Iterable, Mapping

from chipquake.search import in_reading_pool
from chipquake.store import Article


def choose(
    articles: Iterable[Article],
    wanted: Mapping[str, int],
    seed: int,
    leave_out: Collection[str] = (),
) -> list[Article]:
    """`leave_out` has the ids of articles someone has already looked at."""
    pool = [a for a in articles if in_reading_pool(a) and a.id not in leave_out]
    pool.sort(key=lambda article: article.id)
    rng = random.Random(seed)
    chosen = []
    for language, number in wanted.items():
        there = [article for article in pool if article.language == language]
        if len(there) < number:
            raise ValueError(f"{language}: {number} wanted, {len(there)} in the pool")
        chosen += rng.sample(there, number)
    rng.shuffle(chosen)
    return chosen
