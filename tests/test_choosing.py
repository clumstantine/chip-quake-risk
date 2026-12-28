"""Which articles a person reads for the test."""

from datetime import date

import pytest
from examples import CHINESE, ENGLISH, JAPANESE, article

from chipquake.choosing import choose, near_a_shutdown


def pool():
    texts = {"en": ENGLISH, "ja": JAPANESE, "zh": CHINESE}
    return [
        article(url=f"https://example.com/{language}/{n}", text=text)
        for language, text in texts.items()
        for n in range(10)
    ]


def test_each_language_gets_its_number_and_the_draw_can_be_repeated():
    chosen = choose(pool(), {"en": 4, "ja": 2, "zh": 3}, seed=1)
    assert [sum(a.language == one for a in chosen) for one in ("en", "ja", "zh")] == [4, 2, 3]
    assert chosen == choose(reversed(pool()), {"en": 4, "ja": 2, "zh": 3}, seed=1)
    assert chosen != choose(pool(), {"en": 4, "ja": 2, "zh": 3}, seed=2)


def test_languages_are_mixed_in_the_reading_order():
    languages = [a.language for a in choose(pool(), {"en": 10, "ja": 10}, seed=1)]
    assert languages != sorted(languages)


def test_articles_already_seen_are_never_chosen():
    seen = {a.id for a in pool() if a.language == "en"} - {pool()[0].id}
    assert [a.id for a in choose(pool(), {"en": 1}, seed=1, leave_out=seen)] == [pool()[0].id]


def test_articles_found_with_shutdown_words_are_never_chosen():
    targeted = article(url="https://example.com/t", kinds=("targeted",))
    with pytest.raises(ValueError, match="en: 1 wanted, 0"):
        choose([targeted], {"en": 1}, seed=1)


WINDOWS = [
    {"plant": "Fab 1", "language": "en", "start": "2020-01-10", "end": "2020-02-20"},
    {"plant": "Fab 1", "language": "en", "start": "2018-01-10", "end": "2018-02-20"},
    {"plant": "Fab 2", "language": "en", "start": "2020-01-10", "end": "2020-02-20"},
]
TERMS = [{"plant": "Fab 1", "en": "Example Fab 1"}, {"plant": "Fab 2", "en": "Example Fab 2"}]
STOPS = {("Fab 1", "2020-01-10")}


@pytest.mark.parametrize(
    "query, day, near",
    [
        ("Example Fab 1", date(2020, 1, 20), True),
        ("Example Fab 1", date(2018, 1, 20), False),  # the same plant in a quiet time
        ("Example Fab 2", date(2020, 1, 20), False),  # another plant that kept running
        ("Example Fab 1", date(2020, 3, 20), None),  # outside every window
    ],
)
def test_only_the_dates_say_whether_a_shutdown_is_near(query, day, near):
    found = article(published=day)
    found = found.model_copy(
        update={"found_by": [found.found_by[0].model_copy(update={"query": query})]}
    )
    assert near_a_shutdown(found, WINDOWS, TERMS, STOPS) is near


def test_the_search_language_counts_and_not_the_article_language():
    """Chinese has two spellings, and a Japanese search can find an article in English."""
    windows = [{**WINDOWS[0], "language": "zh_hant"}]
    terms = [{"plant": "Fab 1", "en": "Example Fab 1", "zh_hant": "Example Chips"}]
    assert near_a_shutdown(article(), windows, terms, STOPS) is True


def test_each_group_gets_its_number():
    first = {a.id for a in pool() if a.url.endswith(("0", "1", "2"))}
    group = lambda a: (a.language, a.id in first)  # noqa: E731
    chosen = choose(pool(), {("en", True): 3, ("en", False): 1}, seed=1, group=group)
    assert sorted(a.id in first for a in chosen) == [False, True, True, True]
