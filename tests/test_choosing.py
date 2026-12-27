"""Which articles a person reads for the test."""

import pytest
from examples import CHINESE, ENGLISH, JAPANESE, article

from chipquake.choosing import choose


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
