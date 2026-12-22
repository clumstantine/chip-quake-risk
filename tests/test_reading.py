"""Batches of articles for a person to read, and the answers that come back."""

import json
from datetime import date
from pathlib import Path

import pytest
from examples import ENGLISH, JAPANESE, OTHER_SITE, RAW, THIRD_SITE, A, article

from chipquake.reading import build_batch, read_answers
from chipquake.record import NOT_STATED
from chipquake.store import ArticleStore

FROM_THE_PAGE = Path(__file__).parent / "answers_from_the_page.json"
STORY = (
    ENGLISH + "A quake stopped Fab 1 on 10 January 2020.\n"
    "Production restarted after 6 days, and the plant was fully back on January 26.\n"
    "Before that, the company had expected to need at least 3 weeks. The checks took several days."
)
JAPANESE_STORY = f"{JAPANESE}\n\n１月16日に生産を再開しました。"
TRANSLATION = (
    "Fictional Semiconductor reports on the earthquake.\nProduction restarted on 16 January."
)


@pytest.fixture
def store(tmp_path):
    return ArticleStore(tmp_path / "articles")


@pytest.fixture
def story(store):
    return store.save(article(url=A, text=STORY, published="2020-01-27"), RAW)


def number(how="days", low="6", quote="restarted after 6 days", **changes):
    example = {"how": how, "low": low, "high": "", "date": "", "about": False}
    return example | {"measures": "not stated", "quote": quote} | changes


def stop(**changes):
    nothing = number(how="not stated", low="", quote="")
    example = {
        "plant": "Fab 1",
        "company": "Example Chips",
        "country": "Taiwan",
        "cause": "earthquake",
        "start_known": "day",
        "start": "2020-01-10",
        "start_month": "",
        "evidence": ["A quake stopped Fab 1 on 10 January 2020."],
        "days_stopped": number(),
        "days_to_50": nothing,
        "days_to_90": nothing,
        "days_to_full": nothing,
        "forecasts": [],
    }
    return example | changes


def answer(id, *shutdowns, **changes):
    example = {
        "article_id": id,
        "reports_shutdown": "yes",
        "published": "2020-01-27",
        "shutdowns": list(shutdowns),
        "note": "",
        "seconds": 270,
        "done": True,
        "saved_at": "2027-01-25T03:04:05Z",
    }
    return example | changes


def read_all(tmp_path, store, *answers):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(answers), encoding="utf-8")
    return read_answers(path, store)


def read(tmp_path, store, *answers):
    finished, left_out = read_all(tmp_path, store, *answers)
    assert left_out == []
    return finished


def refused(tmp_path, store, *answers):
    finished, left_out = read_all(tmp_path, store, *answers)
    assert finished == []
    return left_out


def test_the_page_never_shows_how_an_article_was_found(store, story):
    [item] = build_batch(store, [story], {})
    assert set(item) == {"id", "url", "title", "language", "published", "text", "translation"}
    assert (item["published"], item["text"], item["translation"]) == ("2020-01-27", STORY, None)


def test_a_batch_keeps_the_order_it_was_given(store, story):
    other = store.save(article(url=OTHER_SITE, text=JAPANESE_STORY), RAW)
    batch = build_batch(store, [other, story], {other: TRANSLATION})
    assert [item["id"] for item in batch] == [other, story]
    assert batch[0]["translation"] == TRANSLATION


def test_only_articles_from_the_pool_can_be_read(store):
    # A page found by naming the shutdown would make the test too easy for keyword search.
    targeted = store.save(article(url=THIRD_SITE, text=STORY, kinds=("targeted",)), RAW)
    with pytest.raises(ValueError, match=f"{targeted} isn't in the reading pool"):
        build_batch(store, [targeted], {})


def test_an_article_in_another_language_needs_a_translation_line_by_line(store):
    id = store.save(article(url=OTHER_SITE, text=JAPANESE_STORY), RAW)
    with pytest.raises(ValueError, match=f"{id} has no translation"):
        build_batch(store, [id], {})
    with pytest.raises(ValueError, match=f"{id} has 2 lines and its translation has 1"):
        build_batch(store, [id], {id: "Production restarted on 16 January."})


def test_an_answer_becomes_a_record(store, story, tmp_path):
    expected = number(how="at least", low="21", quote="expected to need at least 3 weeks")
    later = number(how="date", low="", date="2020-01-26", quote="fully back on January 26")
    forecast = expected | {"milestone": "days_to_full", "made_by": "company"}
    given = answer(story, stop(days_to_full=later, forecasts=[forecast]))
    [result] = read(tmp_path, store, given)
    assert (result.article_id, result.reports_shutdown, result.minutes) == (story, "yes", 4.5)
    [record] = result.shutdowns
    assert (record.plant, record.cause, record.start) == ("Fab 1", "earthquake", date(2020, 1, 10))
    assert str(record.days_stopped) == "6"
    assert record.days_to_50 == NOT_STATED
    assert (str(record.days_to_full), record.days_to_full.reached) == ("16", date(2020, 1, 26))
    assert [(str(made), made.made_by) for made in record.forecasts] == [("at least 21", "company")]
    assert {(quote.url, quote.published) for quote in record.quotes} == {(A, date(2020, 1, 27))}


@pytest.mark.parametrize(
    ("given", "days"),
    [
        (number("days", "6"), "6"),
        (number("between", "5", high="7"), "5 to 7"),
        (number("at least", "6"), "at least 6"),
        (number("date", "", date="2020-01-16"), "6"),
    ],
)
def test_the_four_ways_to_give_a_number(store, story, tmp_path, given, days):
    [result] = read(tmp_path, store, answer(story, stop(days_stopped=given)))
    assert str(result.shutdowns[0].days_stopped) == days


def test_a_date_after_an_unknown_start_day_is_a_range(store, story, tmp_path):
    back = number("date", "", date="2020-01-26", quote="fully back on January 26")
    unknown_day = stop(
        start_known="month",
        start_month="2020-01",
        days_stopped=number("not stated"),
        days_to_full=back,
    )
    [result] = read(tmp_path, store, answer(story, unknown_day))
    [record] = result.shutdowns
    assert (record.start, record.start_precision) == (date(2020, 1, 1), "month")
    assert str(record.days_to_full) == "0 to 25"  # it can't have come back before it stopped


def test_an_article_may_not_say_when_it_started(store, story, tmp_path):
    [result] = read(tmp_path, store, answer(story, stop(start_known="not stated", start="")))
    [record] = result.shutdowns
    assert (record.start, str(record.days_stopped)) == (NOT_STATED, "6")


def test_a_date_is_no_use_without_the_start(store, story, tmp_path):
    back = number("date", "", date="2020-01-16")
    unknown = stop(start_known="not stated", start="", days_stopped=back)
    [reason] = refused(tmp_path, store, answer(story, unknown))
    assert reason.startswith(story) and "needs the start" in reason


def test_answers_follow_the_same_rules_as_records(store, story, tmp_path):
    vague = number(low="3", quote="The checks took several days")
    for wrong, why in (
        (stop(days_stopped=vague), "days_stopped: there is no number or date"),
        (stop(days_stopped=number(low="90")), "put it in forecasts"),
        (stop(start="1989-10-17"), "1995"),
        (stop(start="2020-02-10", days_stopped=number("not stated")), "before the start"),
    ):
        [reason] = refused(tmp_path, store, answer(story, wrong))
        assert reason.startswith(f"{story}: shutdown 1: ") and why in reason


def test_a_quote_has_to_be_in_the_article(store, story, tmp_path):
    tidied = number(quote="Production resumed after 6 days")
    [reason] = refused(tmp_path, store, answer(story, stop(days_stopped=tidied)))
    assert reason.startswith(story) and reason.endswith("Production resumed after 6 days")


def test_one_wrong_answer_does_not_hide_the_others(store, story, tmp_path):
    vague = number(low="3", quote="The checks took several days")
    both_wrong = answer(story, stop(days_stopped=vague), stop(), stop(start="1989-10-17"))
    elsewhere = answer("0" * 12, stop())
    good = answer(story, stop())
    finished, left_out = read_all(tmp_path, store, good, both_wrong, elsewhere, good)
    assert [str(one.shutdowns[0].days_stopped) for one in finished] == ["6", "6"]
    assert [reason.split(": ")[:2] for reason in left_out] == [
        [story, "shutdown 1"],
        [story, "shutdown 3"],
        ["0" * 12, "this article isn't in the store"],
    ]


def test_an_empty_quote_box_is_ignored(store, story, tmp_path):
    [result] = read(tmp_path, store, answer(story, stop(evidence=["A quake stopped Fab 1", " "])))
    assert [quote.text for quote in result.shutdowns[0].evidence] == ["A quake stopped Fab 1"]


def test_a_yes_needs_a_shutdown(store, story, tmp_path):
    [reason] = refused(tmp_path, store, answer(story))
    assert "at least one shutdown" in reason


@pytest.mark.parametrize("changed_to", ["no", "can't tell", "not an article"])
def test_a_changed_mind_leaves_nothing_behind(store, story, tmp_path, changed_to):
    given = answer(story, stop(), reports_shutdown=changed_to, note="It's an advert")
    [result] = read(tmp_path, store, given)
    assert (result.reports_shutdown, result.shutdowns) == (changed_to, [])
    assert result.note == "It's an advert"


def test_an_unfinished_answer_does_not_count_and_is_named(store, story, tmp_path):
    unfinished = answer(story, stop(plant=""), done=False)
    assert refused(tmp_path, store, unfinished) == [f"{story}: not finished"]


def test_the_page_and_this_code_agree(store, story):
    """`reading_page.test.mjs` fills in the page and compares what it saves with this file."""
    [result], left_out = read_answers(FROM_THE_PAGE, store)
    assert left_out == []
    [record] = result.shutdowns
    assert (result.article_id, result.published) == (story, date(2020, 1, 28))
    assert (record.plant, record.cause) == ("Fab 1", "earthquake")
    assert (str(record.days_stopped), str(record.days_to_full)) == ("6", "16")
    assert [str(made) for made in record.forecasts] == ["at least 21"]
