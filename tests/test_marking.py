"""Marking a reader's answers against the ones a person gave."""

from datetime import date

import pytest

from chipquake.marking import (
    Stop,
    agreement,
    difference,
    has_shutdown_word,
    mark_numbers,
    pair_up,
    spotting,
)

WORDS = {
    "en": ["shutdown", "halt"],
    "ja": ["停止"],
    "zh_hant": ["停工"],
    "zh_hans": ["停产"],
    "ko": [],
}
START = date(2020, 1, 10)


def stop(plant="Fab 1", start=START, cause="earthquake", **numbers):
    return Stop(plant=plant, company="Example Chips", start=start, cause=cause, numbers=numbers)


def test_keyword_search_reads_every_script():
    assert has_shutdown_word("A SHUTDOWN at Fab 1", "en", WORDS)
    assert has_shutdown_word("生産を停止した", "ja", WORDS)
    assert has_shutdown_word("工厂停产", "zh", WORDS) and has_shutdown_word("工廠停工", "zh", WORDS)
    assert not has_shutdown_word("Fab 1 opened", "en", WORDS)


def test_a_word_inside_another_word_does_not_count():
    assert not has_shutdown_word("a road of asphalt", "en", WORDS)
    assert has_shutdown_word("the line halted", "en", WORDS)


def test_spotting_by_hand():
    truth = {"a": True, "b": True, "c": True, "d": False, "e": False}
    said = {"a": True, "b": True, "c": False, "d": True, "e": False}
    score = spotting(truth, said)
    assert (score.precision, score.recall) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert score.f1 == pytest.approx(2 / 3)


def test_no_answer_is_a_wrong_answer():
    assert spotting({"a": True, "b": False}, {"b": False}).recall == 0
    assert spotting({"a": True, "b": False}, {"a": True}).precision == 0.5


def test_nothing_found_scores_zero_and_does_not_crash():
    assert spotting({"a": True}, {"a": False}).f1 == 0


def test_answers_about_other_articles_are_refused():
    with pytest.raises(ValueError, match="x"):
        spotting({"a": True}, {"a": True, "x": True})


def test_the_difference_between_two_readers():
    truth = {str(n): n % 2 == 0 for n in range(100)}
    wrong = {id: True for id in truth}
    low, middle, high = difference(truth, truth, wrong)
    assert middle == pytest.approx(1 - 2 / 3) and 0 < low < middle < high
    assert difference(truth, wrong, wrong) == (0, 0, 0)


def test_articles_about_one_disaster_are_drawn_together():
    truth = {str(n): n % 2 == 0 for n in range(100)}
    said = {id: is_one if int(id) < 50 else True for id, is_one in truth.items()}
    alone = difference(truth, truth, said)
    together = difference(truth, truth, said, groups={id: int(id) // 50 for id in truth})
    assert together[2] - together[0] > alone[2] - alone[0]


def test_agreement_takes_away_luck():
    assert agreement(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) == 1
    assert agreement(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"]) == 0
    assert agreement(["yes", "yes"], ["yes", "yes"]) is None  # nothing to disagree about


def test_shutdowns_are_paired_by_plant_not_by_order():
    one, two = stop("Fab 1"), stop("Fab 2")
    assert pair_up([one, two], [stop("Fab 2"), stop("Example Chips Fab 1")]) == [
        (one, stop("Example Chips Fab 1")),
        (two, stop("Fab 2")),
    ]


def test_a_shutdown_with_no_partner_is_kept():
    assert pair_up([stop("Fab 1")], []) == [(stop("Fab 1"), None)]
    other = stop("Naka", start=date(2021, 3, 19), cause="fire")
    assert pair_up([stop("Fab 1")], [other]) == [(stop("Fab 1"), None), (None, other)]


@pytest.mark.parametrize(
    ("truth", "said", "mark"),
    [
        ((6, 6), (6, 6), "right"),
        ((6, 6), (7, 7), "right"),  # a day either way, for time zones
        ((90, 90), (98, 98), "right"),  # within a tenth
        ((6, 6), (9, 9), "wrong"),
        ((12, 24), (24, 24), "right"),  # inside what the article supports
        ((12, 24), (12, 60), "wrong"),
        ((6, 6), (0, 30), "wrong"),  # a range so wide that it says nothing
        ((21, None), (21, None), "right"),
        ((21, None), (21, 21), "wrong"),  # "at least 21" isn't 21
        ((6, 6), None, "missed"),
        (None, (6, 6), "made up"),
        (None, None, "rightly left out"),
    ],
)
def test_marks_for_one_number(truth, said, mark):
    marks = mark_numbers([stop(days_to_full=truth)], [stop(days_to_full=said)])
    assert marks["days_to_full"] == {mark: 1}


def test_numbers_of_a_shutdown_that_is_not_there_are_made_up():
    assert mark_numbers([], [stop(days_stopped=(3, 3))])["days_stopped"] == {"made up": 1}
    assert mark_numbers([stop(days_stopped=(3, 3))], [])["days_stopped"] == {"missed": 1}
