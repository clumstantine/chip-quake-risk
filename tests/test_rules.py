"""The simplest way to pull a recovery time out of an article, for the AI models to beat."""

from datetime import date

import pytest

from chipquake.rules import days_by_rule


@pytest.mark.parametrize(
    ("text", "language", "days"),
    [
        ("Fab 1 restarted after 6 days.", "en", {"days_stopped": (6, 6)}),
        ("Output returned to normal in two weeks.", "en", {"days_to_full": (14, 14)}),
        ("約3週間で生産を再開した。", "ja", {"days_stopped": (21, 21)}),
        ("產線已於10天後全面恢復。", "zh", {"days_to_full": (10, 10)}),
        ("공장은 5일 만에 재가동했다.", "ko", {"days_stopped": (5, 5)}),
    ],
)
def test_a_length_of_time_beside_the_right_words(text, language, days):
    found = days_by_rule(text, language)
    assert {name: span for name, span in found.items() if span} == days


def test_a_date_is_not_a_length_of_time():
    assert not any(days_by_rule("1月16日に生産を再開しました。", "ja").values())
    assert not any(days_by_rule("1월 16일 재가동했다.", "ko").values())


def test_words_in_different_sentences_do_not_meet():
    assert not any(days_by_rule("It restarted. The fair lasts 6 days.", "en").values())


def test_the_first_one_wins():
    text = "It restarted after 6 days. An older plant restarted after 9 days."
    assert days_by_rule(text, "en")["days_stopped"] == (6, 6)


DATED = {
    "en": "A quake hit on Jan. 10. Production resumed on January 16.",
    "ja": "1月10日の地震で停止した。1月16日に生産を再開しました。",
    "zh": "1月10日發生地震。1月16日已復工。",
    "ko": "1월 10일 지진이 발생했다. 1월 16일 재가동했다.",
}


@pytest.mark.parametrize("language", DATED)
def test_two_dates_are_counted(language):
    found = days_by_rule(DATED[language], language, date(2020, 1, 20))
    assert found["days_stopped"] == (6, 6)


def test_dates_can_cross_the_new_year():
    text = "A fire broke out on December 28. Production resumed on January 3."
    assert days_by_rule(text, "en", date(2021, 1, 5))["days_stopped"] == (6, 6)


def test_a_date_after_publication_is_a_plan():
    text = "A fire broke out on January 3. Production will restart on February 8."
    assert days_by_rule(text, "en", date(2021, 1, 5))["days_stopped"] is None
