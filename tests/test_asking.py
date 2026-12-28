"""What the AI models are asked, and how their replies are read."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from examples import ENGLISH, article

from chipquake.asking import (
    READING,
    NoReply,
    ask,
    memory_question,
    read_reply,
    reading_question,
    run,
)
from chipquake.marking import Stop

PERSONS_RULES = [
    "Say yes if a chip plant stopped in 1995 or later, fully or partly, because of an earthquake, "
    "fire, power cut, flood, storm, contamination or malware.",
    "A short mention counts, even with no numbers.",
    "Leave out plants that kept running. If only part of a plant stopped, answer for that part.",
    "If only some machines stopped and the plant kept making chips, it kept running.",
    "Give each named factory its own answer, and count production lines in one factory together.",
    "Copy the names of the plant and company as the article writes them.",
    "“Restarted”, “resumed”, 全面再開, 全面復工 and 전면 재가동 mean running again, "
    "not fully back.",
    "Machines being back isn't output being back.",
    "If a plant hadn't restarted by the latest day the article describes, days stopped is "
    "“at least” the days until then.",
    "If it had restarted but wasn't fully back, give full output as “at least” the days "
    "until then.",
    "If the article doesn't give the day a plant stopped, don't count days from a date.",
    "Twelve hours are 0.5, a month is 30 days, three months are 91 and six months are 182.",
    "“Within a month” is between 0 and 30",
    "Test runs don't count as a restart.",
    "“Almost back to normal” counts as everything being back.",
]
STORY = ENGLISH + "A quake stopped Fab 1 on 10 January 2020. It restarted after 6 days."
STOP = {
    "plant": "Fab 1",
    "company": "Example Chips",
    "cause": "earthquake",
    "start": "2020-01-10",
    "days_stopped": {"low": 6, "high": 6, "quote": "restarted after 6 days"},
    "days_to_50": None,
    "days_to_90": None,
    "days_to_full": None,
}


def reply(**changes):
    return json.dumps({"reports_shutdown": True, "shutdowns": [STOP | changes]})


def service(answers, asked=None):
    """Stands in for a model's service. It gives each answer once, in order."""
    waiting = iter(answers)

    def handle(request):
        if asked is not None:
            asked.append(json.loads(request.content))
        status, text = next(waiting)
        body = {"model": "example-1-2027", "choices": [{"message": {"content": text}}]}
        return httpx.Response(status, json=body if status == 200 else {"error": text})

    return httpx.Client(base_url="https://example.com/v1", transport=httpx.MockTransport(handle))


def test_the_question_holds_the_article_and_not_how_it_was_found():
    question = reading_question(article(text=STORY))
    assert STORY in question and "2020-01-20" in question
    assert "plain" not in question and "tavily" not in question


def test_the_memory_question_gives_nothing_away():
    stop = Stop(
        "Fab 1", "Example Chips", date(2020, 1, 10), "earthquake", {"days_stopped": (61, 61)}
    )
    question = memory_question(stop)
    assert "Fab 1" in question and "2020-01-10" in question and "61" not in question


def test_a_reply_becomes_shutdowns():
    answer = read_reply(reply(), STORY)
    assert answer.reports_shutdown and answer.unsupported == 0
    [stop] = answer.stops
    assert stop.numbers["days_stopped"] == (6, 6) and stop.numbers["days_to_full"] is None
    assert stop.start == date(2020, 1, 10)


def test_a_reply_wrapped_in_a_code_block_is_read():
    assert read_reply(f"Here it is:\n```json\n{reply()}\n```", STORY).reports_shutdown


def test_a_quote_that_is_not_in_the_article_is_counted():
    made_up = reply(days_stopped={"low": 6, "high": 6, "quote": "back in 6 days flat"})
    answer = read_reply(made_up, STORY)
    assert answer.unsupported == 1 and answer.stops[0].numbers["days_stopped"] == (6, 6)


@pytest.mark.parametrize(
    "text",
    [
        "I can't help with that",
        "[]",
        '{"shutdowns": []}',
        '{"reports_shutdown": "maybe", "shutdowns": []}',
        reply(days_stopped={"low": "six", "high": 6, "quote": ""}),
        reply(days_stopped={"low": -1, "high": 6, "quote": ""}),
        reply(start="last week"),
    ],
)
def test_a_reply_that_breaks_the_rules_is_refused(text):
    with pytest.raises(NoReply):
        read_reply(text, STORY)


def test_no_low_end_means_from_zero():
    """Asked for "within 7 days", some models leave the low end empty. The answer is still clear."""
    given = reply(days_stopped={"low": None, "high": 7, "quote": "restarted after 6 days"})
    assert read_reply(given, STORY).stops[0].numbers["days_stopped"] == (0, 7)


def test_no_end_at_all_is_not_a_number():
    with pytest.raises(NoReply):
        read_reply(reply(days_stopped={"low": None, "high": None, "quote": ""}), STORY)


def test_the_models_get_the_same_rules_as_the_person():
    page = (Path(__file__).parents[1] / "reading_page" / "index.html").read_text(encoding="utf-8")
    for rule in PERSONS_RULES:
        assert rule in " ".join(page.split()) and rule in " ".join(READING.split()), rule


def test_a_month_is_not_a_day():
    assert read_reply(reply(start="2020-01"), STORY).stops[0].start is None


def test_every_run_is_saved_whole_and_not_paid_for_twice(tmp_path):
    asked = []
    client = service([(200, reply())], asked)
    assert run({"a": "What stopped?"}, "example-1", client, tmp_path, {"temperature": 0}) == []
    saved = json.loads((tmp_path / "example-1" / "a.json").read_text(encoding="utf-8"))
    assert saved["question"] == "What stopped?" and saved["reply"]["model"] == "example-1-2027"
    assert saved["asked_at"] and saved["settings"] == {"temperature": 0}
    assert asked[0]["temperature"] == 0
    assert run({"a": "What stopped?"}, "example-1", client, tmp_path, {"temperature": 0}) == []
    assert len(asked) == 1


def test_nothing_extra_is_sent_unless_asked_for(tmp_path):
    """Some services refuse a temperature."""
    asked = []
    run({"a": "?"}, "example-1", service([(200, reply())], asked), tmp_path)
    assert set(asked[0]) == {"model", "messages"}


def test_changed_settings_are_asked_again(tmp_path):
    client = service([(200, "one"), (200, "two")])
    run({"a": "?"}, "example-1", client, tmp_path)
    run({"a": "?"}, "example-1", client, tmp_path, {"temperature": 0})
    saved = json.loads((tmp_path / "example-1" / "a.json").read_text(encoding="utf-8"))
    assert saved["reply"]["choices"][0]["message"]["content"] == "two"


def test_a_changed_question_is_asked_again(tmp_path):
    client = service([(200, "one"), (200, "two")])
    run({"a": "What stopped?"}, "example-1", client, tmp_path)
    run({"a": "What stopped, and when?"}, "example-1", client, tmp_path)
    saved = json.loads((tmp_path / "example-1" / "a.json").read_text(encoding="utf-8"))
    assert saved["question"] == "What stopped, and when?"


def test_one_failure_does_not_stop_the_rest(tmp_path):
    client = service([(500, "busy"), (200, reply())])
    [problem] = run({"a": "?", "b": "?"}, "maker/example-1", client, tmp_path)
    assert problem.startswith("a: 500")
    assert (tmp_path / "maker_example-1" / "b.json").is_file()


def test_an_empty_reply_is_no_reply():
    with pytest.raises(NoReply):
        ask("?", "example-1", service([(200, "")]))
