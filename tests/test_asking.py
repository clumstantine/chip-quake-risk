"""What the AI models are asked, and how their replies are read."""

import json
from datetime import date

import httpx
import pytest
from examples import ENGLISH, article

from chipquake.asking import NoReply, ask, memory_question, read_reply, reading_question, run
from chipquake.marking import Stop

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


def test_a_month_is_not_a_day():
    assert read_reply(reply(start="2020-01"), STORY).stops[0].start is None


def test_every_run_is_saved_whole_and_not_paid_for_twice(tmp_path):
    asked = []
    client = service([(200, reply())], asked)
    assert run({"a": "What stopped?"}, "example-1", client, tmp_path) == []
    saved = json.loads((tmp_path / "example-1" / "a.json").read_text(encoding="utf-8"))
    assert saved["question"] == "What stopped?" and saved["reply"]["model"] == "example-1-2027"
    assert saved["asked_at"] and asked[0]["temperature"] == 0
    assert run({"a": "What stopped?"}, "example-1", client, tmp_path) == []
    assert len(asked) == 1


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
