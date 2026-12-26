"""The rules every shutdown record has to follow."""

import csv
import io
import json
from pathlib import Path

import pytest
from examples import agrees, days, forecast, kept_running, quote, shutdown
from pydantic import ValidationError

from chipquake.cli import main
from chipquake.record import (
    NOT_STATED,
    Check,
    Days,
    forecasts_table,
    load_kept_running,
    load_shutdowns,
    outcomes_table,
    ready_for_simulator,
)

# The reading page has its own copy of the rule about numbers, so its tests use this file too.
QUOTES = json.loads((Path(__file__).parent / "numbers_in_quotes.json").read_text(encoding="utf-8"))


def test_a_number_needs_a_quote_and_a_link():
    with pytest.raises(ValidationError):
        Days(low=6, high=6, measures="output", quotes=[])
    with pytest.raises(ValidationError):
        quote("restarted after 6 days", url="")


@pytest.mark.parametrize("url", ["example.com/notice", "ftp://example.com/notice", "https://"])
def test_a_link_has_to_be_a_web_address(url):
    with pytest.raises(ValidationError, match="web link"):
        quote(url=url)


def test_only_the_seven_causes_from_1995_on_with_short_quotes():
    for bad in ({"cause": "typhoon"}, {"start": "1994-12-31"}):
        with pytest.raises(ValidationError):
            shutdown(**bad)
    with pytest.raises(ValidationError):
        quote("6 days " + "x" * 294)


def test_not_stated_is_a_valid_answer():
    assert shutdown(days_to_50="Not stated").days_to_50 == NOT_STATED


@pytest.mark.parametrize("example", QUOTES["not numbers"])
def test_vague_words_are_not_numbers(example):
    text, language, *_ = example
    with pytest.raises(ValidationError, match="no number"):
        days(3, 5, quotes=[quote(text, language=language)])
    with pytest.raises(ValidationError, match="no number"):
        forecast(3, 5, quotes=[quote(text, language=language)])


@pytest.mark.parametrize("example", QUOTES["numbers"])
def test_numbers_and_dates_count_in_all_four_languages(example):
    text, language, *_ = example
    assert days(3, 5, quotes=[quote(text, language=language)]).low == 3


@pytest.mark.parametrize("example", QUOTES["days of the week"])
def test_a_day_of_the_week_counts_only_beside_the_date_it_means(example):
    text, language, *_ = example
    quotes = [quote(text, language=language)]
    assert days(3, 3, quotes=quotes, reached="2020-01-13").low == 3
    with pytest.raises(ValidationError, match="no number"):
        days(3, 3, quotes=quotes)


def test_a_plant_that_never_stopped_needs_no_number():
    assert days(0, 0, quotes=[quote("production was not affected")]).high == 0


def test_the_range_runs_upwards_or_has_no_top():
    with pytest.raises(ValidationError, match="below"):
        days(9, 6)
    assert days(30, None).high is None  # the source says "at least 30 days"


def test_a_forecast_cannot_pass_as_what_happened():
    early = quote("back in 3 to 6 months", published="2013-09-13")
    with pytest.raises(ValidationError, match="published on day 9"):
        shutdown(start="2013-09-04", days_to_full=days(90, 180, quotes=[early]))


def test_a_first_day_promise_cannot_hide_behind_a_low_start():
    # Said on day 0, this is a promise. Said on day 3, it's what happened.
    words = "95% of tools back within 3 days"
    on_day_0, on_day_3 = (quote(words, published=day) for day in ("2020-01-10", "2020-01-13"))
    with pytest.raises(ValidationError, match="published on day 0"):
        shutdown(days_stopped=NOT_STATED, days_to_90=days(0, 3, quotes=[on_day_0]))
    assert shutdown(days_stopped=NOT_STATED, days_to_90=days(0, 3, quotes=[on_day_3]))


def test_two_sources_that_disagree_can_share_a_range():
    first = quote("full output after 38 days", published="2020-02-19")
    second = quote("it took 60 days", published="2020-06-01")
    assert shutdown(days_to_full=days(38, 60, quotes=[first, second]))


def test_time_zones_can_make_a_quote_one_day_early_but_not_two():
    on_day_5 = quote(published="2020-01-15")
    assert shutdown(days_stopped=days(6, 6, quotes=[on_day_5]))
    with pytest.raises(ValidationError, match="published on day 5"):
        shutdown(days_stopped=days(7, 7, quotes=[on_day_5]))


def test_nothing_is_reported_before_it_starts():
    a_day_before, two_days_before = (quote(published=day) for day in ("2020-01-09", "2020-01-08"))
    on_the_day = quote(published="2020-01-10")
    nothing = {"days_stopped": NOT_STATED}
    assert shutdown(evidence=[a_day_before], **nothing)  # the time zones again
    assert shutdown(evidence=[two_days_before, on_the_day], **nothing)
    with pytest.raises(ValidationError, match="before the start"):
        shutdown(evidence=[two_days_before], **nothing)


def test_days_must_match_the_date_the_source_gives():
    with pytest.raises(ValidationError, match="77 days"):
        shutdown(start="2013-09-04", days_to_full=days(60, 60, reached="2013-11-20"))
    assert shutdown(start="2013-09-04", days_to_full=days(76, 76, reached="2013-11-20"))


def test_a_start_known_only_to_the_month_gets_a_month_of_leeway():
    september = {"start": "2013-09-01", "start_precision": "month"}
    # 20 November is 51 days after 30 September and 80 days after 1 September.
    for fits in (50, 81):
        assert shutdown(**september, days_to_full=days(fits, fits, reached="2013-11-20"))
    for too_far in (49, 82):
        with pytest.raises(ValidationError, match="51 to 80 days"):
            shutdown(**september, days_to_full=days(too_far, too_far, reached="2013-11-20"))
    with pytest.raises(ValidationError, match="first day"):
        shutdown(start="2013-09-04", start_precision="month")


def test_milestones_run_in_order():
    with pytest.raises(ValidationError, match="order"):
        shutdown(days_stopped=days(10, 10), days_to_full=days(5, 5))
    # The milestone between them has no top, so only the outer two clash.
    with pytest.raises(ValidationError, match="order"):
        shutdown(days_stopped=days(10, 10), days_to_50=days(3, None), days_to_full=days(5, 5))


def test_an_ai_cannot_sign_a_check():
    with pytest.raises(ValidationError):
        Check(by="AI", on="2027-01-20", result="agrees")


def test_only_checked_quakes_reach_the_simulator():
    assert not ready_for_simulator(shutdown(cause="earthquake", checks=[]))
    assert not ready_for_simulator(shutdown(cause="fire", checks=[agrees()]))
    assert ready_for_simulator(shutdown(cause="earthquake", checks=[agrees()]))


def test_the_latest_check_decides():
    differs = agrees(on="2027-02-20", result="differs", by="second reader")
    assert not ready_for_simulator(shutdown(checks=[differs, agrees(on="2027-02-10")]))


def test_a_quake_without_any_recovery_time_is_no_use_to_the_simulator():
    assert not ready_for_simulator(shutdown(days_stopped=NOT_STATED, checks=[agrees()]))


def test_a_record_lists_every_quote_once():
    stopped, restarted, expected = map(
        quote, ["stopped for 6 days", "restarted after 6 days", "back in 3 weeks"]
    )
    record = shutdown(
        evidence=[stopped, restarted],
        days_stopped=days(6, 6, quotes=[restarted]),
        days_to_full=days(6, None, quotes=[quote("not yet back on day 6")]),
        forecasts=[forecast(21, 21, quotes=[expected])],
    )
    assert [words.text for words in record.quotes] == [
        "stopped for 6 days",
        "restarted after 6 days",
        "not yet back on day 6",
        "back in 3 weeks",
    ]


def test_a_record_can_be_part_of_a_wider_one_but_not_of_itself():
    assert shutdown().part_of is None
    assert shutdown(part_of="2020-01-10_example_chips_taiwan").part_of
    with pytest.raises(ValidationError, match="part of itself"):
        shutdown(part_of="2020-01-10_example_fab-1")


def test_the_outcomes_table_says_which_rows_are_counted_twice():
    wide = shutdown(id="2020-01-10_example_chips_taiwan", plant="Example Chips Taiwan")
    rows = list(csv.DictReader(io.StringIO(outcomes_table([shutdown(part_of=wide.id), wide]))))
    assert [row["part_of"] for row in rows] == [wide.id, ""]


def test_a_misspelt_field_is_an_error_and_not_a_silent_gap():
    with pytest.raises(ValidationError):
        shutdown(days_to_ful=days(9, 9))


@pytest.mark.parametrize("bad", ["../secret", "Fab 1", "", "a/b"])
def test_an_id_has_to_work_as_a_file_name(bad):
    with pytest.raises(ValidationError):
        shutdown(id=bad)


def test_records_survive_being_saved_and_loaded(tmp_path):
    records = [shutdown(id=name, checks=[agrees()]) for name in ("a", "b")]
    for record in reversed(records):
        (tmp_path / f"{record.id}.json").write_text(record.model_dump_json(), encoding="utf-8")
    assert load_shutdowns(tmp_path) == records


def test_a_broken_record_is_reported_by_file_name(tmp_path):
    (tmp_path / "broken.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.json"):
        load_shutdowns(tmp_path)


def test_a_missing_folder_is_not_an_empty_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_shutdowns(tmp_path / "nowhere")


def test_the_outcomes_table_holds_outcomes_and_never_forecasts():
    record = shutdown(
        days_stopped=days(6, 6.5),
        days_to_full=days(30, None, measures="tools running"),
        forecasts=[forecast(21, 28)],
        checks=[agrees(result="differs")],
    )
    header, row = outcomes_table([record]).splitlines()
    cells = dict(zip(header.split(","), row.split(","), strict=True))
    assert cells == {
        "id": "2020-01-10_example_fab-1",
        "event": "2020 example quake",
        "plant": "Fab 1",
        "company": "Example Chips",
        "country": "Taiwan",
        "start": "2020-01-10",
        "start_precision": "day",
        "cause": "earthquake",
        "days_stopped_low": "6",
        "days_stopped_high": "6.5",
        "days_stopped_measures": "output",
        "days_to_50_low": "",
        "days_to_50_high": "",
        "days_to_50_measures": "",
        "days_to_90_low": "",
        "days_to_90_high": "",
        "days_to_90_measures": "",
        "days_to_full_low": "30",
        "days_to_full_high": "",
        "days_to_full_measures": "tools running",
        "part_of": "",
        "person_check": "differs",
        "links": "https://example.com/notice",
    }


def test_the_outcomes_table_says_when_nobody_has_checked_a_row():
    assert ",none," in outcomes_table([shutdown(checks=[])])


def test_forecasts_have_their_own_table():
    early = quote("back in 3 weeks", published="2020-01-12")
    late = quote("still 3 weeks", published="2020-01-20", url="https://example.com/later")
    table = forecasts_table([shutdown(forecasts=[forecast(21, None, quotes=[late, early])])])
    assert table == (
        "id,event,plant,company,start,milestone,low,high,made_by,published,links\n"
        "2020-01-10_example_fab-1,2020 example quake,Fab 1,Example Chips,2020-01-10,"
        "days_to_full,21,,press,2020-01-12,"
        "https://example.com/later https://example.com/notice\n"
    )


KEPT_RUNNING = (
    "event,start,plant,company,country,cause,quote,url,language,published\n"
    '2020 example quake,2020-01-10,Fab 2,Example Chips,Taiwan,earthquake,"Fab 2 ran, as usual.",'
    "https://example.com/notice,en,{published}\n"
)


def test_a_plant_that_kept_running_comes_with_a_quote(tmp_path):
    table = tmp_path / "kept_running.csv"
    table.write_text(KEPT_RUNNING.format(published="2020-01-11"), encoding="utf-8")
    [plant] = load_kept_running(table)
    assert (plant.plant, plant.event, str(plant.start)) == (
        "Fab 2",
        "2020 example quake",
        "2020-01-10",
    )
    assert plant.quotes == [quote("Fab 2 ran, as usual.", published="2020-01-11")]


def test_nobody_can_say_a_plant_kept_running_before_the_disaster():
    kept_running(quote=quote("Fab 2 ran as usual.", published="2020-01-09"))  # another time zone
    with pytest.raises(ValidationError, match="before the start"):
        kept_running(quote=quote("Fab 2 ran as usual.", published="2020-01-08"))


def test_a_bad_row_is_reported_by_its_number(tmp_path):
    table = tmp_path / "kept_running.csv"
    table.write_text(KEPT_RUNNING.format(published="last week"), encoding="utf-8")
    with pytest.raises(ValueError, match="kept_running.csv row 2"):
        load_kept_running(table)


def test_the_command_rebuilds_both_tables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data" / "shutdowns"
    folder.mkdir(parents=True)
    record = shutdown(forecasts=[forecast(21, 28)])
    (folder / f"{record.id}.json").write_text(record.model_dump_json(), encoding="utf-8")
    assert main(["tables"]) == 0
    assert Path("data/shutdowns.csv").read_text(encoding="utf-8") == outcomes_table([record])
    assert Path("data/forecasts.csv").read_text(encoding="utf-8") == forecasts_table([record])


def test_the_published_tables_match_the_records():
    records = load_shutdowns(Path("data/shutdowns"))
    assert Path("data/shutdowns.csv").read_text(encoding="utf-8") == outcomes_table(records)
    assert Path("data/forecasts.csv").read_text(encoding="utf-8") == forecasts_table(records)
