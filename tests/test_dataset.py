"""The records in data/ keep to the rules, and the two tables match them."""

import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from chipquake.record import (
    forecasts_table,
    load_kept_running,
    load_shutdowns,
    outcomes_table,
)
from chipquake.search import read_rows

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def records():
    return load_shutdowns(DATA / "shutdowns")


@pytest.fixture(scope="module")
def kept_running():
    return load_kept_running(DATA / "kept_running.csv")


def test_there_are_records(records):
    assert records


def test_each_record_has_its_ids_file_name(records):
    files = {path.stem for path in (DATA / "shutdowns").glob("*.json")}
    assert files == {record.id for record in records}


def test_each_id_is_the_start_and_the_plant(records):
    for record in records:
        start = f"{record.start}" if record.start_precision == "day" else f"{record.start:%Y-%m}"
        plant = re.sub("[^a-z0-9]+", "_", record.plant.lower())
        assert record.id == f"{start}_{plant}"


def test_no_plant_has_two_records_for_one_start_date(records):
    starts = Counter((record.plant, record.start) for record in records)
    assert [start for start, times in starts.items() if times > 1] == []


def test_a_plant_either_stopped_or_kept_running(records, kept_running):
    stopped = {(record.event, record.plant) for record in records}
    ran = Counter((plant.event, plant.plant) for plant in kept_running)
    assert [plant for plant, times in ran.items() if times > 1 or plant in stopped] == []


def test_a_record_inside_a_wider_one_points_to_it(records):
    """Otherwise, one fab would count twice: on its own, and again in its company's record."""
    by_id = {record.id: record for record in records}
    for record in records:
        if record.part_of:
            wide = by_id[record.part_of]
            assert (wide.event, wide.company) == (record.event, record.company), record.id
            assert wide.part_of is None, record.id


def test_a_disaster_has_one_date_and_cause_everywhere(records, kept_running):
    """Plants that stopped in the same disaster can stop on different days, but not months apart."""
    days = {}
    for row in [*records, *kept_running]:
        days.setdefault(row.event, []).append((row.start, row.cause))
    assert [
        event
        for event, rows in days.items()
        if len({cause for _, cause in rows}) > 1 or (max(rows)[0] - min(rows)[0]).days > 31
    ] == []


def test_a_plant_has_one_company_and_country_everywhere(records, kept_running):
    plants = [(row.plant, row.company, row.country) for row in [*records, *kept_running]]
    plants += [
        (row["plant"], row["company"], row["country"])
        for row in read_rows(DATA / "search_terms.csv")
    ]
    names = Counter(plant for plant, _, _ in set(plants))
    assert [name for name, times in names.items() if times > 1] == []


def test_the_tables_are_up_to_date(records):
    outcomes = (DATA / "shutdowns.csv").read_text(encoding="utf-8")
    forecasts = (DATA / "forecasts.csv").read_text(encoding="utf-8")
    assert (outcomes, forecasts) == (outcomes_table(records), forecasts_table(records))


def test_the_shutdown_words_are_still_the_ones_that_were_locked():
    """The list was locked before anyone read the test articles, so it can't be made to fit them."""
    words = (DATA / "shutdown_words.csv").read_text(encoding="utf-8")
    locked = "dbb41c5b6cbbd460cdb1d48cff4f72fca8b322a8364149eefe13ea1aa0b1de2d"
    assert sha256(words.encode()).hexdigest() == locked
