"""Made-up quotes and shutdowns for the tests. None of them is real."""

from chipquake.record import Check, Days, Forecast, Quote, Shutdown


def quote(text="restarted after 6 days", **changes):
    example = {
        "text": text,
        "url": "https://example.com/notice",
        "language": "en",
        "published": "2026-01-31",
    }
    return Quote(**example | changes)


def days(low, high, **changes):
    return Days(**{"low": low, "high": high, "measures": "output", "quotes": [quote()]} | changes)


def forecast(low, high, **changes):
    example = {"milestone": "days_to_full", "made_by": "press", "quotes": [quote("in 3 weeks")]}
    return Forecast(**{"low": low, "high": high} | example | changes)


def agrees(**changes):
    return Check(**{"by": "student", "on": "2027-02-10", "result": "agrees"} | changes)


def shutdown(**changes):
    example = {
        "id": "2020-01-10_example_fab-1",
        "plant": "Fab 1",
        "company": "Example Chips",
        "country": "Taiwan",
        "event": "2020 example quake",
        "start": "2020-01-10",
        "start_precision": "day",
        "cause": "earthquake",
        "evidence": [quote("A quake stopped Fab 1 on 10 January 2020.")],
        "days_stopped": days(6, 6),
        "days_to_50": "Not stated",
        "days_to_90": "Not stated",
        "days_to_full": "Not stated",
    }
    return Shutdown(**example | changes)
