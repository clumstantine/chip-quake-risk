"""Every plant whose shaking in a past quake we know: did it stop, and for how long?

This joins the shutdown records and the plants that kept running (../data) to the shaking at each
plant (data/past_shaking.csv). One row is one plant in one quake.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parents[2] / "data"
RECORDS = Path(__file__).parents[3] / "data"
# Held back only by planned power cuts days later: their records say the quake did no damage
NOT_THE_SHAKING = ("2011-03-14_renesas_ome", "2011-03-11_renesas_tsuruoka")


def load_cases() -> pd.DataFrame:
    """One row per plant and quake, with days as a range from low to high.

    - `pga` is the shaking when the plant stopped, in g, with `pga_low` and `pga_high`.
      `pga_biggest` is the hardest it shook in that run of quakes, which can come later.
    - `stop_low` to `stop_high`: days with no output. `full_low` to `full_high`: days until output
      was back to normal. A plant that kept running has 0 for all four.
    - data/limits.csv has a few limits that follow from a record but aren't numbers in it. For
      example, a plant that was still stopped on day 7 was stopped for at least 7 days.
    - An unknown day is a range too: from what must be true (a plant can't be back to normal before
      it restarts) up to infinity.
    """
    shaking = pd.read_csv(HERE / "past_shaking.csv", na_values="Not stated")
    shaking = shaking.dropna(subset=["pga_g"])
    stops = pd.read_csv(RECORDS / "shutdowns.csv").set_index("id")
    kept = pd.read_csv(RECORDS / "kept_running.csv").drop_duplicates(["event", "plant"])
    unwanted = set(stops.index[stops.part_of.notna()]) | set(NOT_THE_SHAKING)
    shaking = shaking[~shaking.record.isin(unwanted)].reset_index(drop=True)

    stopped = shaking.record != "kept running"
    days = stops.reindex(shaking.record).reset_index(drop=True)
    out = pd.DataFrame(
        {
            "event": shaking.event,
            "plant": shaking.place,
            "record": shaking.record,
            "country": days.country,
            "company": days.company,
            "start": days.start,
            "usgs_id": shaking.usgs_id,
            "stopped": stopped,
        }
    )
    first = (days.start == "2016-04-14") & shaking.other_pga_g.notna()
    out["pga"] = shaking.pga_g.where(~first, shaking.other_pga_g)
    for end in ("low", "high"):
        out[f"pga_{end}"] = shaking[f"pga_{end}"] / shaking.pga_g * out.pga
    out["pga_biggest"] = shaking.pga_g
    also = shaking[["event", "plant"]].merge(kept, how="left", on=["event", "plant"])
    for column in ("country", "company", "start"):
        out[column] = out[column].fillna(also[column])
    out["stop_low"] = days.days_stopped_low.fillna(0)
    out["stop_high"] = days.days_stopped_high.fillna(np.inf)
    steps = ["days_stopped_low", "days_to_50_low", "days_to_90_low", "days_to_full_low"]
    out["full_low"] = days[steps].max(axis=1).fillna(0)
    out["full_high"] = days.days_to_full_high.fillna(np.inf)
    limits = pd.read_csv(HERE / "limits.csv").set_index("record")
    for column in ("stop_low", "stop_high", "full_low", "full_high"):
        out[column] = out.record.map(limits[column]).fillna(out[column])
    out.loc[~stopped, ["stop_low", "stop_high", "full_low", "full_high"]] = 0.0
    return out
