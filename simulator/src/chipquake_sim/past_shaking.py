"""Reads the USGS map of a past quake's shaking (a ShakeMap) and looks up one place on it.

USGS publishes two files for each map: `grid.xml` has the shaking at every point of a grid, and
`uncertainty.xml` says how far off it could be. A map mixes real recordings with formulas: near a
station it follows the recording, far from one it's mostly formula, and its uncertainty grows.
So the answer is always three numbers: the map's value, and one standard deviation each way.

    shaking = read_grid("grid.xml")
    spread = read_grid("uncertainty.xml")
    pga, low, high = shaking_at(shaking, spread, lon=120.265, lat=23.117)
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPACE = "{http://earthquake.usgs.gov/eqcenter/shakemap}"
# Maps from before about 2018 spell the same units another way. The spread of ln(PGA) doesn't
# depend on the unit of PGA, so both spellings mean the same number.
PERCENT_G = {"%g", "pctg"}
LN_PGA = {"ln(g)", "ln(pctg)"}


@dataclass(frozen=True)
class Grid:
    """A map file. `values` has one layer per field, with the northernmost row first."""

    west: float
    east: float
    south: float
    north: float
    units: dict[str, str]
    values: dict[str, np.ndarray]


def read_grid(path: str | Path) -> Grid:
    """Read a grid file. Fields are found by name, because maps differ in their order."""
    root = ET.parse(path).getroot()
    spec = root.find(f"{SPACE}grid_specification").attrib
    fields = sorted(root.iter(f"{SPACE}grid_field"), key=lambda field: int(field.get("index")))
    names = [field.get("name") for field in fields]
    shape = int(spec["nlat"]), int(spec["nlon"])

    numbers = np.array(root.find(f"{SPACE}grid_data").text.split(), dtype=float)
    if numbers.size != shape[0] * shape[1] * len(names):
        rows = numbers.size / len(names)
        raise ValueError(f"{path} has {rows:g} rows, not {shape[0]} x {shape[1]}")
    table = numbers.reshape(*shape, len(names))
    return Grid(
        west=float(spec["lon_min"]),
        east=float(spec["lon_max"]),
        south=float(spec["lat_min"]),
        north=float(spec["lat_max"]),
        units={field.get("name"): field.get("units") for field in fields},
        values={name: table[..., i] for i, name in enumerate(names)},
    )


def value_at(grid: Grid, field: str, lon: float, lat: float) -> float | None:
    """The field at a place: the average of the four grid points around it, nearer ones more.

    A place off the map gives None. Its shaking was probably weak, but the map doesn't say so.
    """
    if not (grid.west <= lon <= grid.east and grid.south <= lat <= grid.north):
        return None
    values = grid.values[field]
    rows, columns = values.shape
    x = (lon - grid.west) / (grid.east - grid.west) * (columns - 1)
    y = (grid.north - lat) / (grid.north - grid.south) * (rows - 1)
    left, top = min(int(x), columns - 2), min(int(y), rows - 2)
    across, down = x - left, y - top
    upper, lower = values[top : top + 2, left : left + 2] @ (1 - across, across)
    return float(upper * (1 - down) + lower * down)


def shaking_at(
    shaking: Grid, spread: Grid, lon: float, lat: float
) -> tuple[float, float, float] | None:
    """Peak ground acceleration in g at a place: the map's value, one sd below, one sd above.

    The spread is a standard deviation of ln(PGA), so low and high are a division and a
    multiplication by the same factor.
    """
    if shaking.units["PGA"] not in PERCENT_G or spread.units["STDPGA"] not in LN_PGA:
        raise ValueError(f"unknown units: {shaking.units['PGA']}, {spread.units['STDPGA']}")
    percent = value_at(shaking, "PGA", lon, lat)
    sd = value_at(spread, "STDPGA", lon, lat)
    if percent is None or sd is None:
        return None
    pga = percent / 100
    return pga, pga * math.exp(-sd), pga * math.exp(sd)
