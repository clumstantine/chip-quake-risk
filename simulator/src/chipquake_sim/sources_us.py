"""Reads the US Geological Survey's own national quake model (2023) into `Ruptures`.

The files are written for USGS's program nshmp-haz, not for OpenQuake, so we lay out the quakes
ourselves, by the rules in its code (https://code.usgs.gov/ghsc/nshmp/nshmp-lib). The model is
folders of rival views. `source-tree.json` lists views of which one is true, `source-group.json`
lists things that all happen, and folders without either also all happen. At the end of each path
is one of four things:
- a map of background quakes, which could start in any 0.1 degree square
- one or more named faults, each with its possible sizes
- the plate boundary, broken whole or in part
- every way the joined-up faults of the western US could break together

There are thousands of paths. We average the rates over all of them, except for the few choices in
`REGIONS` that change the answer most. Those stay apart as branches, to show a range.
"""

from __future__ import annotations

import json
import tarfile
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

from .parts import ANY_BRANCH, KINDS, PER_QUAKE, PER_SITE, Ruptures
from .sources_oq import merge_alike

VERSION = "6.2.0"
COMMIT = "a69e117bcde015368be1a6752773f32ffa1b968c"
ARCHIVE = f"https://code.usgs.gov/api/v4/projects/6063/repository/archive.tar.gz?sha={COMMIT}"
SAVED_AS = f"nshm-conus-{VERSION}.tar.gz"

# What to read for each region, and which rival views to keep apart, with USGS's own weights.
# Texas and Ohio: how often quakes strike the eastern US, and how fast big ones get rarer.
# Oregon: how deep a plate-boundary quake breaks, which decides how close to the plant it gets.
# Arizona: USGS only gives the average of its views of the western US, so there is no range.
HOW_OFTEN = {"R1": 0.13, "R2": 0.74, "R3": 0.13}
REGIONS = {
    "arizona": (("active-crust", "stable-crust"), {"average": 1.0}),
    "texas": (("stable-crust",), HOW_OFTEN),
    "ohio": (("stable-crust",), HOW_OFTEN),
    "oregon": (("active-crust", "subduction"), {"bottom": 0.3, "middle": 0.5, "top": 0.2}),
}
TREES = {"source-tree.json": "weight", "source-group.json": "scale"}
NOT_SOURCES = ("features", "grid-data")
KM_PER_DEGREE = np.pi / 180 * 6371.0072
FAULT_STEP, PLATE_STEP = 1.0, 5.0  # km between the points that stand for a surface, as USGS does
LONGEST = 500.0  # km. No background quake breaks further than this
SQUARE = 0.1  # degrees, the size of a square of background quakes
AT_A_TIME = 50_000  # breaks of the western faults, to keep memory low
# USGS's three ways for a background quake to move: column of its share, slope, direction of slip
MOVES = {
    "STRIKE_SLIP": ("ss_wt", 90.0, 0.0),
    "REVERSE": ("r_wt", 50.0, 90.0),
    "NORMAL": ("n_wt", 50.0, -90.0),
}


def download(folder: Path) -> Path:
    """Fetches the exact version we use (32 MB) and unpacks its quake sources into `folder`.

    USGS's site can refuse programs like this one. Then save the file with a browser first.
    """
    saved = Path(folder) / SAVED_AS
    if not saved.exists():
        try:
            with urllib.request.urlopen(ARCHIVE, timeout=300) as answer:
                saved.write_bytes(answer.read())
        except urllib.error.HTTPError as error:
            raise OSError(
                f"USGS's site said no ({error.code}). Open {ARCHIVE} in a browser, "
                f"save the file as {saved}, and run this again"
            ) from error
    with tarfile.open(saved) as archive:
        for item in archive:
            _, _, item.name = item.name.partition("/")  # drop the outer folder
            if item.name.startswith(("active-crust/", "stable-crust/", "subduction/")):
                archive.extract(item, folder, filter="data")
    return Path(folder)


def read_nshm(
    folder: Path,
    region: str,
    sites: Sequence[tuple[str, float, float]],
    *,
    reach_km: float,
    min_mag: float = 5.0,
    alike: float = 0.05,
) -> Ruptures:
    """Every quake of at least `min_mag` that breaks ground within `reach_km` of any site.

    Quakes of one size that are about as far from every site (within `alike`, so 5%) are merged:
    see `merge_alike`. 0 keeps every quake.
    """
    if region not in REGIONS:
        raise ValueError(f"{region} isn't in the US model")
    parts, branches = REGIONS[region]
    rng = np.random.default_rng(0)  # always the same, so that everyone gets the same quakes
    names, tables = [], []
    for part in parts:
        for kind, name, quakes in _all_quakes(
            Path(folder) / part, sites, list(branches), min_mag, reach_km
        ):
            quakes = {k: v[(quakes["rrup"] <= reach_km).any(axis=1)] for k, v in quakes.items()}
            if not len(quakes["rate"]):
                continue
            quakes = merge_alike(quakes, alike, rng) if alike else quakes
            names = names if name in names else [*names, name]
            same = np.ones(len(quakes["rate"]), int)
            labels = {"kind": KINDS.index(kind) * same, "source": names.index(name) * same}
            tables.append(quakes | labels)
    empty = {k: np.empty(0) for k in PER_QUAKE} | {k: np.empty((0, len(sites))) for k in PER_SITE}
    joined = {k: np.concatenate([t[k] for t in tables]) if tables else empty[k] for k in empty}
    weights = np.array([*branches.values(), 1.0])  # the 1 at the end is for ANY_BRANCH, which is -1
    # The rates so far are averages over all views. Undo that for the views that we keep apart
    joined["rate"] = joined["rate"] / weights[joined["branch"].astype(int)]
    for whole in ("kind", "branch", "source"):
        joined[whole] = joined[whole].astype(int)
    ids = tuple(name for name, _, _ in sites)
    return Ruptures(region, ids, tuple(branches.values()), tuple(names), **joined)


def _all_quakes(part: Path, sites, branches, min_mag, reach_km) -> Iterator[tuple[str, str, dict]]:
    """The kind, the source's name, and the quakes. One source can come in several goes."""
    near = sites, reach_km
    squares = defaultdict(list)  # background maps are added up before we lay out their quakes
    for name, path, weight, leaf in _leaves(part, part.name):
        sort = path[1]
        kind = sort if sort in KINDS else "crust"
        if (leaf / "ruptures.csv").exists():
            yield kind, name, _joined_faults(leaf, sites, min_mag, weight)
        elif sort in ("fault", "interface"):
            yield from (
                (kind, name, q) for q in _faults(leaf, path, weight, sites, branches, min_mag)
            )
        else:
            for branch, table in _background(leaf, path, weight, near, branches, min_mag):
                squares[kind, name, sort, branch].append(table)
    for (kind, name, sort, branch), tables in squares.items():
        where = [c for c in tables[0].columns if isinstance(c, str)]
        table = pd.concat(tables).groupby(where, as_index=False).sum()
        rules = _read(part / sort / f"{sort}-config.json")
        yield from ((kind, name, q) for q in _point_quakes(table, branch, rules, sites))


# ---- the folders of rival views


def _read(file: Path):
    return json.loads(file.read_text("utf-8"))


def _nearest(folder: Path, name: str) -> Path | None:
    """The file or folder called `name` that applies here: the one closest up the tree."""
    found = (up / name for up in (folder, *folder.parents) if (up / name).exists())
    return next(found, None)


def _leaves(folder: Path, name: str, path=(), weight=1.0) -> Iterator[tuple]:
    """Every end of the tree under `folder`: the source's name, the path there, and its weight."""
    path = path or (folder.name,)
    for file, key in TREES.items():
        if (folder / file).exists():
            for choice in _read(folder / file):
                if choice["id"] is not None:  # USGS's name for "nothing happens"
                    here, share = choice["id"], choice.get(key, 1.0)
                    yield from _leaves(folder / here, name, (*path, here), weight * share)
            return
    if any(folder.glob("rupture-set*.json")) or any(folder.glob("c*-set.json")):
        yield name, path, weight, folder
    elif any(folder.glob("*.geojson")) and len(path) > 2:  # a zone. Shorter paths are only maps
        yield name, path, weight, folder
    else:
        for below in sorted(p for p in folder.iterdir() if p.is_dir()):
            if below.name not in NOT_SOURCES:
                yield from _leaves(below, f"{name}/{below.name}", (*path, below.name), weight)


@lru_cache(maxsize=16)
def _features(folder: Path) -> dict[int, dict]:
    """The shapes on the map that apply here, by their number."""
    shapes = map(_read, sorted(_nearest(folder, "features").glob("*.geojson")))
    return {one["id"]: one for one in shapes}


def _sizes(leaf: Path, source: dict, path, branches, min_mag) -> Iterator[tuple]:
    """How often each size of quake happens: branch, whether it is one exact size, sizes, rates."""
    tree = source["mfd-tree"]
    if isinstance(tree, str):
        tree = _read(_nearest(leaf, "mfd-map.json"))[tree]
    file = _nearest(leaf, "rate-tree.json")
    given = sum(r["weight"] * (r["value"] or 0) for r in _read(file)) if file else None
    if "rate" in source:  # a zone's rates are in its table of squares, so here each counts as 1
        given = 1.0
    for choice in tree:
        value, weight = choice["value"], choice["weight"]
        if value["type"] == "SINGLE":
            sizes = np.array([value["m"]])
            rate = value.get("rate", given)
            if rate is None:
                raise ValueError(f"no rate for the quakes in {leaf}")
            rates = np.array([weight * rate])
        elif value["type"] == "GR":  # each step up in size makes quakes rarer by the same factor
            step = value["Δm"]
            sizes = np.arange(value["mMin"] + step / 2, value["mMax"], step)
            most = 10 ** value["a"] if "a" in value else given
            rates = weight * most * 10 ** (-value["b"] * sizes)
        else:  # the rates are in the table of squares
            sizes = np.array(value["magnitudes"])
            rates = np.full(len(sizes), weight)
        labels = (*path, *choice["id"].split(":"))
        branch = next((i for i, b in enumerate(branches) if b in labels), ANY_BRANCH)
        keep = sizes >= min_mag
        yield branch, value["type"] == "SINGLE", np.round(sizes[keep], 4), rates[keep]


# ---- background quakes


def _background(
    leaf: Path, path, weight, near, branches, min_mag
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Rates for each square (rows) and size (columns named by a number), for each branch."""
    file = leaf / "rupture-sets.json"
    if file.exists():
        sets = [s | {"area": _features(leaf)[s["feature"]]} for s in _read(file)]
    else:  # a zone keeps everything in one file
        zone = _read(next(leaf.glob("*.geojson")))
        sets = [zone["properties"] | {"area": zone}]
    for one in sets:
        table = _squares(leaf, one, near)
        where = [c for c in table if c not in ("rate", "pdf") and not c[0].isdigit()]
        totals = defaultdict(dict)
        for branch, _, sizes, rates in _sizes(leaf, one, path, branches, min_mag):
            for size, rate in zip(sizes, rates * weight, strict=True):
                totals[branch][size] = totals[branch].get(size, 0.0) + rate
        for branch, by_size in totals.items():
            sizes = np.array(list(by_size))
            if "grid-mfds" in one:
                rates = table[[f"{size:.2f}" for size in sizes]].to_numpy()
            else:
                rates = table[["pdf" if "pdf" in table else "rate"]].to_numpy()
            rates = pd.DataFrame(rates * np.array(list(by_size.values())), columns=sizes)
            yield branch, pd.concat([table[where], rates], axis=1)


def _squares(leaf: Path, one: dict, near) -> pd.DataFrame:
    """The squares inside one area of the map, and near enough to a site: (sites, reach in km)."""
    name = next(one[k] for k in ("spatial-pdf", "grid-mfds", "rate") if k in one)
    shared = _nearest(leaf, "grid-data")
    file = leaf / name if (leaf / name).exists() else shared / name
    table = _csv(file.resolve())
    area = shape(one["area"]["geometry"])
    inside = shapely.contains_xy(area, table["lon"].to_numpy(), table["lat"].to_numpy())
    sites, reach_km = near
    away = np.min([np.hypot(*_offset(table["lon"], table["lat"], site)) for site in sites], axis=0)
    return table[inside & (away < reach_km + LONGEST / 2)].reset_index(drop=True)


@lru_cache(maxsize=16)
def _csv(file: Path) -> pd.DataFrame:
    return pd.read_csv(file)


def _point_quakes(table, branch, rules, sites) -> Iterator[dict]:
    """Quakes that start in squares, with no known fault, and so with no known direction."""
    table = _cut_up(table, rules, sites)
    sizes = [c for c in table if not isinstance(c, str)]
    shares = {way["id"]: way["weight"] for way in rules["focal-mech-tree"]}
    away = np.column_stack([np.hypot(*_offset(table["lon"], table["lat"], s)) for s in sites])
    for move, (column, dip, rake) in MOVES.items():
        share = table[column].to_numpy() if column in table else shares.get(move, 0.0)
        for size in sizes:
            rate = share * table[size].to_numpy()
            top = table["depth"].to_numpy() if "depth" in table else _top(size, rules)
            for under in (False,) if dip == 90 else (False, True):  # half slope towards the site
                quakes = _one_size(away, size, top, dip, under, rules)
                full = dict(rate=rate if dip == 90 else rate / 2, mag=size, rake=rake, dip=dip)
                full |= dict(hypo_lon=table["lon"], hypo_lat=table["lat"], branch=branch)
                full = {k: np.array(np.broadcast_to(v, len(away)), float) for k, v in full.items()}
                yield {k: v[full["rate"] > 0] for k, v in (full | quakes).items()}


def _cut_up(table: pd.DataFrame, rules: dict, sites) -> pd.DataFrame:
    """Cuts squares near a site into smaller ones, because there every kilometre counts."""
    limit, pieces = rules.get("smoothing-limit", 0.0), rules.get("smoothing-density", 1)
    away = [np.hypot(*_offset(table["lon"], table["lat"], site)) for site in sites]
    near = np.min(away, axis=0) < limit
    steps = SQUARE * ((np.arange(pieces) + 0.5) / pieces - 0.5)
    east, north = (steps[i].ravel() for i in np.indices((pieces, pieces)))
    small = table[near].loc[table.index[near].repeat(pieces**2)]
    small["lon"] += np.tile(east, near.sum())
    small["lat"] += np.tile(north, near.sum())
    rates = [c for c in table if not isinstance(c, str)]
    small[rates] /= pieces**2
    return pd.concat([table[~near], small], ignore_index=True)


def _top(size: float, rules: dict) -> float:
    """How deep the top of a background quake is."""
    for one in rules["grid-depth-map"].values():
        if one["mMin"] <= size < one["mMax"]:
            (only,) = one["depth-tree"]
            return only["value"]
    raise ValueError(f"no depth for magnitude {size}")


def _one_size(away: np.ndarray, size, top, dip: float, under: bool, rules: dict) -> dict:
    """Distances from (squares, sites) to quakes of one size, by USGS's rules of thumb.

    `away` is how far the square is. Nobody knows which way the break points, so its nearest side
    is taken at the average distance over all directions. `under` means that it slopes down
    towards the site, and so partly lies under it.
    """
    slope = np.radians(dip)
    room = (rules["max-depth"] - top) / np.sin(slope) if "max-depth" in rules else np.inf
    length, width = _patch(size, min(room, rules.get("max-width", np.inf)), rules)
    rjb = average_distance(away, length) if size >= 6 else away
    top = np.broadcast_to(top, len(away))[:, None]
    bottom = top + width * np.sin(slope)
    across = width * np.cos(slope)
    rrup, rx = np.hypot(rjb, top), -rjb
    if under:
        turn = bottom * np.tan(slope)  # nearer than this, the nearest point is on the slope itself
        above = np.minimum(np.hypot(across, top), bottom * np.cos(slope))
        on_slope = above + (bottom / np.cos(slope) - above) * rjb / turn
        rrup, rx = np.where(rjb > turn, np.hypot(rjb, bottom), on_slope), rjb + across
    middle = (top + bottom) / 2
    rhypo = np.maximum(np.hypot(away, middle), rrup)
    alone = dict(ztor=top[:, 0], width=np.full(len(away), width), hypo_depth=middle[:, 0])
    return alone | dict(rrup=rrup, rjb=rjb, rx=rx, ry0=np.zeros_like(rjb), rhypo=rhypo)


def _patch(size: float, widest: float, rules: dict) -> tuple[float, float]:
    """Length and width of the break, by the rule the model names. Lengths are for the distance."""
    rule = rules["rupture-scaling"]
    if rule == "NSHM_POINT_WC94_LENGTH":
        length = 10 ** (0.69 * size - 3.22)
        return length, min(widest, length / 1.5)
    if rule == "NSHM_SUB_GEOMAT_LENGTH":
        return _plate_length(size), widest
    if rule == "NSHM_SOMERVILLE":
        area = 10 ** (size - 4.366)
        # USGS's distances for this rule are a table, made for breaks 1.617 times as long as wide
        # and at most 20 km wide. We worked those two numbers out from the table
        return area / min(np.sqrt(area / 1.617), 20.0), min(widest, np.sqrt(area))
    raise ValueError(f"no such rule: {rule}")


def _plate_length(size: float) -> float:
    return 10 ** ((size - 4.94) / 1.39)


def average_distance(away: np.ndarray, length: float, angles: int = 90) -> np.ndarray:
    """How far a line of `length` km is, on average, if it could point any way.

    `away` is the distance to its middle.
    """
    angle = (np.arange(angles) + 0.5) / angles * np.pi / 2
    past_end = np.maximum(away[..., None] * np.cos(angle) - length / 2, 0)
    return np.hypot(past_end, away[..., None] * np.sin(angle)).mean(axis=-1)


# ---- faults and the plate boundary


def _faults(leaf: Path, path, weight, sites, branches, min_mag) -> Iterator[dict]:
    """Quakes on named faults. In a cluster several faults break within days of each other. We
    treat them as separate quakes, each as often as the cluster."""
    cluster = leaf / "cluster-set.json"
    sources = (
        _read(cluster)["rupture-sets"] if cluster.exists() else [_read(leaf / "rupture-set.json")]
    )
    plate = path[1] == "interface"
    config = _read(_nearest(leaf, "mfd-config.json"))
    for source in sources:
        surface, facts = _surface_of(leaf, source, PLATE_STEP if plate else FAULT_STEP)
        for branch, exact, sizes, rates in _sizes(leaf, source, path, branches, min_mag):
            if exact:
                sizes, rates = _unsure(sizes[0], rates[0], config)
            for size, rate in zip(sizes, rates * weight, strict=True):
                if rate <= 0:
                    continue
                length = _plate_length(size) if plate else 10 ** (0.69 * size - 3.22)
                spots = [surface] if exact else _slide(surface, length, facts["step"])
                quakes = [_measure(spot, facts["towards"], sites) for spot in spots]
                quakes = {k: np.array([q[k] for q in quakes]) for k in quakes[0]}
                same = dict(rate=rate / len(spots), mag=size, branch=branch)
                same |= {k: facts[k] for k in ("rake", "dip", "width")}
                yield quakes | {k: np.full(len(spots), v, float) for k, v in same.items()}


def _surface_of(leaf: Path, source: dict, step: float) -> tuple[np.ndarray, dict]:
    """Points all over a fault, as (lon, lat, depth) by row down and column along, and its facts."""
    pieces = [_features(leaf)[i] for i in source.get("sections", [source["id"]])]
    facts = pieces[0]["properties"] | source.get("properties", {})
    if pieces[0]["geometry"]["type"] == "MultiLineString":  # top and bottom edge, with depths
        edges = [np.concatenate(e) for e in zip(*(p["geometry"]["coordinates"] for p in pieces),
                                                strict=True)]  # fmt: skip
        towards = _heading(edges[0]) + 90
        surface = _mesh(*edges, step)
        down = np.hypot(*_offset(*surface[:2, 0], surface[:2, -1])), np.ptp(surface[2], axis=0)
        width, dip = np.hypot(*down).mean(), np.degrees(np.arctan2(down[1], down[0])).mean()
        return surface, dict(step=step, towards=towards, rake=90.0, dip=dip, width=width)
    trace = np.concatenate([p["geometry"]["coordinates"] for p in pieces])
    towards = facts.get("dip-direction", _heading(trace) + 90)
    top, dip = facts["upper-depth"], facts["dip"]
    width = facts.get("width", (facts["lower-depth"] - top) / np.sin(np.radians(dip)))
    surface = _mesh(*_edges(trace, top, dip, width, towards), step)
    return surface, dict(step=step, towards=towards, rake=facts["rake"], dip=dip, width=width)


def _heading(trace: np.ndarray) -> float:
    """Which way a line runs, end to end, in degrees clockwise from north."""
    east, north = _offset(*trace[-1][:2], trace[0][:2])
    return float(np.degrees(np.arctan2(east, north)))


def _edges(trace, top: float, dip: float, width: float, towards: float) -> tuple:
    """The top and bottom edge of a fault, from its line on the map."""
    lon, lat = np.asarray(trace, float)[:, :2].T
    across = width * np.cos(np.radians(dip)) / KM_PER_DEGREE
    east = across * np.sin(np.radians(towards)) / np.cos(np.radians(lat))
    north = across * np.cos(np.radians(towards))
    bottom = np.full(len(lon), top + width * np.sin(np.radians(dip)))
    upper = np.column_stack([lon, lat, np.full(len(lon), top)])
    return upper, np.column_stack([lon + east, lat + north, bottom])


def _mesh(upper: np.ndarray, lower: np.ndarray, step: float) -> np.ndarray:
    """Points about `step` km apart between two edges: (lon, lat, depth) by row and column."""

    def along(edge):
        east, north = _offset(edge[1:, 0], edge[1:, 1], edge[:-1].T)
        return np.insert(np.cumsum(np.hypot(east, north)), 0, 0.0)

    columns = int(np.ceil(along(upper)[-1] / step)) + 1
    even = [np.column_stack([np.interp(np.linspace(0, km[-1], columns), km, values)
                             for values in edge.T])
            for edge in map(np.asarray, (upper, lower)) for km in [along(edge)]]  # fmt: skip
    flat = np.hypot(*_offset(*even[1][:, :2].T, even[0][:, :2].T))
    down = np.hypot(flat, even[1][:, 2] - even[0][:, 2]).max()
    share = np.linspace(0, 1, int(np.ceil(down / step)) + 1)[:, None]
    return np.stack(
        [a * (1 - share) + b * share for a, b in zip(*(e.T for e in even), strict=True)]
    )


def _slide(surface: np.ndarray, length: float, step: float) -> list[np.ndarray]:
    """All the places along the fault where a break of this length fits."""
    columns = surface.shape[2]
    wide = min(columns, int(round(length / step)) + 1)
    return [surface[:, :, i : i + wide] for i in range(columns - wide + 1)]


def _unsure(size: float, rate: float, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Spreads one size over a few, as USGS does, because nobody knows it exactly.

    The spread keeps the energy the fault lets go each year, so bigger quakes are rarer.
    """
    sizes, shares = np.array([size]), np.ones(1)
    if config["epistemic-tree"]:  # USGS's experts could have the size wrong
        sizes = size + np.array([way["value"] for way in config["epistemic-tree"]])
        shares = np.array([way["weight"] for way in config["epistemic-tree"]])
    if config["aleatory-properties"]:  # and no two quakes on a fault are the same
        bell = config["aleatory-properties"]
        steps = np.linspace(-bell["nσ"], bell["nσ"], bell["size"])
        chance = np.exp(-(steps**2) / 2)
        spread = sizes[:, None] + bell["σ"] * steps
        # each guess at the size has to keep the energy by itself
        chance = chance / (chance * 10 ** (1.5 * (spread - sizes[:, None]))).sum(axis=1)[:, None]
        sizes, shares = spread.ravel(), (shares[:, None] * chance).ravel()
        centre = np.repeat(spread.mean(axis=1), bell["size"])
    else:
        centre = sizes
    return np.round(sizes, 4), rate * shares * 10 ** (1.5 * (size - centre))


def _offset(lon, lat, site) -> tuple[np.ndarray, np.ndarray]:
    """How many km east and north a point is of a site. Good to 1% at 1,000 km."""
    lon0, lat0 = site[-2:] if isinstance(site, tuple) else site[:2]
    lon, lat = np.asarray(lon), np.asarray(lat)
    narrow = np.cos(np.radians((lat + lat0) / 2))
    return KM_PER_DEGREE * narrow * (lon - lon0), KM_PER_DEGREE * (lat - lat0)


def _measure(surface: np.ndarray, towards: float, sites) -> dict[str, np.ndarray]:
    """Where a break starts (we say its middle), and all its distances from each site."""
    lon, lat, depth = surface
    middle = surface[:, :, surface.shape[2] // 2].mean(axis=1)
    turn = np.radians(towards)
    rows = []
    for site in sites:
        east, north = _offset(lon, lat, site)
        flat = np.hypot(east, north)
        across = east[0] * np.sin(turn) + north[0] * np.cos(turn)
        along = -east[0] * np.cos(turn) + north[0] * np.sin(turn)
        rows.append((
            np.hypot(flat, depth).min(),
            flat.min(),
            -across[flat[0].argmin()],
            max(0.0, along.min(), -along.max()),
            np.hypot(np.hypot(*_offset(*middle[:2], site)), middle[2]),
        ))  # fmt: skip
    where = dict(zip(("hypo_lon", "hypo_lat", "hypo_depth"), middle, strict=True))
    return where | {"ztor": depth.min()} | dict(zip(PER_SITE, np.array(rows).T, strict=True))


# ---- the western faults, which can break together


def _joined_faults(leaf: Path, sites, min_mag, weight) -> dict[str, np.ndarray]:
    """USGS lists every way that pieces of the western faults could break together.

    The nearest piece to a site decides all of the break's distances.
    """
    pieces = [_measure(*_piece(one), sites) for one in _read(leaf / "sections.geojson")["features"]]
    pieces = {k: np.array([one[k] for one in pieces]) for k in pieces[0]}
    table = pd.read_csv(leaf / "ruptures.csv")
    table = table[table["m"] >= min_mag]
    parts = [_nearest_piece(table[i : i + AT_A_TIME], pieces)
             for i in range(0, len(table), AT_A_TIME)]  # fmt: skip
    quakes = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    alone = {
        "mag": "m",
        "rate": "rate",
        "rake": "rake",
        "dip": "dip",
        "ztor": "depth",
        "width": "width",
    }
    quakes |= {ours: table[theirs].to_numpy(float) for ours, theirs in alone.items()}
    quakes["rate"] = quakes["rate"] * weight
    quakes["hypo_depth"] = quakes["ztor"] + quakes["width"] / 2 * np.sin(np.radians(quakes["dip"]))
    return quakes | {"branch": np.full(len(table), float(ANY_BRANCH))}


def _piece(one: dict) -> tuple[np.ndarray, float]:
    """The part of a piece that sticks. The top of some faults creeps, and makes no quakes."""
    facts = one["properties"]
    deep, slope = facts["lower-depth"], np.radians(facts["dip"])
    shift = facts["aseismicity"] * (deep - facts["upper-depth"])
    top, towards = facts["upper-depth"] + shift, facts["dip-direction"]
    trace = np.array(one["geometry"]["coordinates"], float)
    moved, _ = _edges(trace, top, facts["dip"], 0.0, towards)
    moved[:, :2] = _edges(trace, 0.0, facts["dip"], shift / np.sin(slope), towards)[1][:, :2]
    edges = _edges(moved, top, facts["dip"], (deep - top) / np.sin(slope), towards)
    return _mesh(*edges, FAULT_STEP), towards


def _nearest_piece(table: pd.DataFrame, pieces: dict) -> dict[str, np.ndarray]:
    """Unpacks lists like `0:2-41:38-7` (0, 1, 2, 41, 40, 39, 38 and 7), and picks from each."""
    runs = pd.Series("-".join(table["indices"].astype(str)).split("-")).str.partition(":")
    first = runs[0].to_numpy(int)
    last = runs[2].where(runs[2] != "", runs[0]).to_numpy(int)
    many = np.abs(last - first) + 1
    step = np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many)
    piece = np.repeat(first, many) + np.repeat(np.sign(last - first), many) * step
    run_of = np.repeat(np.arange(len(table)), table["indices"].astype(str).str.count("-") + 1)
    rupture = np.repeat(run_of, many)
    sizes = np.bincount(rupture)
    starts = np.cumsum(sizes) - sizes
    middle = piece[starts + sizes // 2]
    picked = {k: pieces[k][middle] for k in ("hypo_lon", "hypo_lat", "rhypo")}
    nearest = np.column_stack([piece[np.lexsort((away[piece], rupture))[starts]]
                               for away in pieces["rrup"].T])  # fmt: skip
    for k in ("rrup", "rx", "ry0"):
        picked[k] = np.take_along_axis(pieces[k], nearest, axis=0)
    picked["rjb"] = np.minimum.reduceat(pieces["rjb"][piece], starts)
    picked["rhypo"] = np.maximum(picked["rhypo"], picked["rrup"])
    return picked
