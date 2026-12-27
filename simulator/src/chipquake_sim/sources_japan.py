"""Turns Japan's official quake model (J-SHIS) into `Ruptures`.

The model is the 2024 National Seismic Hazard Maps for Japan, by the Headquarters for Earthquake
Research Promotion (HERP) and NIED. Its terms don't let us pass the files on, so `download` fetches
them from https://www.j-shis.bosai.go.jp. "Report" below means HERP's description of the model:
https://www.jishin.go.jp/main/chousa/20_yosokuchizu/yosokuchizu2020_jk.pdf (2020) or
https://www.jishin.go.jp/main/chousa/09_yosokuchizu/g_kakuritsuron.pdf (2009).

Left out, because they are over 700 km from both Kumamoto and Chitose: the quakes of the Sagami
Trough, the Izu islands and Yonaguni.
"""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from openquake.hazardlib.geo import Mesh, geodetic, utils
from openquake.hazardlib.geo.surface import planar
from openquake.hazardlib.geo.surface.gridded import GriddedSurface

from .parts import ANY_BRANCH, KINDS, PER_QUAKE, PER_SITE, Ruptures

URL = "https://www.j-shis.bosai.go.jp/map/JSHIS2/data/P/Y2024/P-Y2024-PRM_EN.zip"
PREFIX = "P-Y2024-PRM-"

# Japan gives most active faults two chances: one from the middle of what is known about past
# quakes (AVR), one from the top end (MAX). OUR JUDGEMENT, not Japan's: 0.8 and 0.2. The usual way
# to stand in for a whole range with three points gives its top end (the 95% point) a weight of
# 0.185 (Keefer and Bodily 1983, equation 6:
# https://www.resolutionmineeis.us/sites/default/files/references/keefer-bodily-1983.pdf).
# We take MAX as roughly that point. Japan has no low case, so the rest goes to the middle.
# Anything from 0.7/0.3 to 0.95/0.05 is defensible, because it's unlikely that every fault is at
# its top end at once.
CASES = ("AVR", "MAX")
CASE_WEIGHTS = (0.8, 0.2)

CRUST, INTERFACE, SLAB = range(len(KINDS))
B_VALUE = 0.9  # each step of 1 in magnitude makes quakes 10^0.9 = 8 times rarer (in the files)

# Which kind each source is, as in J-SHIS's own table of shaking formulas (ATTENUATION_FORMULA).
# It treats the big quakes off Japan's west coast as plate-boundary quakes, and so do we.
FAULTS = {  # rectangles, with one quake each
    "LND_A98F": CRUST,  # the major active faults
    "LND_AGR1": CRUST,  # other active faults
    "LND_AHKDW": INTERFACE,
    "LND_AHKSW": INTERFACE,
    "LND_AAOMW": INTERFACE,
    "LND_AYMGA": INTERFACE,
    "LND_ANIGT": INTERFACE,
}
CLOUDS = "ACHSM ATKCH ANMRO AJTHK AAEIN AMYGI".split()  # big plate-boundary quakes, as points
FLOATING = {  # one size of quake that can sit in several places
    "PSE_BHGNL": INTERFACE,  # Hyuga-nada, large
    "PSE_BHGNS": INTERFACE,  # Hyuga-nada, smaller
    "PSE_BJPTN": INTERFACE,  # Japan Trench, shallow end
    "PSE_BJOUT": SLAB,  # seaward of the Japan Trench
    "LND_BHKNW": INTERFACE,
    "LND_BAKIT": INTERFACE,
    "LND_BSDGN": INTERFACE,
}
# Largest background quake in each zone, from the 2020 report. The numbers are the files' zones.
BACKGROUND = {
    "PSE_CPCF_INTER": {
        1: 8.6,
        2: 7.9,
        3: 7.8,
        4: 8.0,
        5: 8.2,
        6: 7.8,
        7: 8.2,
        8: 8.3,
        9: 8.5,
        12: 8.5,
    },
    "PSE_CPCF_INTRA": dict.fromkeys(range(1, 14), 8.4),
    "PSE_CPHL_INTER": {1: 8.0, 2: 6.9, 5: 8.5, 6: 7.8, 7: 7.8},
    "PSE_CPHL_INTRA": {1: 8.0, 2: 7.2, 3: 8.0, 4: 8.0, 5: 8.0, 6: 7.3, 7: 7.3},
    "PSE_COUT_INTRA": {1: 8.2, 2: 8.1, 3: 8.2},
    "PSE_CPHO_INTRA": {1: 8.0, 2: 8.0},
    "LND_CURA_CRUST": {1: 7.5, 2: 7.5, 3: 7.5},  # under Urakawa, Hokkaido
    # 7.3 on land and 7.5 at sea. GUESS: the report shows which zones are "at sea" only on a map,
    # so we went by where they lie.
    "LND_CGR5_CRUST": dict.fromkeys(range(1, 31), 7.3)
    | dict.fromkeys([22, 23, 25, 26, 27, 28, 29, 30], 7.5),
    "LND_CJPS_CRUST": {1: 7.5},  # eastern edge of the Sea of Japan
}
PLACES = {"INTER": "plate boundary", "INTRA": "inside the plate", "CRUST": "no known fault"}
OWN_TABLE = {  # zones whose biggest quakes have their own table (SHP_TYPE4)
    "PSE_CPCF_INTER": (1, 2, 3, 4, 5, 6, 7, 8, 9, 12),
    "PSE_CPCF_INTRA": tuple(range(1, 14)),
    "PSE_CPHL_INTER": (1, 5, 6, 7),
    "PSE_CPHL_INTRA": (1, 3, 5, 6, 7),
    "PSE_COUT_INTRA": (1, 2, 3),
    "PSE_CPHO_INTRA": (1, 2),
}
# A size never seen before gets 1/50 of the chance, and these are the sizes where that starts
NEVER_SEEN = {"AAEIN": 8.4, "AMYGI": 8.3}  # 2020 report, tables 1.2.3-1 and 1.2.4-1

# How likely each of the 177 patterns of the next Nankai quake is (2020 report, table 1.2.1-1)
NANKAI_PATTERNS = 177
NANKAI = {
    0.0697: (1, 9, 17),
    0.2091: (3, 11),
    0.0174: (51, 59, 99, 107, 147, 155),
    0.0065: (13, 25, 26, 33, 34, 37, 41, 42, 49, 57, 65, 97, 105, 113, 145, 153),
    0.0200: (177,),
    0.0006: (
        *(61, 73, 74, 81, 82, 85, 89, 90, 109, 121, 122),
        *(129, 130, 133, 137, 138, 157, 161, 162, 169, 170, 173),
    ),
}

# Quakes on no known fault are upright faults facing any way, spread evenly over the depths where
# rock breaks. That is the model in the 2009 report, which only says that this layer is "ten-odd km"
# thick. GUESS: 3 to 18 km (the bottom could be 13 to 20). For its own sums Japan swaps each fault
# for a point 3 km deep, and calls that about equal. We found that it gives less strong shaking.
CRUST_TOP, CRUST_BOTTOM = 3.0, 18.0
SPARE = 100.0  # km. No background quake sticks out further than this from its middle


def download(folder: Path) -> None:
    """Fetch the model's files (16 MB). The server is slow, so it can take several minutes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as kept:
        with urllib.request.urlopen(URL, timeout=600) as page:
            shutil.copyfileobj(page, kept)
        with zipfile.ZipFile(kept) as packed:
            for name in packed.namelist():
                if name.endswith(".csv"):
                    (folder / Path(name).name).write_bytes(packed.read(name))


def yearly_rate(process: str, chance: float) -> float:
    """Quakes a year, from the chance of at least one in 30 years.

    Quakes that strike at random times ("POI" and "PSI") can come more than once, so the chance is
    1 - exp(-30 x rate), and we turn that round. The others come in cycles of many decades or
    more, so there is at most about one in 30 years, and the average number is the chance itself.
    The difference matters for Nankai: 78% is 0.026 a year this way, but 0.050 the other way.
    """
    return -np.log1p(-chance) / 30 if process in ("POI", "PSI") else chance / 30


def needed_files() -> list[str]:
    """The files that `read_jshis` opens, without the start and end that all names share."""
    names = [f"ACT_{case}_{what}_EN" for case in CASES for what in ("LND_A98F", "PME_MTTL")]
    names += ["ACT_AVR_LND_AGR1_EN", "SHP_TYPE5_PSE_BCHTN_EN"]
    names += [f"{case}_LND_A98F_EQTHR_EN" for case in CASES]
    names += [f"SHP_TYPE1_{source}_EN" for source in FAULTS]
    names += [f"SHP_TYPE2_PLE_{source}_EN" for source in CLOUDS]
    names += [f"SHP_TYPE2_PLE_ANNKI_AN{i:03d}" for i in range(1, NANKAI_PATTERNS + 1)]
    names += [f"SHP_TYPE3_{source}" for source in FLOATING]
    names += [f"ACT_{source}_CV_SM" for source in BACKGROUND]
    return names + [f"SHP_TYPE4_{s}_{zone:02d}" for s, zones in OWN_TABLE.items() for zone in zones]


def read_jshis(
    folder: Path,
    region: str,
    sites: Sequence[tuple[str, float, float]],
    *,
    reach_km: float,
    min_mag: float = 5.0,
) -> Ruptures:
    """Every quake of about `min_mag` or more that breaks ground within `reach_km` of any site.

    Magnitudes are moment magnitudes, in steps of 0.1, so the first step can start 0.05 lower.
    """
    folder = Path(folder)
    if region not in ("kyushu", "hokkaido"):
        raise ValueError(f"no sources set up for {region}")
    names: dict[str, int] = {}
    parts = []
    where = np.array([(lon, lat) for _, lon, lat in sites], float)
    slope = -90.0 if region == "kyushu" else 90.0  # see _rake
    for name, kind, branch, quakes in _every_source(folder, where, slope, reach_km):
        keep = (quakes["rate"] > 0) & (quakes["mag"] >= min_mag - 0.05)
        keep &= quakes["rrup"].min(axis=1) <= reach_km
        if keep.any():
            same = np.ones(keep.sum(), int)
            number = names.setdefault(name, len(names))
            labels = {"kind": same * kind, "branch": same * branch, "source": same * number}
            parts.append({k: v[keep] for k, v in quakes.items()} | labels)
    if not parts:
        raise ValueError(f"{region}: no quakes within reach")
    return Ruptures(
        region=region,
        sites=tuple(id for id, _, _ in sites),
        branch_weights=CASE_WEIGHTS,
        source_names=tuple(names),
        **{k: np.concatenate([part[k] for part in parts]) for k in PER_QUAKE + PER_SITE},
    )


def _every_source(folder, where, slope, reach_km) -> Iterator[tuple[str, int, int, dict]]:
    """Every source as (name, kind, branch, its quakes)."""
    yield from _active_faults(folder, where, slope)
    chances = [_chances(folder, case, "PME_MTTL") for case in CASES]
    yield from _faults(folder, chances, where, slope)
    yield from _clouds(folder, chances, where)
    yield from _floating(folder, chances[0], where)
    for source, largest in BACKGROUND.items():
        yield from _background(folder, source, largest, where, reach_km)


# ---- reading the files -------------------------------------------------------------------------


def _rows(folder: Path, name: str) -> list[list[str]]:
    text = (folder / f"{PREFIX}{name}.csv").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    return [[word.strip() for word in line.split(",")] for line in lines]


def _shapes(folder: Path, name: str, count_at: int) -> Iterator[tuple[list[str], np.ndarray]]:
    """Files that give a quake, then the lines of its shape. Word `count_at` says how many."""
    rows = _rows(folder, name)[1:]
    at = 0
    while at < len(rows):
        head, count = rows[at], int(rows[at][count_at])
        # the first three words are a number and the place on an old map grid
        yield head, np.array([row[3:] for row in rows[at + 1 : at + 1 + count]], float)
        at += 1 + count


def _chances(folder: Path, case: str, what: str) -> dict[str, float]:
    """Each quake's yearly rate. "XXX" marks the ones that Japan doesn't count on their own."""
    rows = _rows(folder, f"ACT_{case}_{what}_EN")
    return {row[0]: yearly_rate(row[1], float(row[5])) for row in rows if row[1] != "XXX"}


def _places(folder: Path, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Files of rectangles that quakes can sit in. The bigger sizes can have bigger rectangles.

    For each size of rectangle: the (magnitude, how often) pairs that use it, and the rectangles.
    """
    rows = _rows(folder, name)
    if not rows:
        return []
    count, sizes = int(rows[0][1]), int(rows[0][2])
    pairs = np.array([[abs(float(row[1])), float(row[2]), int(row[3])] for row in rows[1:][:sizes]])
    at, found = 1 + sizes, []
    for _ in range(count):
        number, length, width, planes = map(float, rows[at])
        lines = np.array([row[3:] for row in rows[at + 1 : at + 1 + int(planes)]], float)
        lon, lat, top, strike, dip = lines.T
        same = np.ones(len(lon))
        shapes = np.column_stack([lon, lat, top, same * length, same * width, strike, dip])
        found.append((pairs[pairs[:, 2] == number, :2], shapes))
        at += 1 + len(lines)
    return found


# ---- the sources -------------------------------------------------------------------------------


def _by_case(rates: Sequence[dict[str, float]], code: str) -> list[tuple[int, float]]:
    """(branch, rate): one for all branches if both cases agree, else one for each."""
    average, highest = (case.get(code, 0.0) for case in rates)
    if average == highest:
        return [(ANY_BRANCH, average)]
    return [(0, average), (1, highest)]


def _active_faults(folder, where, slope):
    """Known faults on land: the big quakes they are named for, and smaller ones that stay hidden.

    The hidden ones have magnitude 6.8 up to the fault's own size and don't break the surface.
    Like Japan, we let each of them shake from the whole fault, whatever its size.
    """
    major = [_chances(folder, case, "LND_A98F") for case in CASES]
    other = _chances(folder, "AVR", "LND_AGR1")
    for source, rates in (("LND_A98F", major), ("LND_AGR1", (other, other))):
        for head, planes in _shapes(folder, f"SHP_TYPE1_{source}_EN", 2):
            uses = [(branch, rate) for branch, rate in _by_case(rates, head[0]) if rate]
            if uses:
                mag = [_moment(float(head[1]))]
                quake = _fault_quake(mag, [1.0], planes, where, slope)
                for branch, rate in uses:
                    name = f"{head[0]} {','.join(head[3:])}"
                    yield name, CRUST, branch, quake | {"rate": quake["rate"] * rate}
    hidden = [list(_shapes(folder, f"{case}_LND_A98F_EQTHR_EN", 5)) for case in CASES]
    rates = [{head[0]: float(head[-1]) / float(head[1]) for head, _ in case} for case in hidden]
    for head, planes in hidden[0]:
        mags, shares = _sizes(float(head[2]), float(head[3]))
        quakes = _fault_quake(_moment(mags), shares, planes, where, slope)
        for branch, rate in _by_case(rates, head[0]):
            name = f"{head[0]} hidden on {','.join(head[6:-1])}"
            yield name, CRUST, branch, quakes | {"rate": quakes["rate"] * rate}


def _faults(folder, chances, where, slope):
    """Big quakes off the west coast, each on its own rectangles."""
    for source, kind in FAULTS.items():
        if source in ("LND_A98F", "LND_AGR1"):
            continue
        for head, planes in _shapes(folder, f"SHP_TYPE1_{source}_EN", 2):
            quake = _fault_quake([abs(float(head[1]))], [1.0], planes, where, 90.0)
            for branch, rate in _by_case(chances, head[0]):
                name = f"{source} {','.join(head[3:])}"
                yield name, kind, branch, quake | {"rate": quake["rate"] * rate}


def _clouds(folder, chances, where):
    """Big plate-boundary quakes whose broken patch is given as points about 5 km apart."""
    for source in CLOUDS:
        shapes = list(_shapes(folder, f"SHP_TYPE2_PLE_{source}_EN", 3))
        if not shapes:
            continue
        mags = np.array([abs(float(head[1])) for head, _ in shapes])
        shares = _model_shares(mags, NEVER_SEEN.get(source))
        quakes = _from_points(shapes, shares, where)
        for branch, rate in _by_case(chances, source):
            yield f"PLE_{source}", INTERFACE, branch, quakes | {"rate": shares * rate}
    shapes = list(_shapes(folder, "SHP_TYPE5_PSE_BCHTN_EN", 4))
    if shapes:
        shares = np.array([float(head[3]) for head, _ in shapes]) * chances[0]["BCHTN"]
        yield "PSE_BCHTN", INTERFACE, ANY_BRANCH, _from_points(shapes, shares, where)
    weights = _nankai_weights()
    for number, weight in enumerate(weights, 1):
        # In some patterns the boundary breaks in two or three goes. Each is a quake of its own
        shapes = list(_shapes(folder, f"SHP_TYPE2_PLE_ANNKI_AN{number:03d}", 3))
        if shapes:
            rate = np.full(len(shapes), chances[0]["ANNKI"] * weight)
            yield "PLE_ANNKI", INTERFACE, ANY_BRANCH, _from_points(shapes, rate, where)


def _floating(folder, chances, where):
    """One size of quake, equally likely in any of several places."""
    for source, kind in FLOATING.items():
        for pairs, planes in _places(folder, f"SHP_TYPE3_{source}"):
            quakes = _anywhere(pairs[:, 0], pairs[:, 1], planes, where, kind)
            rate = chances[source.split("_")[1]]
            yield source, kind, ANY_BRANCH, quakes | {"rate": quakes["rate"] * rate}


def _background(folder, source, largest, where, reach_km):
    """Quakes with no known fault of their own, from a grid of past quakes 0.1 degrees apart."""
    kind = {"INTER": INTERFACE, "INTRA": SLAB, "CRUST": CRUST}[source[-5:]]
    cells = np.array(_rows(folder, f"ACT_{source}_CV_SM"), float).reshape(-1, 12)
    cells = cells[cells[:, 5] > 0]
    zones = {int(zone) for zone in cells[:, 8]}
    near = [geodetic.distance(lon, lat, 0, *cells[:, 3:5].T, 0) for lon, lat in where]
    cells = cells[np.min(near, axis=0) <= reach_km + SPARE]
    for zone in sorted(zones):
        name = f"{source[:8]} {PLACES[source[-5:]]}, zone {zone}"
        here = cells[cells[:, 8] == zone]
        mags, shares = _sizes(5.0, largest[zone])
        if zone in OWN_TABLE.get(source, ()):
            for pairs, planes in _places(folder, f"SHP_TYPE4_{source}_{zone:02d}"):
                # The table says how many a year have at least each size. We want each size alone
                rates = -np.diff(pairs[:, 1], append=0.0)
                yield name, kind, ANY_BRANCH, _anywhere(pairs[:, 0], rates, planes, where, kind)
                small = mags < pairs[0, 0] - 0.05
                mags, shares = mags[small], shares[small]
        if len(here):
            yield name, kind, ANY_BRANCH, _grid_quakes(source, zone, here, mags, shares, where)


def _grid_quakes(source, zone, cells, mags, shares, where) -> dict[str, np.ndarray]:
    """One quake of each size in each square of the grid."""
    cell, size = (part.ravel() for part in np.indices((len(cells), len(mags))))
    lon, lat, rate, _, _, _, depth, strike, dip = cells[cell, 3:].T
    mag, rate = mags[size], rate * shares[size]
    if source in ("LND_CGR5_CRUST", "LND_CJPS_CRUST"):
        # Upright faults of the usual length for their size (Matsuda 1975), placed at random
        rng = np.random.default_rng(zone)  # always the same, so everyone gets the same quakes
        length = 10 ** (0.6 * mag - 2.9)
        width = np.minimum(length, CRUST_BOTTOM - CRUST_TOP)
        strike = rng.random(len(mag)) * 360
        depth = rng.uniform(CRUST_TOP + width / 2, CRUST_BOTTOM - width / 2)
        mag = _moment(mag) if source == "LND_CGR5_CRUST" else mag
    else:
        # Japan uses a circle of area 10^(M - 4) km2. A square of the same area is about as near
        length = width = 10 ** ((mag - 4) / 2)
    down = np.radians(dip)
    lon, lat = geodetic.point_at(lon, lat, strike + 180, length / 2)
    lon, lat = geodetic.point_at(lon, lat, strike - 90, width / 2 * np.cos(down))
    top = np.maximum(depth - width / 2 * np.sin(down), 0)  # none stick out of the ground
    planes = np.column_stack([lon, lat, top, length, width, strike, dip])
    kind = {"INTER": INTERFACE, "INTRA": SLAB, "CRUST": CRUST}[source[-5:]]
    return _from_planes(mag, rate, planes, np.arange(len(mag)), where, _rake(dip, kind))


# ---- how big and how often ---------------------------------------------------------------------


def _moment(mag):
    """Moment magnitude. The files mark it with a minus sign. A plus means the Japanese scale,
    which we turn round as the 2009 report does for land (Takemura 1990)."""
    return np.where(np.asarray(mag) < 0, np.abs(mag), 0.78 * np.asarray(mag) + 1.08)


def _sizes(smallest: float, largest: float) -> tuple[np.ndarray, np.ndarray]:
    """Magnitudes in steps of 0.1, and each one's share of the quakes: small ones are common."""
    mags = np.round(np.arange(smallest, largest + 0.05, 0.1), 1)
    shares = 10 ** (-B_VALUE * mags)
    return mags, shares / shares.sum()


def _model_shares(mags: np.ndarray, never_seen: float | None) -> np.ndarray:
    """Splits one quake's chance over the shapes it could take, as the 2020 report does.

    Bigger is rarer, by the same rule as above, and shapes of the same size share equally.
    """
    shares = np.zeros(len(mags))
    seen = mags < (never_seen or np.inf) - 0.05
    for group, weight in ((seen, 0.98 if never_seen else 1.0), (~seen, 0.02)):
        if group.any():
            sizes, which, counts = np.unique(mags[group], return_inverse=True, return_counts=True)
            by_size = 10 ** (-B_VALUE * sizes)
            shares[group] = weight * (by_size / by_size.sum() / counts)[which]
    return shares


def _nankai_weights() -> np.ndarray:
    """The table leaves the rest to a rule: 0.0030 for odd ones out up to 48, then 0.0003."""
    weights = np.where(np.arange(1, NANKAI_PATTERNS + 1) <= 48, 0.0030, 0.0003)
    for weight, patterns in NANKAI.items():
        weights[np.array(patterns) - 1] = weight
    return weights / weights.sum()  # rounding in the table makes them add up to 1.0015


def _rake(dip, kind: int, slope: float = 90.0) -> np.ndarray:
    """GUESS: which way the ground slips, as the files don't say.

    Upright faults slip sideways. Sloping ones follow what squeezes or stretches the place: pushed
    up at a plate boundary and in Hokkaido, dropped down in Kyushu and inside a sinking plate.
    """
    return np.where(np.asarray(dip) >= 80, 0.0, -90.0 if kind == SLAB else slope)


# ---- shapes and distances ----------------------------------------------------------------------


def _fault_quake(mags, shares, planes, where, slope) -> dict[str, np.ndarray]:
    """Quakes of several sizes that each break all of one fault's rectangles."""
    planes = _upright(planes)
    mags, shares = np.asarray(mags, float), np.asarray(shares, float)
    main = planes[np.argmax(planes[:, 3] * planes[:, 4])]
    rake = _rake(main[6], CRUST, slope)
    quake = np.zeros(len(planes), int)
    one = _from_planes(mags[:1], shares[:1], planes, quake, where, rake[None])
    same = np.zeros(len(mags), int)
    return {k: v[same] for k, v in one.items()} | {"mag": mags, "rate": shares}


def _anywhere(mags, rates, planes, where, kind) -> dict[str, np.ndarray]:
    """Quakes of several sizes, each equally likely in any one of the rectangles."""
    size, plane = (part.ravel() for part in np.indices((len(mags), len(planes))))
    rates = np.asarray(rates)[size] / len(planes)
    planes = _upright(planes)[plane]
    rake = _rake(planes[:, 6], kind)
    return _from_planes(np.asarray(mags)[size], rates, planes, np.arange(len(size)), where, rake)


def _upright(planes: np.ndarray) -> np.ndarray:
    """A dip over 90 leans the other way. Say the same from the fault's other end, with under 90."""
    lon, lat, top, length, width, strike, dip = planes.T
    far_lon, far_lat = geodetic.point_at(lon, lat, strike, length)
    over = dip > 90
    return np.column_stack([
        np.where(over, far_lon, lon),
        np.where(over, far_lat, lat),
        top,
        length,
        width,
        np.where(over, (strike + 180) % 360, strike % 360),
        np.where(over, 180 - dip, dip),
    ])  # fmt: skip


def _from_planes(mag, rate, planes, quake, where, rake) -> dict[str, np.ndarray]:
    """Measure rectangles with OpenQuake. `quake` says which quake each one belongs to, in order.

    Each is (lon, lat, top depth, length, width, strike, dip), from the start of its top edge, with
    the fault sloping down to the right. A quake on several takes its nearest one's distances, and
    its slope, width and middle from the largest.
    """
    lon, lat, top, length, width, strike, dip = planes.T
    down = np.radians(dip)
    across, low = width * np.cos(down), top + width * np.sin(down)
    end = geodetic.point_at(lon, lat, strike, length)
    corners = [(lon, lat, top), (*end, top)]
    corners += [(*geodetic.point_at(x, y, strike + 90, across), low) for x, y, _ in corners]
    middle = geodetic.point_at(*geodetic.point_at(lon, lat, strike, length / 2), strike + 90,
                               across / 2)  # fmt: skip
    middle = np.column_stack([*middle, (top + low) / 2])
    shape = np.column_stack([strike, dip, np.zeros(len(lon))])
    corners = np.stack([np.column_stack(corner) for corner in corners])
    surface = planar.build_planar_array(corners, shape, middle)

    points = utils.spherical_to_cartesian(*where.T, np.zeros(len(where)))
    measured = {n: getattr(planar, f"get_{n}")(surface, points) for n in PER_SITE if n != "rrup"}
    measured["rrup"] = planar.project(surface, points)[0]
    # rrup is a straight line and rjb follows the Earth's curve. Far off, that makes rjb come out
    # up to 0.6 km longer, though it can't really be
    measured["rjb"] = np.minimum(measured["rjb"], measured["rrup"])

    order = np.lexsort([-length * width, quake])
    largest = order[np.unique(quake[order], return_index=True)[1]]
    found = {"mag": np.asarray(mag, float), "rate": np.asarray(rate, float), "rake": rake}
    found |= {"dip": dip[largest], "width": width[largest]}
    found |= dict(zip(("hypo_lon", "hypo_lat", "hypo_depth"), middle[largest].T, strict=True))
    found["ztor"] = np.minimum.reduceat(top, np.unique(quake, return_index=True)[1])
    found["rhypo"] = measured["rhypo"][largest]
    for name in ("rrup", "rjb", "rx", "ry0"):
        nearest = [_nearest(measured["rrup"][:, s], quake) for s in range(len(where))]
        columns = [measured[name][which, s] for s, which in enumerate(nearest)]
        found[name] = np.column_stack(columns)
    return found


def _nearest(distance: np.ndarray, quake: np.ndarray) -> np.ndarray:
    """The position of each quake's nearest rectangle."""
    order = np.lexsort([distance, quake])
    return order[np.unique(quake[order], return_index=True)[1]]


def _from_points(shapes, rates, where) -> dict[str, np.ndarray]:
    """Quakes whose broken patch is a set of points. OpenQuake finds the nearest one."""
    quakes = [_one_cloud(head, points, where) for head, points in shapes]
    found = {name: np.array([quake[name] for quake in quakes]) for name in quakes[0]}
    return found | {"rate": np.asarray(rates, float)}


def _one_cloud(head: list[str], points: np.ndarray, where: np.ndarray) -> dict:
    sites = Mesh(where[:, 0].copy(), where[:, 1].copy(), np.zeros(len(where)))
    surface = GriddedSurface(Mesh(*points.T.copy()))
    # Fit a flat slope, for the numbers that only make sense on one. East and north are in km
    centre = points[:, :2].mean(axis=0)
    km = 111.2 * np.array([np.cos(np.radians(centre[1])), 1.0])
    flat, site = (points[:, :2] - centre) * km, (where - centre) * km
    slope = np.linalg.lstsq(
        np.column_stack([flat, np.ones(len(flat))]), points[:, 2], rcond=None
    )[0][:2]  # fmt: skip
    steep = np.hypot(*slope)
    down = slope / steep if steep > 1e-9 else np.array([1.0, 0.0])
    along = np.array([-down[1], down[0]])
    middle = points[np.argmin(np.hypot(*flat.T))]
    hypo = np.array([middle[0], middle[1], float(head[2])])  # the files give the middle's depth
    reach = flat @ along
    rrup = surface.get_min_distance(sites)
    return {
        "mag": abs(float(head[1])),
        "rake": 90.0,
        "dip": np.degrees(np.arctan(steep)),
        "ztor": points[:, 2].min(),
        "width": np.ptp(flat @ down) * np.hypot(1, steep),
        "hypo_lon": hypo[0],
        "hypo_lat": hypo[1],
        "hypo_depth": hypo[2],
        "rrup": rrup,
        "rjb": np.minimum(surface.get_joyner_boore_distance(sites), rrup),
        "rx": site @ down - (flat @ down).min(),
        "ry0": np.maximum(np.maximum(site @ along - reach.max(), reach.min() - site @ along), 0),
        "rhypo": np.array([geodetic.distance(*hypo, lon, lat, 0.0) for lon, lat in where]),
    }
