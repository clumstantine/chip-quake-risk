"""Reads a quake model written for OpenQuake into `Ruptures`.

OpenQuake's own code reads the files, lays out every quake and measures every distance. We only
collect its answers, sort them by branch, and merge quakes that look the same from every site.
"""

from __future__ import annotations

import configparser
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from openquake.hazardlib.contexts import ContextMaker
from openquake.hazardlib.geo import Point
from openquake.hazardlib.logictree import SourceModelLogicTree
from openquake.hazardlib.nrml import to_python
from openquake.hazardlib.site import Site, SiteCollection
from openquake.hazardlib.source import AreaSource
from openquake.hazardlib.sourceconverter import SourceConverter

from .parts import ANY_BRANCH, KINDS, PER_QUAKE, PER_SITE, Ruptures

# How finely OpenQuake chops up the sources, if the model comes without a job file. Our choice.
# Taiwan's files need steps this small: its shallowest faults are about 3.5 km wide, its smallest
# deep quakes 2 km, and its smoothed quakes come in squares of 5 km.
STEPS = {
    "rupture_mesh_spacing": 2.0,  # km, along and down a flat fault
    "complex_fault_mesh_spacing": 2.0,  # km, along and down a bent fault
    "width_of_mfd_bin": 0.1,  # magnitudes
    "area_source_discretization": 5.0,  # km between the points that stand for a zone
}
NEAR = 5.0  # km. Nearer than about this, a bit more or less distance hardly changes the shaking
FAR = 1e5  # km, so farther than anywhere on earth
FROM_OPENQUAKE = [name for name in PER_QUAKE if name not in ("rate", "kind", "branch", "source")]


class _WantsEverything:
    """OpenQuake only works out what a shaking formula asks for. This one asks for all we keep."""

    REQUIRES_DISTANCES = set(PER_SITE)
    REQUIRES_RUPTURE_PARAMETERS = set(FROM_OPENQUAKE)
    REQUIRES_SITES_PARAMETERS = set()


def read_model(
    folder: Path,
    region: str,
    sites: Sequence[tuple[str, float, float]],
    *,
    reach_km: float,
    min_mag: float = 5.0,
    alike: float = 0.0,
    average: str = "",
) -> Ruptures:
    """Every quake of at least `min_mag` that breaks ground within `reach_km` of any site.

    With `alike` above 0, quakes that look the same from every site are merged: see `merge_alike`.
    Branches that turn out to hold the same quakes are joined, and their chances added up.
    Files with `average` in their path aren't kept apart as rival views: all their quakes are in
    every branch, at a rate cut to the chance of the view. That's for views that hardly matter.
    """
    tree, steps = _find_files(Path(folder))
    branches = _end_branches(tree)
    ground = SiteCollection([Site(Point(lon, lat)) for _, lon, lat in sites])
    maker = _maker(min_mag)
    rng = np.random.default_rng(0)  # always the same, so that everyone gets the same quakes

    names: dict[str, int] = {}  # source name -> its number
    in_file = {}
    for file in sorted({file for _, files in branches for file in files}):
        parts = []
        for name, kind, sources in _sources(tree.parent / file, steps):
            quakes = _quakes(sources, ground, maker, reach_km)
            if quakes is None:
                continue
            quakes = merge_alike(quakes, alike, rng) if alike else quakes
            number = names.setdefault(name, len(names))
            same = np.ones(len(quakes["rate"]), int)
            parts.append(quakes | {"kind": same * kind, "source": same * number})
        if parts:
            in_file[file] = _join(parts)
    averaged = {file for file in in_file if average and average in file}
    return _by_branch(region, sites, branches, in_file, tuple(names), averaged)


def merge_alike(
    quakes: dict[str, np.ndarray], alike: float, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Fewer quakes with the same total rate. The quakes given should all be from one source.

    Quakes of the same size that are about equally far from every site (0.1 means within about
    10%) form a group. One quake is drawn from each group, with a chance in line with its rate,
    and stands for the whole group, with the group's total rate. It's a real quake of the model,
    not an average, and on average over many groups the draw doesn't push the hazard up or down.
    """
    rate = quakes["rate"]
    looks = np.column_stack([quakes["mag"], np.round(np.log(quakes["rrup"] + NEAR) / alike)])
    _, group, sizes = np.unique(looks, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(group.ravel(), kind="stable")  # the quakes, group after group
    ends = np.cumsum(sizes)
    total = np.add.reduceat(rate[order], ends - sizes)
    # line up all the rates end to end, and draw one point on each group's stretch of the line
    point = np.cumsum(total) - total * rng.random(len(total))
    drawn = np.searchsorted(np.cumsum(rate[order]), point)
    keep = order[np.clip(drawn, ends - sizes, ends - 1)]  # the clip is only for rounding
    return {name: values[keep] for name, values in quakes.items()} | {"rate": total}


def _find_files(folder: Path) -> tuple[Path, dict[str, float]]:
    """The model's logic tree and its step sizes, from its job file if it has one."""
    jobs = sorted(folder.rglob("*.ini"))
    if len(jobs) > 1:
        raise ValueError(f"{folder} has {len(jobs)} job files. Point to the folder of just one")
    if jobs:
        job = configparser.ConfigParser(interpolation=None)
        job.read(jobs[0])
        steps = STEPS | {k: float(v) for k, v in job["erf"].items() if k in STEPS}
        return jobs[0].parent / job["calculation"]["source_model_logic_tree_file"], steps
    trees = sorted(folder.rglob("ssmLT*.xml"))
    if len(trees) != 1:
        raise ValueError(f"{folder} should have one ssmLT.xml, but it has {len(trees)}")
    return trees[0], STEPS


def _end_branches(tree: Path) -> list[tuple[float, frozenset[str]]]:
    """Every way through the logic tree: its chance, and the source files that it uses."""
    logic = SourceModelLogicTree(str(tree))
    kinds = {branches["uncertaintyType"] for branches in logic.bsetdict.values()}
    if not kinds <= {"sourceModel", "extendModel"}:
        raise ValueError(f"we can't read a logic tree with {sorted(kinds)}")
    return [(float(path.weight), frozenset(" ".join(path.value).split())) for path in logic]


def _maker(min_mag: float) -> ContextMaker:
    """OpenQuake's distance maker, told never to skip a site or lump quakes for being far away."""
    settings = {
        "imtls": {},
        "maximum_distance": {"default": [(min_mag - 1e-6, FAR), (11.0, FAR)]},
        "pointsource_distance": {"default": FAR},
        "max_sites_disagg": 0,  # otherwise it also works out things that we don't keep
    }
    return ContextMaker("*", [_WantsEverything()], settings)


def _sources(file: Path, steps: dict[str, float]):
    """The file's sources, as (name, kind, the parts it is made of)."""
    found = defaultdict(list)
    for group in to_python(str(file), SourceConverter(1.0, **steps)):
        if group.cluster or {group.src_interdep, group.rup_interdep} != {"indep"}:
            raise ValueError(f"{file.name}: quakes that depend on each other aren't supported")
        for source in group:
            found[_name(source), _kind(group.trt)].append(source)
    for (name, kind), sources in found.items():
        yield name, kind, sources


def _name(source) -> str:
    """Its id and name. OpenQuake writes parts of one bigger source as id:1, id:2 and so on."""
    whole, _, part = source.source_id.partition(":")
    return whole if part else f"{whole} {source.name.strip()}"


def _kind(tectonic_region: str) -> int:
    """Models write this in their own words, such as "Intraslab subduction zone"."""
    words = tectonic_region.lower()
    slab, interface = "slab" in words, "interface" in words
    return KINDS.index("slab" if slab else "interface" if interface else "crust")


def _quakes(sources, ground, maker, reach_km: float) -> dict[str, np.ndarray] | None:
    """All the quakes of one source that come within reach of any site."""
    found = []
    for source in sources:
        for part in source if isinstance(source, AreaSource) else [source]:
            part.id = 0  # OpenQuake wants a number here
            if hasattr(part, "location"):
                nearest = ground.get_cdist(part.location).min()
                if nearest > reach_km + part.max_radius(np.inf):
                    continue
            for rows in maker.get_ctxs(part, ground):
                found.append(_within_reach(rows, len(ground), reach_km))
    found = [quakes for quakes in found if len(quakes["rate"])]
    return _join(found) if found else None


def _within_reach(rows: np.recarray, sites: int, reach_km: float) -> dict[str, np.ndarray]:
    """OpenQuake gives one row per quake and site. We want one per quake, with a column per site."""
    rows = rows[np.argsort(rows["sids"], kind="stable")].reshape(sites, -1)
    rows = rows[:, (rows["rrup"].min(axis=0) <= reach_km) & (rows["occurrence_rate"][0] > 0)]
    quakes = {name: rows[name][0].copy() for name in FROM_OPENQUAKE}
    quakes |= {name: rows[name].T.copy() for name in PER_SITE}
    # OpenQuake's flat faults can't follow the curve of the earth, so for breaks hundreds of km
    # long its nearest distance comes out up to 1% too short. Its distance along the ground is right
    quakes["rrup"] = np.maximum(quakes["rrup"], quakes["rjb"])
    return quakes | {"rate": rows["occurrence_rate"][0].copy()}


def _join(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def _by_branch(region, sites, branches, in_file, names, averaged) -> Ruptures:
    """Give each quake its branch. A file used by several branches, but not all, is repeated."""
    chance: dict[frozenset[str], float] = defaultdict(float)
    for weight, files in branches:
        chance[files.intersection(in_file) - averaged] += weight
    total = sum(chance.values())
    parts = []
    for file, quakes in in_file.items():
        if file in averaged:
            share = sum(weight for weight, files in branches if file in files) / total
            always = np.full(len(quakes["rate"]), ANY_BRANCH)
            parts.append(quakes | {"rate": quakes["rate"] * share, "branch": always})
            continue
        uses = [number for number, files in enumerate(chance) if file in files]
        uses = [ANY_BRANCH] if len(uses) == len(chance) else uses
        parts += [quakes | {"branch": np.full(len(quakes["rate"]), use)} for use in uses]
    if not parts:
        raise ValueError(f"{region}: no quakes within reach")
    return Ruptures(
        region=region,
        sites=tuple(id for id, _, _ in sites),
        branch_weights=tuple(weight / total for weight in chance.values()),
        source_names=names,
        **_join(parts),
    )
