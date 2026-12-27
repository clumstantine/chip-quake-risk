"""Tiny made-up models in the format of the US Geological Survey, with answers worked by hand."""

import io
import json
import tarfile
import urllib.error

import numpy as np
import pytest

from chipquake_sim import sources_us as us

KM_PER_DEGREE = 6371.0072 * np.pi / 180  # along a line of longitude
HERE = [("here", -100.0, 40.0)]
CONTINENT = [[[-130, 20], [-60, 20], [-60, 55], [-130, 55], [-130, 20]]]
GRID_CONFIG = {
    "smoothing-density": 4,
    "smoothing-limit": 0.0,
    "rupture-scaling": "NSHM_SOMERVILLE",
    "max-depth": 22.0,
    "focal-mech-tree": [{"id": "STRIKE_SLIP", "weight": 1.0}],
    "grid-depth-map": {"all": {"mMin": 4.5, "mMax": 10, "depth-tree": [{"value": 5.0}]}},
}
SURE = {"epistemic-tree": None, "aleatory-properties": None}


@pytest.fixture(autouse=True)
def empty_model(tmp_path):
    for part in ("active-crust", "stable-crust", "subduction"):
        (tmp_path / part).mkdir()


def write(file, content):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content if isinstance(content, str) else json.dumps(content), "utf-8")


def tree(*branches, share="weight"):
    return [{"id": name, share: weight} for name, weight in branches]


def feature(number, kind, points, **properties):
    shape = {"type": kind, "coordinates": points}
    return {"type": "Feature", "id": number, "properties": properties, "geometry": shape}


def one_size(mag, **more):
    return [{"id": "M1", "weight": 1.0, "value": {"type": "SINGLE", "m": mag, **more}}]


def eastern_grid(folder, lat, mfds, config=GRID_CONFIG):
    """One square of background quakes, straight south or north of the site."""
    grid = folder / "stable-crust" / "grid"
    write(grid / "grid-config.json", config)
    write(grid / "features" / "all.geojson", feature(1, "Polygon", CONTINENT))
    write(grid / "grid-data" / "pdf.csv", f"lon,lat,pdf\n-100.0,{lat},0.5\n")
    sets = [{"name": "a", "id": 9, "feature": 1, "mfd-tree": "sizes", "spatial-pdf": "pdf.csv"}]
    write(grid / "east" / "rupture-sets.json", sets)
    write(grid / "east" / "mfd-map.json", {"sizes": mfds})


def eastern_fault(folder, points, mfds, config=SURE, **properties):
    fault = folder / "stable-crust" / "fault"
    write(fault / "mfd-config.json", config)
    write(fault / "KS" / "Big" / "features" / "big.geojson",
          feature(7, "LineString", points, **properties))  # fmt: skip
    write(fault / "KS" / "Big" / "rupture-set.json", {"id": 7, "mfd-tree": mfds})
    return fault / "KS" / "Big"


def test_background_quakes_have_the_right_rate_and_distance(tmp_path):
    sizes = {"type": "GR", "a": 2.0, "b": 1.0, "mMin": 4.9, "mMax": 5.2, "Δm": 0.1}
    eastern_grid(tmp_path, 39.9, [{"id": "M1:R2", "weight": 0.74, "value": sizes}])
    quakes = us.read_nshm(tmp_path, "texas", HERE, reach_km=100)
    # 4.95 is too small. Half of the 10^(2 - m) quakes of each size start in this square
    np.testing.assert_allclose(quakes.mag, [5.05, 5.15])
    np.testing.assert_allclose(quakes.rate, [0.5 * 10**-3.05, 0.5 * 10**-3.15])
    away = 0.1 * KM_PER_DEGREE  # 11.12 km
    np.testing.assert_allclose(quakes.rjb[:, 0], away, rtol=1e-3)
    np.testing.assert_allclose(quakes.rrup[:, 0], np.hypot(away, 5), rtol=1e-3)
    assert (quakes.branch == 1).all() and quakes.branch_weights == (0.13, 0.74, 0.13)


def test_far_and_small_quakes_are_left_out(tmp_path):
    sizes = {"type": "GR", "a": 2.0, "b": 1.0, "mMin": 5.0, "mMax": 5.2, "Δm": 0.1}
    eastern_grid(tmp_path, 39.0, [{"id": "M1:R2", "weight": 0.74, "value": sizes}])
    assert len(us.read_nshm(tmp_path, "texas", HERE, reach_km=120)) == 2
    assert len(us.read_nshm(tmp_path, "texas", HERE, reach_km=120, min_mag=5.1)) == 1
    assert len(us.read_nshm(tmp_path, "texas", HERE, reach_km=110)) == 0


def test_a_rival_rate_is_spread_over_the_squares_of_only_its_own_branch(tmp_path):
    sizes = {"type": "GR", "a": 2.0, "b": 1.0, "mMin": 5.0, "mMax": 5.1, "Δm": 0.1}
    mfds = [
        {"id": "M1:R1", "weight": 0.03, "value": sizes},
        {"id": "M2:R1", "weight": 0.10, "value": sizes},
        {"id": "M1:R2", "weight": 0.74, "value": sizes},
        {"id": "M1:R3", "weight": 0.13, "value": sizes | {"a": 3.0}},
    ]
    eastern_grid(tmp_path, 39.9, mfds)
    quakes = us.read_nshm(tmp_path, "texas", HERE, reach_km=100)
    np.testing.assert_allclose(quakes.rate, 0.5 * 10**-3.05 * np.array([1, 1, 10]))
    np.testing.assert_array_equal(quakes.branch, [0, 1, 2])


def test_a_square_near_the_site_is_cut_up_and_keeps_its_rate(tmp_path):
    sizes = {"type": "GR", "a": 2.0, "b": 1.0, "mMin": 5.0, "mMax": 5.1, "Δm": 0.1}
    config = GRID_CONFIG | {"smoothing-limit": 40.0}
    eastern_grid(tmp_path, 40.0, [{"id": "M1:R2", "weight": 0.74, "value": sizes}], config)
    quakes = us.read_nshm(tmp_path, "texas", HERE, reach_km=100, alike=0)
    assert len(quakes) == 16
    assert quakes.rate.sum() == pytest.approx(0.5 * 10**-3.05)
    # the 4 x 4 pieces are 1/40 of a degree apart, so the nearest is half that away, both ways
    nearest = np.hypot(0.0125, 0.0125 * np.cos(np.radians(40))) * KM_PER_DEGREE
    assert quakes.rjb.min() == pytest.approx(nearest, rel=1e-3)


def test_average_distance_to_a_break_that_could_point_any_way():
    assert us.average_distance(np.array([10.0]), 1e-6)[0] == pytest.approx(10)
    # a very long break is a line: 10 km times the average of |sin|
    assert us.average_distance(np.array([10.0]), 1e6)[0] == pytest.approx(20 / np.pi, rel=1e-3)
    # against drawing the angle at random
    angle = np.random.default_rng(1).uniform(0, 2 * np.pi, 200_000)
    along, across = 50 * np.cos(angle), 50 * np.sin(angle)
    drawn = np.hypot(np.maximum(np.abs(along) - 22, 0), across).mean()
    assert us.average_distance(np.array([50.0]), 44.0)[0] == pytest.approx(drawn, rel=2e-3)


def test_sloping_background_quakes_face_both_ways(tmp_path):
    grid = tmp_path / "active-crust" / "grid"
    config = GRID_CONFIG | {"rupture-scaling": "NSHM_POINT_WC94_LENGTH", "max-depth": 14.0}
    write(grid / "grid-config.json", config)
    write(grid / "features" / "all.geojson", feature(1, "Polygon", CONTINENT))
    sizes = {"type": "INCR", "magnitudes": [5.05]}
    sets = [{"id": 9, "feature": 1, "mfd-tree": "sizes", "grid-mfds": "rates.csv"}]
    write(grid / "west" / "rupture-sets.json", sets)
    write(grid / "west" / "mfd-map.json", {"sizes": [{"id": "M1", "weight": 1, "value": sizes}]})
    rows = "lon,lat,ss_wt,r_wt,n_wt,5.05\n-100.0,39.9,0.5,0.0,0.5,0.01\n"
    write(grid / "grid-data" / "rates.csv", rows)
    quakes = us.read_nshm(tmp_path, "arizona", HERE, reach_km=100)
    order = np.argsort(quakes.rx[:, 0])
    np.testing.assert_allclose(quakes.rate[order].sum(), 0.01)
    away = 0.1 * KM_PER_DEGREE
    width = 10 ** (0.69 * 5.05 - 3.22) / 1.5  # 1.23 km
    across = width * np.cos(np.radians(50))
    # half stand upright, a quarter slope away from the site, a quarter towards and under it
    assert sorted(quakes.rate) == pytest.approx([0.0025, 0.0025, 0.005])
    assert quakes.rx.max() == pytest.approx(away + across, rel=1e-3)
    over = quakes.rx[:, 0] > 0
    # straight above the far side of the slope: the nearest point is its bottom edge
    bottom = 5 + width * np.sin(np.radians(50))
    assert quakes.rrup[over, 0] == pytest.approx(np.hypot(away, bottom), rel=1e-3)
    assert set(quakes.rake) == {0.0, -90.0}


def test_distances_to_a_sloping_fault(tmp_path):
    # Runs north for 111 km, 20 km west of the site, and slopes 45 degrees down to the east
    west = -100 - 20 / (KM_PER_DEGREE * np.cos(np.radians(40)))
    fault = {"upper-depth": 0.0, "lower-depth": 10.0, "dip": 45.0, "rake": 90.0}
    eastern_fault(tmp_path, [[west, 39.5], [west, 40.5]], one_size(7.0, rate=1e-3), **fault)
    beyond = ("beyond", -100.0, 40.5 + 30 / KM_PER_DEGREE)
    quake = us.read_nshm(tmp_path, "texas", [*HERE, beyond], reach_km=100)
    assert len(quake) == 1 and quake.source_names == ("stable-crust/fault/KS/Big",)
    # the bottom edge is 10 km east of the top, so 10 km west of the site and 10 km down
    assert quake.rjb[0, 0] == pytest.approx(10, abs=0.1)
    assert quake.rrup[0, 0] == pytest.approx(np.hypot(10, 10), abs=0.1)
    assert quake.rx[0] == pytest.approx([20, 20], abs=0.2)
    assert quake.ry0[0] == pytest.approx([0, 30], abs=0.2)
    assert quake.rjb[0, 1] == pytest.approx(np.hypot(10, 30), abs=0.2)
    assert quake.width[0] == pytest.approx(10 * np.sqrt(2))
    assert quake.hypo_depth[0] == pytest.approx(5)


def test_uncertain_size_keeps_the_total_energy(tmp_path):
    config = {
        "epistemic-tree": [{"id": str(m), "weight": w, "value": m}
                           for m, w in ((-0.2, 0.2), (0.0, 0.6), (0.2, 0.2))],
        "aleatory-properties": {"size": 11, "nσ": 2, "σ": 0.12},
    }  # fmt: skip
    points = [[-100.2, 39.5], [-100.2, 40.5]]
    fault = {"upper-depth": 0.0, "lower-depth": 10.0, "dip": 90.0, "rake": 0.0}
    eastern_fault(tmp_path, points, one_size(7.0, rate=1e-3), config, **fault)
    quakes = us.read_nshm(tmp_path, "texas", HERE, reach_km=100)
    assert len(quakes) == 33
    energy = (quakes.rate * 10 ** (1.5 * quakes.mag)).sum()
    assert energy == pytest.approx(1e-3 * 10 ** (1.5 * 7.0))
    assert quakes.mag.max() == pytest.approx(7.0 + 0.2 + 2 * 0.12)


def test_trees_groups_scales_and_the_branch_where_nothing_happens(tmp_path):
    points = [[-100.2, 39.5], [-100.2, 40.5]]
    fault = {"upper-depth": 0.0, "lower-depth": 10.0, "dip": 90.0, "rake": 0.0}
    top = eastern_fault(tmp_path, points, one_size(7.0), **fault)
    write(top / "source-tree.json", tree(("yes", 0.4), (None, 0.6)))
    write(top / "yes" / "source-group.json", tree(("a", 1.0), ("b", 0.25), share="scale"))
    for name, rate in (("a", 1e-3), ("b", 4e-3)):
        write(top / "yes" / name / "rupture-set.json", {"id": 7, "mfd-tree": one_size(7.0)})
        write(top / "yes" / name / "rate-tree.json",
              [{"weight": 0.5, "value": rate}, {"weight": 0.5, "value": 0}])  # fmt: skip
    quakes = us.read_nshm(tmp_path, "texas", HERE, reach_km=100)
    # 0.4 * (0.5 * 0.001 + 0.25 * 0.5 * 0.004)
    assert quakes.rate.sum() == pytest.approx(0.4e-3)
    assert (quakes.branch == -1).all()


def test_joined_faults_break_together_and_the_nearest_piece_counts(tmp_path):
    system = tmp_path / "active-crust" / "fault" / "wus" / "avg"
    near = {"upper-depth": 0.0, "lower-depth": 10.0, "dip": 90.0, "aseismicity": 0.0}
    lons = [-101.0, -100.5, -100.1]
    pieces = [feature(i, "LineString", [[lon, 39.9], [lon, 40.1]], index=i,
                      **near, **{"dip-direction": 90.0}) for i, lon in enumerate(lons)]  # fmt: skip
    write(system / "sections.geojson", {"type": "FeatureCollection", "features": pieces})
    rows = "m,rate,depth,dip,width,rake,indices\n"
    rows += "7.0,1e-3,0,90,10,0,0:1\n7.5,1e-4,0,90,10,180,2:0\n7.2,1e-5,0,90,10,180,0:1-2\n"
    write(system / "ruptures.csv", rows)
    write(system / "rupture-set.json", {"id": 1})
    quakes = us.read_nshm(tmp_path, "arizona", HERE, reach_km=300)
    degree = KM_PER_DEGREE * np.cos(np.radians(40))
    order = np.argsort(quakes.mag)
    np.testing.assert_allclose(
        quakes.rjb[order, 0], np.array([0.5, 0.1, 0.1]) * degree, atol=0.05)  # fmt: skip
    np.testing.assert_allclose(quakes.rate[order], [1e-3, 1e-5, 1e-4])


def cascadia(folder, mfds):
    """A plate boundary 445 km long, 5 km deep at its western edge and 25 km deep at its eastern."""
    top = folder / "subduction" / "interface"
    write(top / "mfd-config.json", SURE)
    lines = [[[-125.0, 42.0, 5.0], [-125.0, 46.0, 5.0]], [[-124.0, 42.0, 25.0], [-124.0, 46.0, 25]]]
    write(top / "Cascadia" / "features" / "a.geojson", feature(3, "MultiLineString", lines))
    depths = tree(("bottom", 0.3), ("middle", 0.5), ("top", 0.2))
    write(top / "Cascadia" / "source-tree.json", depths)
    for name, rate in (("bottom", 1.0), ("middle", 2.0), ("top", 3.0)):
        write(top / "Cascadia" / name / "source-group.json", tree(("s", rate), share="scale"))
        write(top / "Cascadia" / name / "s" / "rupture-set.json",
              {"id": 5, "sections": [3], "mfd-tree": mfds})  # fmt: skip


def test_plate_boundary_quakes_slide_along_it_and_keep_their_rate(tmp_path):
    sizes = {"type": "GR", "a": 4.0, "b": 1.0, "mMin": 7.95, "mMax": 8.05, "Δm": 0.1}
    cascadia(tmp_path, [{"id": "B", "weight": 1.0, "value": sizes}])
    site = [("inland", -122.9, 45.5)]
    quakes = us.read_nshm(tmp_path, "oregon", site, reach_km=2000, alike=0)
    assert quakes.branch_weights == (0.3, 0.5, 0.2)
    for branch, scale in enumerate((1, 2, 3)):
        one = quakes.in_branch(branch)
        # M8 breaks 159 km (10^((8 - 4.94) / 1.39)), and has 286 km of room to slide in 5 km steps
        assert len(one) == 58
        assert one.rate.sum() == pytest.approx(scale * 1e-4)
    assert set(quakes.kind) == {1}
    assert quakes.ztor[0] == pytest.approx(5) and quakes.rake[0] == 90
    away = 1.1 * KM_PER_DEGREE * np.cos(np.radians(45.5))
    assert quakes.rrup.min() == pytest.approx(np.hypot(away, 25), rel=2e-3)


def test_a_whole_plate_boundary_quake_breaks_all_of_it(tmp_path):
    cascadia(tmp_path, one_size(9.0, rate=2e-3))
    quakes = us.read_nshm(tmp_path, "oregon", [("in", -122.9, 45.5)], reach_km=2000, alike=0)
    assert len(quakes) == 3
    np.testing.assert_allclose(quakes.rate, [2e-3, 4e-3, 6e-3])
    across = np.cos(np.radians(44)) * KM_PER_DEGREE  # a degree of longitude
    np.testing.assert_allclose(quakes.width, np.hypot(20, across), rtol=2e-3)


def test_quakes_in_the_sinking_plate_start_at_the_depth_the_model_gives(tmp_path):
    slab = tmp_path / "subduction" / "slab"
    config = {"rupture-scaling": "NSHM_SUB_GEOMAT_LENGTH", "max-width": 8.0,
              "focal-mech-tree": [{"id": "STRIKE_SLIP", "weight": 1.0}]}  # fmt: skip
    write(slab / "slab-config.json", config)
    write(slab / "features" / "or.geojson", feature(1, "Polygon", CONTINENT))
    write(slab / "grid-data" / "pdf.csv", "lon,lat,depth,pdf\n-100.0,40.3,45.0,0.25\n")
    sizes = {"type": "GR", "b": 0.8, "mMin": 5.0, "mMax": 5.1, "Δm": 0.1}
    write(slab / "OR" / "rupture-sets.json", [{"id": 2, "feature": 1, "spatial-pdf": "pdf.csv",
          "mfd-tree": [{"id": "M1", "weight": 1.0, "value": sizes}]}])  # fmt: skip
    write(slab / "OR" / "rate-tree.json", [{"id": "R1", "weight": 1.0, "value": 10.0}])
    quake = us.read_nshm(tmp_path, "oregon", HERE, reach_km=100)
    assert quake.rate == pytest.approx([0.25 * 10 * 10 ** (-0.8 * 5.05)])
    assert quake.rrup[0, 0] == pytest.approx(np.hypot(0.3 * KM_PER_DEGREE, 45), rel=1e-3)
    assert quake.kind[0] == 2 and quake.hypo_depth[0] == pytest.approx(49)


def test_a_region_that_is_not_in_the_us_model(tmp_path):
    with pytest.raises(ValueError, match="taiwan"):
        us.read_nshm(tmp_path, "taiwan", HERE, reach_km=100)


def test_a_zone_brings_its_own_rates(tmp_path):
    zone = tmp_path / "stable-crust" / "zone"
    write(zone / "zone-config.json", GRID_CONFIG)
    write(zone / "IL" / "Wabash" / "rates.csv", "lon,lat,rate\n-100.0,39.9,0.002\n")
    facts = {"rate": "rates.csv", "mfd-tree": one_size(7.0)}
    write(zone / "IL" / "Wabash" / "wabash.geojson", feature(1, "Polygon", CONTINENT, **facts))
    quake = us.read_nshm(tmp_path, "ohio", HERE, reach_km=100)
    assert quake.rate == pytest.approx([0.002])
    assert quake.source_names == ("stable-crust/zone/IL/Wabash",)


def test_a_fault_without_a_rate_is_an_error_and_not_left_out(tmp_path):
    fault = {"upper-depth": 0.0, "lower-depth": 10.0, "dip": 90.0, "rake": 0.0}
    eastern_fault(tmp_path, [[-100.2, 39.5], [-100.2, 40.5]], one_size(7.0), **fault)
    with pytest.raises(ValueError, match="no rate"):
        us.read_nshm(tmp_path, "texas", HERE, reach_km=100)


def test_a_copy_saved_by_hand_is_unpacked(tmp_path):
    with tarfile.open(tmp_path / us.SAVED_AS, "w:gz") as archive:
        for name in ("nshm-1/subduction/a.json", "nshm-1/README.md"):
            item = tarfile.TarInfo(name)
            item.size = 2
            archive.addfile(item, io.BytesIO(b"[]"))
    us.download(tmp_path)
    assert (tmp_path / "subduction" / "a.json").read_text() == "[]"
    assert not (tmp_path / "README.md").exists()


def test_a_refused_download_says_what_to_do(tmp_path, monkeypatch):
    def refuse(*_, **__):
        raise urllib.error.HTTPError(us.ARCHIVE, 403, "Forbidden", {}, None)

    monkeypatch.setattr(us.urllib.request, "urlopen", refuse)
    with pytest.raises(OSError, match="browser"):
        us.download(tmp_path)
