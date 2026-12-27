import numpy as np
import pytest

from chipquake_sim.parts import ANY_BRANCH, Downtime, Ruptures


def quakes(n=3, s=2, **change):
    one, two = np.ones(n), np.full((n, s), 20.0)
    parts = dict(
        region="here",
        sites=tuple("ab"[:s]),
        branch_weights=(0.4, 0.6),
        source_names=("fault",),
        rate=one * 0.01,
        mag=one * 6,
        rake=one * 90,
        dip=one * 45,
        ztor=one * 5,
        width=one * 10,
        hypo_lon=one,
        hypo_lat=one,
        hypo_depth=one * 10,
        kind=np.zeros(n, int),
        branch=np.array([ANY_BRANCH, 0, 1][:n]),
        source=np.zeros(n, int),
        rrup=two,
        rjb=two - 5,
        rx=two,
        ry0=two * 0,
        rhypo=two + 5,
    )
    return Ruptures(**(parts | change))


def test_a_branch_keeps_its_own_quakes_and_the_shared_ones():
    assert list(quakes().in_branch(0).branch) == [ANY_BRANCH, 0]


def test_saving_and_loading_changes_nothing(tmp_path):
    quakes().save(tmp_path / "q.npz")
    back = Ruptures.load(tmp_path / "q.npz")
    assert back.sites == ("a", "b") and back.branch_weights == (0.4, 0.6)
    assert np.array_equal(back.rjb, quakes().rjb)


@pytest.mark.parametrize(
    "change",
    [
        {"rate": np.array([0.1, 0, 0.1])},
        {"rate": np.ones(2)},
        {"branch_weights": (0.5, 0.6)},
        {"branch": np.array([0, 1, 2])},
        {"kind": np.array([0, 1, 3])},
        {"source": np.array([0, 0, 1])},
        {"rjb": np.full((3, 2), 30.0)},
        {"mag": np.array([6, np.nan, 6])},
    ],
)
def test_quakes_that_make_no_sense_are_refused(change):
    with pytest.raises(ValueError):
        quakes(**change)


def test_a_plant_cannot_be_back_to_normal_before_it_restarts():
    with pytest.raises(ValueError):
        Downtime(np.array([[5.0]]), np.array([[4.0]]))


def test_downtime_refuses_numbers_that_are_missing():
    with pytest.raises(ValueError):
        Downtime(np.array([[np.nan]]), np.array([[np.nan]]))
