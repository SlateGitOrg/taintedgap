import numpy as np
import pytest

from taintedgap.decompose import decompose_all, oaxaca_twofold


def test_oaxaca_fixture():
    x_m = np.column_stack([np.ones(4), [1, 3, 5, 7]])
    y_m = np.array([3.00, 3.10, 3.20, 3.30])
    x_f = np.column_stack([np.ones(3), [1, 2, 3]])
    y_f = np.array([2.95, 3.00, 3.05])
    result = oaxaca_twofold(y_m, x_m, y_f, x_f, ["intercept", "experience"])
    assert result.raw == pytest.approx(0.15, abs=1e-10)
    assert result.explained == pytest.approx(0.10, abs=1e-10)
    assert result.unexplained == pytest.approx(0.05, abs=1e-10)
    assert result.detailed["experience"] == pytest.approx(0.10, abs=1e-10)
    assert result.detailed["intercept"] == pytest.approx(0.0, abs=1e-12)


def test_oaxaca_identity_holds_on_random_data():
    rng = np.random.default_rng(11)
    x_m = np.column_stack([np.ones(40), rng.normal(size=(40, 3))])
    x_f = np.column_stack([np.ones(25), rng.normal(0.5, 1, size=(25, 3))])
    y_m = x_m @ [1, 0.5, -0.2, 0.1] + rng.normal(0, 0.1, 40)
    y_f = x_f @ [0.9, 0.4, -0.1, 0.2] + rng.normal(0, 0.1, 25)
    result = oaxaca_twofold(y_m, x_m, y_f, x_f)
    assert result.explained + result.unexplained == pytest.approx(result.raw, abs=1e-10)


def test_no_composition_difference_means_everything_is_unexplained():
    x = np.column_stack([np.ones(4), [1, 2, 3, 4]])
    y_m = np.array([2.0, 2.1, 2.2, 2.3]) + 0.2
    y_f = np.array([2.0, 2.1, 2.2, 2.3])
    result = oaxaca_twofold(y_m, x, y_f, x)
    assert result.explained == pytest.approx(0.0, abs=1e-12)
    assert result.unexplained == pytest.approx(0.2, abs=1e-10)


@pytest.fixture(scope="module")
def decomposition(workforce, config):
    return decompose_all(workforce, config)


def test_seeded_overall_identities(decomposition):
    overall, _ = decomposition
    assert overall.explained + overall.unexplained == pytest.approx(overall.raw, abs=1e-10)
    assert sum(overall.detailed.values()) == pytest.approx(overall.explained, abs=1e-10)


def test_seeded_family_identities(decomposition):
    _, per_family = decomposition
    assert len(per_family) == 14
    for dec in per_family.values():
        assert dec.explained + dec.unexplained == pytest.approx(dec.raw, abs=1e-10)
        assert sum(dec.detailed.values()) == pytest.approx(dec.explained, abs=1e-10)


def test_composition_explains_most_of_the_raw_gap(decomposition):
    overall, _ = decomposition
    assert overall.explained_share >= 0.7
    assert max(overall.detailed, key=lambda k: abs(overall.detailed[k])) == "job_family"


def test_pharmacy_gap_is_unexplained(decomposition):
    _, per_family = decomposition
    pharmacy = per_family["pharmacy"]
    assert pharmacy.unexplained > 0.05
    assert abs(pharmacy.explained) < 0.02


def test_detailed_contributions_do_not_depend_on_the_omitted_category(workforce, config):
    # Sum-to-zero coding omits the last category in sorted order. Renaming the sites in
    # reverse order changes which site is omitted, yet every detailed contribution must stay put.
    sites = sorted(workforce["site"].unique())
    renamed = dict(zip(sites, reversed(sites), strict=True))
    flipped = workforce.assign(site=workforce["site"].map(renamed))
    base, _ = decompose_all(workforce, config)
    other, _ = decompose_all(flipped, config)
    assert set(base.detailed) == set(other.detailed)
    for factor, value in base.detailed.items():
        assert other.detailed[factor] == pytest.approx(value, abs=1e-10)
    assert base.detailed["site"] != 0.0
