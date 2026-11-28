import pytest

from taintedgap.adjust import adjust_by_family, fit_gap
from taintedgap.remediate import band_candidates, remediate, significant_families

TREATED = ("pharmacy", "facilities_engineering", "information_technology")


def refit(frame, config, family):
    return fit_gap(frame[frame["job_family"] == family], config, include_family=False)


@pytest.fixture(scope="module")
def uniform(workforce, config):
    return remediate(workforce, config, "uniform")


@pytest.fixture(scope="module")
def band(workforce, config):
    return remediate(workforce, config, "band")


def test_significant_families_exclude_rating(workforce, config):
    names = {row.family for row in significant_families(workforce, config)}
    assert set(TREATED) <= names
    assert names <= set(TREATED) | {"laboratory"}


def test_uniform_zeroes_the_refitted_coefficients(uniform, config):
    for family in TREATED:
        assert refit(uniform.frame_after, config, family).coef == pytest.approx(0.0, abs=1e-10)


def test_uniform_raises_only_the_disadvantaged_gender(uniform, workforce):
    changed = uniform.frame_after["total_pay"] > workforce["total_pay"] * (1 + 1e-12)
    for family in uniform.families:
        in_family = workforce["job_family"] == family.family
        genders = set(workforce.loc[changed & in_family, "gender"])
        assert genders == {family.raised_gender}
        assert family.n_raised == int((changed & in_family).sum())
    assert not changed[~workforce["job_family"].isin([f.family for f in uniform.families])].any()


def test_uniform_cost_matches_the_definition(uniform, workforce):
    diff = uniform.frame_after["total_pay"] - workforce["total_pay"]
    expected = float((diff * workforce["contracted_hours"] * 52).sum())
    assert uniform.annual_cost == pytest.approx(expected, rel=1e-9)
    assert uniform.annual_cost == pytest.approx(sum(f.annual_cost for f in uniform.families))


def test_uniform_barely_moves_the_raw_gap(uniform):
    # the raw gap is composition, so closing the adjusted gap changes it very little
    assert abs(uniform.metrics_after.mean_gap - uniform.metrics_before.mean_gap) < 0.02


def test_band_costs_less_than_uniform_and_shrinks_pharmacy(band, uniform):
    assert 0 < band.annual_cost < uniform.annual_cost
    before = next(f for f in band.families if f.family == "pharmacy")
    assert abs(before.gap_after) < abs(before.gap_before)


def test_band_candidates_are_unique_raises(band, workforce, config):
    candidates = band_candidates(workforce, config)
    assert (candidates["multiplier"] > 1.0).all()
    assert candidates["employee_id"].is_unique
    assert band.n_raised == len(candidates)


def test_band_budget_never_overspends_and_gap_is_non_increasing(workforce, config, band):
    magnitudes = []
    previous_cost = 0.0
    for share in (0.05, 0.1, 0.2, 0.35, 0.6):
        budget = share * band.annual_cost
        result = remediate(workforce, config, "band", budget)
        assert result.annual_cost <= budget + 1e-6
        assert result.annual_cost >= previous_cost
        previous_cost = result.annual_cost
        magnitudes.append(abs(refit(result.frame_after, config, "pharmacy").pct))
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert magnitudes[-1] < magnitudes[0]


def test_budget_picks_largest_relative_shortfalls_first(workforce, config, band):
    candidates = band_candidates(workforce, config).sort_values(
        ["multiplier", "employee_id"], ascending=[False, True]
    )
    result = remediate(workforce, config, "band", 0.1 * band.annual_cost)
    raised = result.frame_after["total_pay"] > workforce["total_pay"] * (1 + 1e-12)
    chosen = set(workforce.loc[raised, "employee_id"])
    assert chosen == set(candidates["employee_id"].iloc[: result.n_raised])


def test_zero_budget_raises_nobody(workforce, config):
    result = remediate(workforce, config, "band", 0.0)
    assert result.n_raised == 0 and result.annual_cost == 0.0


def test_budget_larger_than_the_plan_equals_the_full_plan(workforce, config, band):
    result = remediate(workforce, config, "band", 10 * band.annual_cost)
    assert result.annual_cost == pytest.approx(band.annual_cost)
    assert result.n_raised == band.n_raised


def test_invalid_requests_are_rejected(workforce, config):
    with pytest.raises(ValueError, match="band plan only"):
        remediate(workforce, config, "uniform", 1000.0)
    with pytest.raises(ValueError, match="plan must be"):
        remediate(workforce, config, "other")
    with pytest.raises(ValueError, match="negative"):
        remediate(workforce, config, "band", -1.0)


def test_precomputed_audit_gives_identical_remediation(workforce, config, band):
    before = adjust_by_family(workforce, config)
    again = remediate(workforce, config, "band", before=before)
    assert again.annual_cost == band.annual_cost
    assert again.frame_after["total_pay"].equals(band.frame_after["total_pay"])
    assert [r.family for r in significant_families(workforce, config, before)] == [
        r.family for r in significant_families(workforce, config)
    ]


def test_remediation_is_deterministic(workforce, config):
    first = remediate(workforce, config, "band", 200_000.0)
    second = remediate(workforce, config, "band", 200_000.0)
    assert first.annual_cost == second.annual_cost
    assert first.frame_after["total_pay"].equals(second.frame_after["total_pay"])
