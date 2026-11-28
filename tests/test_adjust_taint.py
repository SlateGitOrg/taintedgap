import numpy as np
import pytest

from taintedgap.adjust import adjust_by_family, fit_gap
from taintedgap.data import with_pay
from taintedgap.taint import taint_screen

PHARMACY = "pharmacy"
FACILITIES = "facilities_engineering"
IT = "information_technology"


def by_family(adjusted):
    return {row.family: row for row in adjusted.families}


def test_pharmacy_adjusted_gap_recovers_the_planted_six_percent(adjusted):
    # The planted ratio is 0.94. The seeded estimate is -7.57%, 1.57 points from -6%, which is
    # sampling error with 94 women and 56 men; asserting the planted value lies inside the 95%
    # interval, rather than a tight band around one draw, keeps the test valid if the random
    # stream changes across numpy versions.
    pharmacy = by_family(adjusted)[PHARMACY]
    fit = pharmacy.fit
    low, high = fit.coef - 1.96 * fit.se, fit.coef + 1.96 * fit.se
    assert low <= np.log(0.94) <= high
    assert fit.pct == pytest.approx(-0.06, abs=0.04)
    assert fit.p < 0.001


def test_significant_families_after_bh_with_rating_excluded(adjusted):
    rows = by_family(adjusted)
    for name in (PHARMACY, FACILITIES, IT):
        assert rows[name].significant
        assert rows[name].fit.coef < 0
    significant = {name for name, row in rows.items() if row.significant}
    assert significant <= {PHARMACY, FACILITIES, IT, "laboratory"}


def test_q_values_are_at_least_p_values(adjusted):
    for row in adjusted.families:
        assert row.q >= row.fit.p - 1e-12


def test_overall_adjusted_gap_is_small(adjusted):
    assert abs(adjusted.overall.pct) < 0.03


def test_adjusted_gap_pct_is_the_pay_ratio_of_comparable_women_to_men(workforce, config):
    pharmacy = workforce[workforce["job_family"] == PHARMACY]
    before = fit_gap(pharmacy, config, include_family=False)
    raw = pharmacy.drop(columns=["total_pay", "log_pay", "female"])
    women = (raw["gender"] == "F").to_numpy()
    for column in ("hourly_base_pay", "hourly_shift_allowance"):
        raw.loc[women, column] = raw.loc[women, column] * 1.10
    after = fit_gap(with_pay(raw), config, include_family=False)
    # Raising every woman's pay by 10% multiplies the women-to-men ratio by exactly 1.10.
    assert 1 + after.pct == pytest.approx((1 + before.pct) * 1.10, rel=1e-9)


@pytest.fixture(scope="module")
def ungated(workforce, config):
    return adjust_by_family(workforce, config, config.rating_column, screen=False)


def test_including_rating_shrinks_the_facilities_gap_by_sixty_percent(ungated):
    row = by_family(ungated)[FACILITIES]
    assert abs(row.fit_with.pct) <= 0.4 * abs(row.fit.pct)


def test_screen_withholds_rating_where_tainted_and_admits_it_elsewhere(adjusted):
    rows = by_family(adjusted)
    for name in (FACILITIES, IT):
        assert rows[name].control_tainted
        assert rows[name].fit_with is None
    for name, row in rows.items():
        if name not in (FACILITIES, IT):
            assert not row.control_tainted
            assert row.fit_with is not None
    assert adjusted.control_tainted
    assert adjusted.overall_with is None


def test_gated_model_admits_a_cleared_control_everywhere(workforce, config):
    result = adjust_by_family(workforce, config, "years_in_role")
    assert not result.control_tainted
    assert result.overall_with is not None
    assert all(r.fit_with is not None for r in result.families if not r.suppressed)


def test_rating_does_not_move_the_pharmacy_gap_much(adjusted):
    row = by_family(adjusted)[PHARMACY]
    assert abs(row.fit_with.pct - row.fit.pct) < 0.02


@pytest.fixture(scope="module")
def screen(workforce, config):
    return taint_screen(workforce, config, ("performance_rating",))


def test_taint_flags_rating_in_facilities_and_it_only(screen):
    assert {r.family for r in screen if r.tainted} == {FACILITIES, IT}


def test_taint_female_coefficient_is_negative_where_planted(screen):
    rows = {r.family: r for r in screen}
    assert rows[FACILITIES].coef < -0.4
    assert rows[IT].coef < -0.4


def test_taint_shrink_reports_share_of_gap_removed(screen):
    rows = {r.family: r for r in screen}
    assert rows[FACILITIES].shrink >= 0.6
    assert rows[IT].shrink >= 0.6
    assert rows[FACILITIES].shrink == pytest.approx(
        1 - abs(rows[FACILITIES].gap_with) / abs(rows[FACILITIES].gap_without)
    )


def test_untainted_candidate_is_not_flagged(workforce, config):
    rows = taint_screen(workforce, config, ("years_in_role",))
    assert not any(r.tainted for r in rows)
    assert len(rows) == 14


def test_taint_screen_covers_every_configured_candidate(workforce, config):
    rows = taint_screen(workforce, config)
    assert {r.control for r in rows} == set(config.candidates)
