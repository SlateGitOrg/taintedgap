import numpy as np
import pandas as pd
import pytest

from taintedgap.config import default_config
from taintedgap.data import with_pay
from taintedgap.metrics import category_rows, compute_metrics, gap, pay_quartiles, quartile_rows


def make_frame(pay, genders, *, family="a", level=1, allowance=None):
    n = len(pay)
    return with_pay(
        pd.DataFrame(
            {
                "employee_id": [f"E{i:03d}" for i in range(n)],
                "gender": genders,
                "job_family": family,
                "level": level,
                "hourly_base_pay": pay,
                "hourly_shift_allowance": allowance if allowance is not None else [0.0] * n,
            }
        )
    )


def test_directive_fixture_mean_and_median_gap():
    men = [20, 30, 40, 50]
    women = [18, 27, 33]
    assert gap(np.array(men), np.array(women), "mean") == pytest.approx(0.25714, abs=1e-3)
    assert gap(np.array(men), np.array(women), "median") == pytest.approx(0.22857, abs=1e-3)


def test_gap_is_negative_when_women_earn_more():
    assert gap(np.array([10.0, 10.0]), np.array([12.0, 12.0]), "mean") == pytest.approx(-0.2)


def test_gap_is_undefined_when_men_reference_is_zero():
    assert gap(np.zeros(3), np.array([1.0, 2.0]), "median") is None


def test_quartile_fixture_bands_of_two():
    frame = make_frame(list(range(10, 18)), list("FMFMFMFM"))
    bands = pay_quartiles(frame)
    assert bands.tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    rows = quartile_rows(frame)
    assert [r.n for r in rows] == [2, 2, 2, 2]
    assert [r.female_pct for r in rows] == [50.0, 50.0, 50.0, 50.0]


def test_quartile_ties_follow_employee_id():
    frame = make_frame([10.0] * 4 + [20.0] * 4, list("FFMMFMMM"))
    bands = pay_quartiles(frame)
    # all pay values tie inside each half, so the id order decides the band
    assert bands.tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    for row in quartile_rows(frame):
        assert row.female_pct + row.male_pct == pytest.approx(100.0)


def test_quartile_assignment_is_independent_of_row_order():
    frame = make_frame([10.0, 10.0, 10.0, 10.0, 11, 12, 13, 14], list("FMFMFMFM"))
    shuffled = frame.sample(frac=1.0, random_state=3)
    expected = pay_quartiles(frame)
    assert pay_quartiles(shuffled).sort_index().tolist() == expected.tolist()


def test_total_pay_includes_shift_allowance():
    frame = make_frame([10.0, 20.0], ["M", "F"], allowance=[1.0, 2.5])
    assert frame["total_pay"].tolist() == [11.0, 22.5]


def test_allowance_gap_uses_allowance_component_only():
    frame = make_frame([10.0] * 4, list("MMFF"), allowance=[2.0, 2.0, 1.0, 0.0])
    result = compute_metrics(frame, default_config())
    assert result.allowance_mean_gap == pytest.approx(0.75)
    assert result.allowance_median_gap == pytest.approx(0.75)


def test_categories_with_few_of_a_gender_are_suppressed():
    genders = list("FFFFF") + list("MMMM")  # only 4 men
    frame = make_frame([10.0] * 9, genders)
    rows = category_rows(frame, default_config())
    assert len(rows) == 1
    assert rows[0].suppressed and rows[0].mean_gap is None and not rows[0].flagged


def with_female_pay(pay_men, pay_women):
    genders = ["M"] * 5 + ["F"] * 5
    return make_frame([pay_men] * 5 + [pay_women] * 5, genders)


@pytest.mark.parametrize(
    ("women_pay", "flagged"),
    [(100.0, False), (96.0, False), (95.0, True), (90.0, True), (106.0, True), (104.0, False)],
)
def test_flag_fires_at_five_percent_in_either_direction(women_pay, flagged):
    rows = category_rows(with_female_pay(100.0, women_pay), default_config())
    assert rows[0].flagged is flagged


def test_seeded_overall_gap_is_above_eight_percent(workforce, config):
    result = compute_metrics(workforce, config)
    assert result.mean_gap > 0.08
    assert result.median_gap > 0.08
    assert result.n_female + result.n_male == 3800


def test_seeded_quartiles_are_equal_sized_and_sum_to_100(workforce):
    rows = quartile_rows(workforce)
    assert [r.n for r in rows] == [950, 950, 950, 950]
    assert all(r.female_pct + r.male_pct == pytest.approx(100.0) for r in rows)
    assert rows[0].female_pct > rows[3].female_pct


def test_laboratory_level_three_is_flagged_with_women_ahead(workforce, config):
    rows = {r.key: r for r in category_rows(workforce, config)}
    lab = rows[("laboratory", 3)]
    assert lab.flagged
    assert lab.mean_gap <= -0.05
