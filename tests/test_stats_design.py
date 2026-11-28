import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

from taintedgap.config import default_config
from taintedgap.design import build_design, merge_rare
from taintedgap.stats import benjamini_hochberg


def test_bh_matches_known_values():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_bh_matches_scipy_on_random_pvalues():
    p = np.random.default_rng(5).uniform(size=40) ** 2
    assert benjamini_hochberg(p) == pytest.approx(false_discovery_control(p, method="bh"))


def test_bh_is_capped_at_one_and_handles_empty():
    assert benjamini_hochberg([0.9, 0.95]).max() <= 1.0
    assert benjamini_hochberg([]).size == 0


def test_merge_rare_ordinal_goes_to_nearest_level():
    levels = pd.Series([1] * 6 + [2] * 1 + [3] * 6 + [6] * 2)
    merged = merge_rare(levels, ordered=True, min_count=5)
    assert sorted(merged.unique()) == [1, 3]
    assert merged.iloc[6] == 1  # tie between 1 and 3 goes to the lower level
    assert (merged.iloc[-2:] == 3).all()


def test_merge_rare_nominal_goes_to_most_frequent():
    sites = pd.Series(["a"] * 7 + ["b"] * 6 + ["c"] * 2)
    merged = merge_rare(sites, ordered=False, min_count=5)
    assert set(merged.unique()) == {"a", "b"}
    assert (merged.iloc[-2:] == "a").all()


def test_effects_coding_columns_have_zero_total_weight_on_base():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "job_family": "x",
            "level": rng.choice([1, 2, 3], 60),
            "site": rng.choice(["n", "s"], 60),
            "shift_pattern": rng.choice(["day", "night"], 60),
            "years_experience": rng.uniform(0, 30, 60),
        }
    )
    design = build_design(frame, default_config(), include_family=False, coding="effects")
    assert design.matrix.filter(like="level=").shape[1] == 2
    # effects coding: the last category is the base, coded -1 on every column
    block = design.matrix.filter(like="site=")
    assert set(np.unique(block.to_numpy())) <= {-1.0, 0.0, 1.0}
    assert design.matrix["years_experience"].max() <= 20.0  # cap from the config
    assert design.column_factor["site=n"] == "site"
    assert (design.matrix.loc[frame["site"] == "s", "site=n"] == -1.0).all()


def test_treatment_coding_omits_most_frequent_category():
    frame = pd.DataFrame(
        {
            "job_family": "x",
            "level": [1] * 10 + [2] * 20 + [3] * 8,
            "site": "n",
            "shift_pattern": "day",
            "years_experience": 5.0,
        }
    )
    design = build_design(frame, default_config(), include_family=False)
    assert "level=2" not in design.matrix.columns
    assert {"level=1", "level=3"} <= set(design.matrix.columns)
