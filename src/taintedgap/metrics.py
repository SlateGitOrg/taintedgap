"""Directive-style gender pay gap metrics on total hourly pay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from taintedgap.config import AuditConfig


def gap(male: np.ndarray | pd.Series, female: np.ndarray | pd.Series, stat: str) -> float | None:
    """(men - women) / men for the mean or median; None when the men's figure is zero."""
    func = np.mean if stat == "mean" else np.median
    reference = float(func(male))
    if reference == 0.0:
        return None
    return (reference - float(func(female))) / reference


def pay_quartiles(frame: pd.DataFrame, pay_col: str = "total_pay") -> pd.Series:
    """Band 1 (lowest) to 4 by pay; ties broken by employee id, bands equal in size."""
    ranked = frame.sort_values([pay_col, "employee_id"], kind="mergesort")
    position = np.arange(len(ranked))
    bands = pd.Series(position * 4 // len(ranked) + 1, index=ranked.index)
    return bands.reindex(frame.index)


@dataclass(frozen=True)
class QuartileRow:
    band: int
    n: int
    female_pct: float
    male_pct: float


@dataclass(frozen=True)
class CategoryRow:
    key: tuple
    n_female: int
    n_male: int
    suppressed: bool
    mean_gap: float | None
    median_gap: float | None
    flagged: bool


@dataclass(frozen=True)
class Metrics:
    n_female: int
    n_male: int
    mean_gap: float | None
    median_gap: float | None
    allowance_mean_gap: float | None
    allowance_median_gap: float | None
    quartiles: tuple[QuartileRow, ...]
    categories: tuple[CategoryRow, ...]


def quartile_rows(frame: pd.DataFrame, pay_col: str = "total_pay") -> tuple[QuartileRow, ...]:
    bands = pay_quartiles(frame, pay_col)
    rows = []
    for band in (1, 2, 3, 4):
        in_band = frame.loc[bands == band]
        n = len(in_band)
        female = int(in_band["female"].sum())
        rows.append(QuartileRow(band, n, 100.0 * female / n, 100.0 * (n - female) / n))
    return tuple(rows)


def category_rows(frame: pd.DataFrame, config: AuditConfig) -> tuple[CategoryRow, ...]:
    rows = []
    for key, sub in frame.groupby(list(config.category), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        female = sub["female"] == 1.0
        n_female, n_male = int(female.sum()), int((~female).sum())
        if min(n_female, n_male) < config.min_group_size:
            rows.append(CategoryRow(key, n_female, n_male, True, None, None, False))
            continue
        mean_gap = gap(sub.loc[~female, "total_pay"], sub.loc[female, "total_pay"], "mean")
        median_gap = gap(sub.loc[~female, "total_pay"], sub.loc[female, "total_pay"], "median")
        flagged = mean_gap is not None and abs(mean_gap) >= config.gap_threshold
        rows.append(CategoryRow(key, n_female, n_male, False, mean_gap, median_gap, flagged))
    return tuple(rows)


def compute_metrics(frame: pd.DataFrame, config: AuditConfig) -> Metrics:
    female = frame["female"] == 1.0
    pay_m, pay_f = frame.loc[~female, "total_pay"], frame.loc[female, "total_pay"]
    all_m = frame.loc[~female, "hourly_shift_allowance"]
    all_f = frame.loc[female, "hourly_shift_allowance"]
    return Metrics(
        n_female=int(female.sum()),
        n_male=int((~female).sum()),
        mean_gap=gap(pay_m, pay_f, "mean"),
        median_gap=gap(pay_m, pay_f, "median"),
        allowance_mean_gap=gap(all_m, all_f, "mean"),
        allowance_median_gap=gap(all_m, all_f, "median"),
        quartiles=quartile_rows(frame),
        categories=category_rows(frame, config),
    )
