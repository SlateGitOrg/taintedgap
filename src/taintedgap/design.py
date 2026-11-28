"""Design matrices for the pay models.

Categories with fewer than ``min_count`` rows are merged into a neighbour so that no
single observation owns a coefficient (which would give it leverage 1 and break the HC3
standard errors).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from taintedgap.config import AuditConfig

INTERCEPT = "intercept"
FAMILY = "job_family"


@dataclass(frozen=True)
class Design:
    matrix: pd.DataFrame
    column_factor: dict[str, str]


def merge_rare(series: pd.Series, *, ordered: bool, min_count: int) -> pd.Series:
    counts = series.value_counts()
    big = sorted(counts[counts >= min_count].index)
    if not big or len(big) == len(counts):
        return series
    most_frequent = sorted(big, key=lambda c: (-int(counts[c]), c))[0]
    mapping = {}
    for category in counts.index:
        if category in big:
            mapping[category] = category
        elif ordered:
            mapping[category] = min(big, key=lambda b: (abs(b - category), b))
        else:
            mapping[category] = most_frequent
    return series.map(mapping)


def _dummies(
    series: pd.Series, name: str, *, ordered: bool, coding: str, min_count: int
) -> pd.DataFrame:
    merged = merge_rare(series, ordered=ordered, min_count=min_count)
    counts = merged.value_counts()
    categories = sorted(counts.index)
    if len(categories) < 2:
        return pd.DataFrame(index=series.index)
    if coding == "effects":
        base = categories[-1]
    else:
        base = sorted(categories, key=lambda c: (-int(counts[c]), c))[0]
    columns = {}
    for category in categories:
        if category == base:
            continue
        column = (merged == category).astype(float)
        if coding == "effects":
            column = column - (merged == base).astype(float)
        columns[f"{name}={category}"] = column
    return pd.DataFrame(columns, index=series.index)


def build_design(
    frame: pd.DataFrame,
    config: AuditConfig,
    *,
    include_family: bool,
    extra: tuple[str, ...] = (),
    coding: str = "treatment",
) -> Design:
    """Intercept plus legitimate factors (and optional extra numeric controls).

    The group indicator is not part of the design; callers append it.
    ``coding`` is "treatment" (most frequent category omitted) or "effects"
    (sum-to-zero), the latter making detailed decomposition independent of the base.
    """
    parts = [pd.DataFrame({INTERCEPT: np.ones(len(frame))}, index=frame.index)]
    owner = {INTERCEPT: INTERCEPT}
    min_count = config.min_group_size
    if include_family:
        block = _dummies(frame[FAMILY], FAMILY, ordered=False, coding=coding, min_count=min_count)
        parts.append(block)
        owner.update({c: FAMILY for c in block.columns})
    for factor in config.factors:
        values = frame[factor.name]
        if factor.kind == "numeric":
            numeric = values.astype(float)
            if factor.cap is not None:
                numeric = numeric.clip(upper=factor.cap)
            block = pd.DataFrame({factor.name: numeric}, index=frame.index)
        else:
            block = _dummies(
                values,
                factor.name,
                ordered=factor.kind == "ordinal",
                coding=coding,
                min_count=min_count,
            )
        parts.append(block)
        owner.update({c: factor.name for c in block.columns})
    for name in extra:
        parts.append(pd.DataFrame({name: frame[name].astype(float)}, index=frame.index))
        owner[name] = name
    return Design(pd.concat(parts, axis=1), owner)
