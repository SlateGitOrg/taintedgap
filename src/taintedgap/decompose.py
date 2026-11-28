"""Twofold Oaxaca-Blinder decomposition of the mean log-pay gap (men minus women).

The reference coefficients are pooled coefficients from a regression that includes the
group indicator, so the indicator's own coefficient is not spread over the explained part.
Explained plus unexplained equals the raw gap exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from taintedgap.adjust import family_names
from taintedgap.config import AuditConfig
from taintedgap.design import FAMILY, INTERCEPT, build_design


@dataclass(frozen=True)
class Decomposition:
    raw: float
    explained: float
    unexplained: float
    detailed: dict[str, float]
    n_female: int
    n_male: int

    @property
    def explained_share(self) -> float:
        return self.explained / self.raw if self.raw else float("nan")


def oaxaca_twofold(
    y_male: np.ndarray,
    x_male: np.ndarray,
    y_female: np.ndarray,
    x_female: np.ndarray,
    column_factor: list[str] | None = None,
) -> Decomposition:
    """Decompose mean(y_male) - mean(y_female). Matrices include the intercept column."""
    y_male = np.asarray(y_male, dtype=float)
    y_female = np.asarray(y_female, dtype=float)
    x_male = np.asarray(x_male, dtype=float)
    x_female = np.asarray(x_female, dtype=float)
    pooled_x = np.vstack([x_male, x_female])
    group = np.concatenate([np.zeros(len(y_male)), np.ones(len(y_female))])
    pooled = np.column_stack([pooled_x, group])
    pooled_y = np.concatenate([y_male, y_female])
    reference = np.linalg.lstsq(pooled, pooled_y, rcond=None)[0][:-1]
    beta_male = np.linalg.lstsq(x_male, y_male, rcond=None)[0]
    beta_female = np.linalg.lstsq(x_female, y_female, rcond=None)[0]
    mean_male = x_male.mean(axis=0)
    mean_female = x_female.mean(axis=0)
    contributions = (mean_male - mean_female) * reference
    explained = float(contributions.sum())
    unexplained = float(
        mean_male @ (beta_male - reference) + mean_female @ (reference - beta_female)
    )
    names = column_factor or [f"x{i}" for i in range(len(reference))]
    detailed: dict[str, float] = {}
    for name, value in zip(names, contributions, strict=True):
        detailed[name] = detailed.get(name, 0.0) + float(value)
    return Decomposition(
        raw=float(y_male.mean() - y_female.mean()),
        explained=explained,
        unexplained=unexplained,
        detailed=detailed,
        n_female=len(y_female),
        n_male=len(y_male),
    )


def decompose_frame(
    frame: pd.DataFrame, config: AuditConfig, *, include_family: bool
) -> Decomposition:
    design = build_design(frame, config, include_family=include_family, coding="effects")
    matrix = design.matrix
    order = list(matrix.columns)
    factors = [design.column_factor[c] for c in order]
    is_female = frame["female"].to_numpy() == 1.0
    result = oaxaca_twofold(
        frame.loc[~is_female, "log_pay"].to_numpy(),
        matrix.loc[~is_female].to_numpy(),
        frame.loc[is_female, "log_pay"].to_numpy(),
        matrix.loc[is_female].to_numpy(),
        factors,
    )
    detailed = {k: v for k, v in result.detailed.items() if k != INTERCEPT}
    return Decomposition(
        result.raw, result.explained, result.unexplained, detailed, result.n_female, result.n_male
    )


def decompose_all(
    frame: pd.DataFrame, config: AuditConfig
) -> tuple[Decomposition, dict[str, Decomposition | None]]:
    overall = decompose_frame(frame, config, include_family=True)
    per_family: dict[str, Decomposition | None] = {}
    for family in family_names(frame):
        sub = frame[frame[FAMILY] == family]
        n_female = int(sub["female"].sum())
        if min(n_female, len(sub) - n_female) < config.min_group_size:
            per_family[family] = None
        else:
            per_family[family] = decompose_frame(sub, config, include_family=False)
    return overall, per_family
