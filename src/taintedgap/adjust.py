"""Adjusted pay gap: OLS of log hourly pay on legitimate factors plus a female indicator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from taintedgap.config import AuditConfig
from taintedgap.design import FAMILY, build_design
from taintedgap.stats import benjamini_hochberg


@dataclass(frozen=True)
class GapFit:
    coef: float
    se: float
    p: float
    n: int
    n_female: int
    n_male: int

    @property
    def pct(self) -> float:
        """Women's pay relative to comparable men; negative means women are paid less."""
        return float(np.expm1(self.coef))


@dataclass(frozen=True)
class FamilyGap:
    family: str
    n_female: int
    n_male: int
    suppressed: bool
    fit: GapFit | None
    fit_with: GapFit | None
    q: float | None
    significant: bool
    control_tainted: bool = False


@dataclass(frozen=True)
class AdjustResult:
    overall: GapFit
    overall_with: GapFit | None
    control: str | None
    families: tuple[FamilyGap, ...]
    control_tainted: bool = False


def fit_indicator(y: pd.Series, design: pd.DataFrame, female: pd.Series) -> GapFit:
    """OLS of ``y`` on ``design`` plus the female indicator, HC3 standard errors."""
    matrix = np.column_stack([design.to_numpy(dtype=float), female.to_numpy(dtype=float)])
    result = sm.OLS(y.to_numpy(dtype=float), matrix).fit(cov_type="HC3")
    n_female = int(female.sum())
    return GapFit(
        coef=float(result.params[-1]),
        se=float(result.bse[-1]),
        p=float(result.pvalues[-1]),
        n=len(y),
        n_female=n_female,
        n_male=len(y) - n_female,
    )


def fit_gap(
    frame: pd.DataFrame,
    config: AuditConfig,
    *,
    include_family: bool,
    extra: tuple[str, ...] = (),
) -> GapFit:
    design = build_design(frame, config, include_family=include_family, extra=extra)
    return fit_indicator(frame["log_pay"], design.matrix, frame["female"])


def family_names(frame: pd.DataFrame) -> list[str]:
    return sorted(frame[FAMILY].unique())


def adjust_by_family(
    frame: pd.DataFrame,
    config: AuditConfig,
    control: str | None = None,
    *,
    screen: bool = True,
) -> AdjustResult:
    """Adjusted gaps from legitimate factors; ``control`` is a comparison model, gated by taint.

    With ``screen`` on, the control only enters a family's comparison model if the taint screen
    clears it in that family, and the overall comparison model only if no family is tainted.
    ``screen=False`` fits the control unconditionally (used to show what a biased model reports).
    """
    from taintedgap.taint import taint_screen  # local import: taint builds on this module

    extra = (control,) if control else ()
    tainted_in: frozenset[str] = frozenset()
    if control and screen:
        rows = taint_screen(frame, config, (control,))
        tainted_in = frozenset(r.family for r in rows if r.tainted)
    overall_tainted = bool(tainted_in)
    overall = fit_gap(frame, config, include_family=True)
    overall_with = (
        fit_gap(frame, config, include_family=True, extra=extra)
        if control and not overall_tainted
        else None
    )
    staged: list[tuple[str, int, int, GapFit | None, GapFit | None]] = []
    for family in family_names(frame):
        sub = frame[frame[FAMILY] == family]
        n_female = int(sub["female"].sum())
        n_male = len(sub) - n_female
        if min(n_female, n_male) < config.min_group_size:
            staged.append((family, n_female, n_male, None, None))
            continue
        fit = fit_gap(sub, config, include_family=False)
        admitted = bool(control) and family not in tainted_in
        fit_with = fit_gap(sub, config, include_family=False, extra=extra) if admitted else None
        staged.append((family, n_female, n_male, fit, fit_with))
    fitted = [i for i, row in enumerate(staged) if row[3] is not None]
    qvalues = benjamini_hochberg([staged[i][3].p for i in fitted])
    q_by_index = dict(zip(fitted, qvalues, strict=True))
    rows = []
    for i, (family, n_female, n_male, fit, fit_with) in enumerate(staged):
        q = float(q_by_index[i]) if i in q_by_index else None
        rows.append(
            FamilyGap(
                family=family,
                n_female=n_female,
                n_male=n_male,
                suppressed=fit is None,
                fit=fit,
                fit_with=fit_with,
                q=q,
                significant=q is not None and q < config.fdr_q,
                control_tainted=family in tainted_in,
            )
        )
    return AdjustResult(overall, overall_with, control, tuple(rows), overall_tainted)
