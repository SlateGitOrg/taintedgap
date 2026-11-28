"""Remediation plans and their re-audit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from taintedgap.adjust import AdjustResult, FamilyGap, adjust_by_family
from taintedgap.config import AuditConfig
from taintedgap.data import with_pay
from taintedgap.design import FAMILY, build_design
from taintedgap.metrics import Metrics, compute_metrics

WEEKS_PER_YEAR = 52
PLANS = ("uniform", "band")


@dataclass(frozen=True)
class FamilyOutcome:
    family: str
    raised_gender: str
    gap_before: float
    gap_after: float
    n_raised: int
    annual_cost: float


@dataclass(frozen=True)
class RemediationResult:
    plan: str
    budget: float | None
    families: tuple[FamilyOutcome, ...]
    n_raised: int
    annual_cost: float
    metrics_before: Metrics
    metrics_after: Metrics
    adjust_before: AdjustResult
    adjust_after: AdjustResult
    frame_after: pd.DataFrame

    @property
    def remaining_gap(self) -> float:
        """Largest remaining adjusted gap magnitude among the families that were treated."""
        if not self.families:
            return 0.0
        return max(abs(f.gap_after) for f in self.families)


def significant_families(
    frame: pd.DataFrame, config: AuditConfig, adjusted: AdjustResult | None = None
) -> list[FamilyGap]:
    """Families whose adjusted gap (legitimate factors only) is significant after BH.

    ``adjusted`` is the legitimate-factors-only fit on ``frame`` when the caller already has it.
    """
    if adjusted is None:
        adjusted = adjust_by_family(frame, config)
    return [row for row in adjusted.families if row.significant]


def _disadvantaged_mask(sub: pd.DataFrame, coef: float) -> pd.Series:
    return sub["female"] == (1.0 if coef < 0 else 0.0)


def uniform_multipliers(
    frame: pd.DataFrame, config: AuditConfig, adjusted: AdjustResult | None = None
) -> pd.Series:
    """Raise the disadvantaged gender by exp(|coef|) - 1, zeroing the refitted coefficient."""
    mult = pd.Series(1.0, index=frame.index)
    for row in significant_families(frame, config, adjusted):
        sub = frame[frame[FAMILY] == row.family]
        target = sub.index[_disadvantaged_mask(sub, row.fit.coef)]
        mult.loc[target] = float(np.exp(abs(row.fit.coef)))
    return mult


def _neutral_band(sub: pd.DataFrame, config: AuditConfig) -> pd.Series:
    """Log-pay floor of the band: a gender-neutral prediction minus ``band_sd`` residual SDs."""
    matrix = build_design(sub, config, include_family=False).matrix.to_numpy(dtype=float)
    y = sub["log_pay"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(matrix, y, rcond=None)[0]
    fitted = matrix @ beta
    dof = len(y) - np.linalg.matrix_rank(matrix)
    sigma = float(np.sqrt(np.sum((y - fitted) ** 2) / dof))
    return pd.Series(fitted - config.band_sd * sigma, index=sub.index)


def band_candidates(
    frame: pd.DataFrame, config: AuditConfig, adjusted: AdjustResult | None = None
) -> pd.DataFrame:
    """Disadvantaged-gender employees below the band, with the raise that reaches it."""
    pieces = []
    for row in significant_families(frame, config, adjusted):
        sub = frame[frame[FAMILY] == row.family]
        floor = _neutral_band(sub, config)
        below = _disadvantaged_mask(sub, row.fit.coef) & (sub["log_pay"] < floor)
        chosen = sub[below]
        multiplier = np.exp(floor[below] - chosen["log_pay"])
        pieces.append(
            pd.DataFrame(
                {
                    "employee_id": chosen["employee_id"],
                    "multiplier": multiplier,
                    "annual_cost": chosen["total_pay"]
                    * (multiplier - 1.0)
                    * chosen["contracted_hours"]
                    * WEEKS_PER_YEAR,
                }
            )
        )
    if not pieces:
        return pd.DataFrame(columns=["employee_id", "multiplier", "annual_cost"])
    return pd.concat(pieces)


def band_multipliers(
    frame: pd.DataFrame,
    config: AuditConfig,
    budget: float | None = None,
    adjusted: AdjustResult | None = None,
) -> pd.Series:
    candidates = band_candidates(frame, config, adjusted)
    candidates = candidates.assign(shortfall=candidates["multiplier"] - 1.0)
    candidates = candidates.sort_values(
        ["shortfall", "employee_id"], ascending=[False, True], kind="mergesort"
    )
    if budget is not None:
        spent = candidates["annual_cost"].cumsum().to_numpy()
        candidates = candidates.iloc[: int(np.searchsorted(spent, budget, side="right"))]
    mult = pd.Series(1.0, index=frame.index)
    mult.loc[candidates.index] = candidates["multiplier"]
    return mult


def apply_multipliers(frame: pd.DataFrame, multipliers: pd.Series) -> pd.DataFrame:
    raw = frame.drop(columns=["total_pay", "log_pay", "female"])
    raw["hourly_base_pay"] = raw["hourly_base_pay"] * multipliers
    raw["hourly_shift_allowance"] = raw["hourly_shift_allowance"] * multipliers
    return with_pay(raw)


def remediate(
    frame: pd.DataFrame,
    config: AuditConfig,
    plan: str,
    budget: float | None = None,
    before: AdjustResult | None = None,
) -> RemediationResult:
    """Cost ``plan`` and re-audit; ``before`` is the legitimate-factors fit, if already known."""
    if plan not in PLANS:
        raise ValueError(f"plan must be one of {PLANS}, got {plan!r}")
    if budget is not None and plan != "band":
        raise ValueError("a budget applies to the band plan only")
    if budget is not None and budget < 0:
        raise ValueError("budget must not be negative")
    if before is None:
        before = adjust_by_family(frame, config)
    treated = [row for row in before.families if row.significant]
    if plan == "uniform":
        mult = uniform_multipliers(frame, config, before)
    else:
        mult = band_multipliers(frame, config, budget, before)
    after_frame = apply_multipliers(frame, mult)
    after = adjust_by_family(after_frame, config)
    after_by_family = {row.family: row for row in after.families}
    raised = mult > 1.0
    cost = frame["total_pay"] * (mult - 1.0) * frame["contracted_hours"] * WEEKS_PER_YEAR
    outcomes = []
    for row in treated:
        in_family = frame[FAMILY] == row.family
        outcomes.append(
            FamilyOutcome(
                family=row.family,
                raised_gender="F" if row.fit.coef < 0 else "M",
                gap_before=row.fit.pct,
                gap_after=after_by_family[row.family].fit.pct,
                n_raised=int((raised & in_family).sum()),
                annual_cost=float(cost[in_family].sum()),
            )
        )
    return RemediationResult(
        plan=plan,
        budget=budget,
        families=tuple(outcomes),
        n_raised=int(raised.sum()),
        annual_cost=float(cost.sum()),
        metrics_before=compute_metrics(frame, config),
        metrics_after=compute_metrics(after_frame, config),
        adjust_before=before,
        adjust_after=after,
        frame_after=after_frame,
    )
