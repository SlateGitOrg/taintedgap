"""Taint screen: does a candidate control differ by gender once legitimate factors are fixed?"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from taintedgap.adjust import family_names, fit_gap, fit_indicator
from taintedgap.config import AuditConfig
from taintedgap.design import FAMILY, build_design
from taintedgap.stats import benjamini_hochberg


@dataclass(frozen=True)
class TaintRow:
    control: str
    family: str
    coef: float
    p: float
    q: float
    tainted: bool
    gap_without: float
    gap_with: float

    @property
    def shrink(self) -> float:
        """Share of the adjusted gap's magnitude removed by including the control."""
        if self.gap_without == 0:
            return 0.0
        return 1.0 - abs(self.gap_with) / abs(self.gap_without)


def taint_screen(
    frame: pd.DataFrame, config: AuditConfig, controls: tuple[str, ...] | None = None
) -> tuple[TaintRow, ...]:
    """Screen each candidate within each job family; BH runs across families per control."""
    rows: list[TaintRow] = []
    for control in controls if controls is not None else config.candidates:
        staged = []
        for family in family_names(frame):
            sub = frame[frame[FAMILY] == family]
            n_female = int(sub["female"].sum())
            if min(n_female, len(sub) - n_female) < config.min_group_size:
                continue
            design = build_design(sub, config, include_family=False)
            on_control = fit_indicator(sub[control].astype(float), design.matrix, sub["female"])
            without = fit_gap(sub, config, include_family=False)
            with_control = fit_gap(sub, config, include_family=False, extra=(control,))
            staged.append((family, on_control, without.pct, with_control.pct))
        qvalues = benjamini_hochberg([s[1].p for s in staged])
        for (family, fit, without, with_control), q in zip(staged, qvalues, strict=True):
            rows.append(
                TaintRow(
                    control=control,
                    family=family,
                    coef=fit.coef,
                    p=fit.p,
                    q=float(q),
                    tainted=bool(q < config.fdr_q),
                    gap_without=without,
                    gap_with=with_control,
                )
            )
    return tuple(rows)
