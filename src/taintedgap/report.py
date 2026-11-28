"""Markdown audit report. Aggregates only: no individual pay values or identifiers."""

from __future__ import annotations

import pandas as pd

from taintedgap.adjust import adjust_by_family
from taintedgap.config import AuditConfig
from taintedgap.decompose import decompose_all
from taintedgap.metrics import compute_metrics
from taintedgap.remediate import remediate
from taintedgap.render import (
    Section,
    adjust_section,
    decompose_sections,
    markdown_table,
    metrics_sections,
    remediation_sections,
    taint_section,
)
from taintedgap.taint import taint_screen

SIGN_NOTE = (
    "Sign conventions: the directive metrics report (men - women) / men, so a positive gap "
    "means women are paid less. The adjusted gap is women's pay relative to comparable men, "
    "so a negative value means women are paid less. The decomposition works on mean log pay."
)


def build_report(frame: pd.DataFrame, config: AuditConfig) -> str:
    metrics = compute_metrics(frame, config)
    adjusted = adjust_by_family(frame, config, config.rating_column)
    overall, per_family = decompose_all(frame, config)
    taint = taint_screen(frame, config)
    before = adjust_by_family(frame, config)
    plans = [remediate(frame, config, name, before=before) for name in ("uniform", "band")]

    blocks: list[str] = [
        "# Pay equity audit",
        f"{len(frame)} employees ({metrics.n_female} women, {metrics.n_male} men) in "
        f"{frame['job_family'].nunique()} job families. {SIGN_NOTE}",
        "## 1. Directive metrics",
    ]
    blocks += [markdown_table(s) for s in metrics_sections(metrics, show_all=True)]
    blocks.append("## 2. Adjusted gap by job family")
    blocks.append(
        markdown_table(
            _with_note(
                adjust_section(adjusted),
                "The `with` columns add the performance rating as a control. The rating is "
                "only allowed to explain pay where the taint screen below clears it; where it "
                "does not, the with column is withheld.",
            )
        )
    )
    blocks.append("## 3. Decomposition: composition versus unexplained")
    blocks += [markdown_table(s) for s in decompose_sections(overall, per_family)]
    blocks.append("## 4. Taint screen")
    blocks.append(markdown_table(taint_section(taint)))
    blocks.append("## 5. Remediation")
    for plan in plans:
        blocks += [markdown_table(s) for s in remediation_sections(plan)]
    return "\n\n".join(blocks) + "\n"


def _with_note(section: Section, note: str) -> Section:
    return Section(section.title, section.headers, section.rows, note)
