"""Tables for the terminal and for the Markdown report."""

from __future__ import annotations

from dataclasses import dataclass

from taintedgap.adjust import AdjustResult
from taintedgap.decompose import Decomposition
from taintedgap.metrics import Metrics
from taintedgap.remediate import RemediationResult
from taintedgap.taint import TaintRow


@dataclass(frozen=True)
class Section:
    title: str
    headers: list[str]
    rows: list[list[str]]
    note: str = ""


def pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    rounded = round(value * 100, digits) + 0.0
    return f"{rounded:.{digits}f}%" if rounded == 0 else f"{rounded:+.{digits}f}%"


def plain_pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def pval(value: float) -> str:
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def label(name: str) -> str:
    return name.replace("_", " ")


def money(value: float) -> str:
    return f"{value:,.0f}"


def _padded(section: Section) -> list[list[str]]:
    width = len(section.headers)
    return [r + [""] * (width - len(r)) for r in section.rows]


def text_table(section: Section) -> str:
    rows = _padded(section)
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(section.headers)]

    def line(cells: list[str]) -> str:
        parts = [c.ljust(widths[0]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(cells)]
        return "  ".join(parts).rstrip()

    out = [section.title, line(section.headers), "  ".join("-" * w for w in widths)]
    out.extend(line(r) for r in rows)
    if section.note:
        out.append(section.note)
    return "\n".join(out)


def markdown_table(section: Section) -> str:
    out = [f"### {section.title}", ""]
    if section.note:
        out.extend([section.note, ""])
    out.append("| " + " | ".join(section.headers) + " |")
    out.append("|" + "|".join(["---"] + ["---:"] * (len(section.headers) - 1)) + "|")
    out.extend("| " + " | ".join(r) + " |" for r in _padded(section))
    return "\n".join(out)


def metrics_sections(metrics: Metrics, *, show_all: bool = False) -> list[Section]:
    overall = Section(
        "Directive metrics on total hourly pay (gap = (men - women) / men)",
        ["metric", "value"],
        [
            ["employees (women / men)", f"{metrics.n_female} / {metrics.n_male}"],
            ["mean gap", pct(metrics.mean_gap)],
            ["median gap", pct(metrics.median_gap)],
            ["shift allowance, mean gap", pct(metrics.allowance_mean_gap)],
            ["shift allowance, median gap", pct(metrics.allowance_median_gap)],
        ],
    )
    quartiles = Section(
        "Pay quartile bands (1 = lowest paid)",
        ["band", "employees", "women", "men"],
        [
            [str(q.band), str(q.n), plain_pct(q.female_pct), plain_pct(q.male_pct)]
            for q in metrics.quartiles
        ],
    )
    shown = [c for c in metrics.categories if show_all or c.flagged or c.suppressed]
    shown.sort(key=lambda c: (-abs(c.mean_gap or 0.0), c.key))
    suppressed = sum(c.suppressed for c in metrics.categories)
    flagged = sum(c.flagged for c in metrics.categories)
    rows = [
        [
            f"{label(str(c.key[0]))} / L{c.key[1]}" if len(c.key) > 1 else label(str(c.key[0])),
            f"{c.n_female}/{c.n_male}",
            "suppressed" if c.suppressed else pct(c.mean_gap),
            "suppressed" if c.suppressed else pct(c.median_gap),
            "yes" if c.flagged else "",
        ]
        for c in shown
    ]
    categories = Section(
        "Categories of workers (job family / level)",
        ["category", "women/men", "mean gap", "median gap", "flag"],
        rows,
        note=(
            f"{flagged} of {len(metrics.categories)} categories have an absolute mean gap of "
            f"at least the threshold; {suppressed} are suppressed (fewer than the minimum "
            "of either gender) and show no gap."
        ),
    )
    return [overall, quartiles, categories]


def adjust_section(result: AdjustResult) -> Section:
    control = label(result.control).removeprefix("performance ") if result.control else None
    headers = ["job family", "women/men", "adjusted gap", "p", "q (BH)", "sig"]
    if control:
        headers += [f"with {control}", f"p with {control}"]
    rows = []
    for row in result.families:
        if row.suppressed:
            rows.append([label(row.family), f"{row.n_female}/{row.n_male}", "suppressed"])
            continue
        cells = [
            label(row.family),
            f"{row.n_female}/{row.n_male}",
            pct(row.fit.pct),
            pval(row.fit.p),
            pval(row.q),
            "yes" if row.significant else "",
        ]
        if control and row.fit_with is not None:
            cells += [pct(row.fit_with.pct), pval(row.fit_with.p)]
        elif control and row.control_tainted:
            cells += ["withheld", "tainted"]
        rows.append(cells)
    overall = [
        "all employees",
        f"{result.overall.n_female}/{result.overall.n_male}",
        pct(result.overall.pct),
        pval(result.overall.p),
        "",
        "",
    ]
    if control and result.overall_with is not None:
        overall += [pct(result.overall_with.pct), pval(result.overall_with.p)]
    elif control and result.control_tainted:
        overall += ["withheld", "tainted"]
    rows.append(overall)
    return Section(
        "Adjusted gap: women's pay relative to comparable men "
        "(HC3 errors; negative = women paid less)",
        headers,
        rows,
    )


def taint_section(rows: tuple[TaintRow, ...], *, only_flagged: bool = False) -> Section:
    shown = [r for r in rows if r.tainted or not only_flagged]
    body = [
        [
            label(r.control),
            label(r.family),
            f"{r.coef:+.3f}",
            pval(r.p),
            pval(r.q),
            "TAINTED" if r.tainted else "",
            pct(r.gap_without),
            pct(r.gap_with),
            f"{r.shrink * 100:.0f}%" if r.tainted else "",
        ]
        for r in shown
    ]
    return Section(
        "Taint screen: does the control differ by gender with legitimate factors held fixed?",
        [
            "control",
            "job family",
            "female coef",
            "p",
            "q (BH)",
            "verdict",
            "gap without",
            "gap with",
            "shrinks",
        ],
        body,
        note="Rows shown: all screened families."
        if not only_flagged
        else "Rows shown: tainted controls only.",
    )


def _log_pp(value: float) -> str:
    rounded = round(value * 100, 2) + 0.0
    return f"{rounded:.2f}" if rounded == 0 else f"{rounded:+.2f}"


def decompose_sections(
    overall: Decomposition, per_family: dict[str, Decomposition | None]
) -> list[Section]:
    summary = Section(
        "Oaxaca-Blinder, all employees (log points x 100; men minus women)",
        ["component", "value"],
        [
            ["raw gap", _log_pp(overall.raw)],
            ["explained (composition)", _log_pp(overall.explained)],
            ["unexplained", _log_pp(overall.unexplained)],
            ["explained share of raw gap", plain_pct(overall.explained_share * 100)],
        ],
    )
    detail = Section(
        "Explained part by factor",
        ["factor", "contribution"],
        [
            [label(k), _log_pp(v)]
            for k, v in sorted(overall.detailed.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        ],
    )
    rows = []
    for family, dec in per_family.items():
        if dec is None:
            rows.append([label(family), "suppressed"])
        else:
            rows.append(
                [
                    label(family),
                    _log_pp(dec.raw),
                    _log_pp(dec.explained),
                    _log_pp(dec.unexplained),
                ]
            )
    by_family = Section(
        "Within each job family (level, site, shift and experience only)",
        ["job family", "raw", "explained", "unexplained"],
        rows,
    )
    return [summary, detail, by_family]


def _change(before: float | None, after: float | None) -> str:
    return f"{pct(before)} -> {pct(after)}"


def remediation_sections(result: RemediationResult) -> list[Section]:
    budget = "none" if result.budget is None else money(result.budget)
    summary = Section(
        f"Remediation plan: {result.plan} (budget: {budget})",
        ["measure", "value"],
        [
            ["employees raised", str(result.n_raised)],
            ["annual cost", money(result.annual_cost)],
            [
                "overall mean gap, before -> after",
                _change(result.metrics_before.mean_gap, result.metrics_after.mean_gap),
            ],
            [
                "overall median gap, before -> after",
                _change(result.metrics_before.median_gap, result.metrics_after.median_gap),
            ],
            [
                "overall adjusted gap, before -> after",
                _change(result.adjust_before.overall.pct, result.adjust_after.overall.pct),
            ],
            ["largest remaining family gap", pct(result.remaining_gap).lstrip("+")],
        ],
    )
    families = Section(
        "Treated families (significant adjusted gap, rating excluded)",
        ["job family", "raised", "employees", "annual cost", "gap before", "gap after"],
        [
            [
                label(f.family),
                "women" if f.raised_gender == "F" else "men",
                str(f.n_raised),
                money(f.annual_cost),
                pct(f.gap_before),
                pct(f.gap_after),
            ]
            for f in result.families
        ],
    )
    return [summary, families]


def render_text(sections: list[Section]) -> str:
    return "\n\n".join(text_table(s) for s in sections)
