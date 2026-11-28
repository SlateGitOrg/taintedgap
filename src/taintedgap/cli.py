"""Command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from taintedgap.adjust import adjust_by_family
from taintedgap.data import load_workforce
from taintedgap.decompose import decompose_all
from taintedgap.generate import write_dataset
from taintedgap.metrics import compute_metrics
from taintedgap.remediate import PLANS, remediate
from taintedgap.render import (
    adjust_section,
    decompose_sections,
    metrics_sections,
    remediation_sections,
    render_text,
    taint_section,
)
from taintedgap.report import build_report
from taintedgap.taint import taint_screen

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Pay-equity audit that refuses to let a biased control explain the gap away.",
)

Data = Annotated[
    Path, typer.Option("--data", help="Directory with employees.csv and config/audit.yaml.")
]


def _load(data: Path):
    try:
        return load_workforce(data)
    except (FileNotFoundError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=2) from error


@app.command()
def generate(
    seed: Annotated[int, typer.Option("--seed", help="Seed for the synthetic workforce.")] = 19,
    out: Annotated[Path, typer.Option("--out", help="Output directory.")] = Path("data"),
) -> None:
    """Write employees.csv, config/audit.yaml and truth.json."""
    paths = write_dataset(seed, out)
    for name in ("employees", "config", "truth"):
        typer.echo(f"wrote {paths[name]}")


@app.command()
def metrics(
    data: Data = Path("data"),
    show_all: Annotated[
        bool, typer.Option("--all", help="List every category, not only flagged and suppressed.")
    ] = False,
) -> None:
    """Directive gap metrics: mean and median gap, quartile bands, categories of workers."""
    frame, config = _load(data)
    typer.echo(render_text(metrics_sections(compute_metrics(frame, config), show_all=show_all)))


@app.command()
def adjust(
    data: Data = Path("data"),
    with_control: Annotated[
        str, typer.Option("--with", help="Extra control to compare against.")
    ] = "performance_rating",
) -> None:
    """Adjusted gap overall and per job family, Benjamini-Hochberg across families."""
    frame, config = _load(data)
    if with_control and with_control not in frame.columns:
        raise typer.BadParameter(f"no column named {with_control!r}", param_hint="--with")
    result = adjust_by_family(frame, config, with_control or None)
    typer.echo(render_text([adjust_section(result)]))


@app.command()
def decompose(data: Data = Path("data")) -> None:
    """Twofold Oaxaca-Blinder decomposition, overall and per job family."""
    frame, config = _load(data)
    overall, per_family = decompose_all(frame, config)
    typer.echo(render_text(decompose_sections(overall, per_family)))


@app.command()
def taint(
    data: Data = Path("data"),
    flagged: Annotated[bool, typer.Option("--flagged", help="Show tainted controls only.")] = False,
) -> None:
    """Screen each candidate control for gender differences within each job family."""
    frame, config = _load(data)
    typer.echo(render_text([taint_section(taint_screen(frame, config), only_flagged=flagged)]))


@app.command("remediate")
def remediate_cmd(
    data: Data = Path("data"),
    plan: Annotated[str, typer.Option("--plan", help="uniform or band.")] = "uniform",
    budget: Annotated[
        float | None, typer.Option("--budget", help="Annual budget in USD (band only).")
    ] = None,
) -> None:
    """Cost a remediation plan and re-run metrics and adjust on the new pay."""
    if plan not in PLANS:
        raise typer.BadParameter(f"must be one of {', '.join(PLANS)}", param_hint="--plan")
    if budget is not None and plan != "band":
        raise typer.BadParameter("a budget applies to the band plan only", param_hint="--budget")
    if budget is not None and budget < 0:
        raise typer.BadParameter("must not be negative", param_hint="--budget")
    frame, config = _load(data)
    typer.echo(render_text(remediation_sections(remediate(frame, config, plan, budget))))


@app.command()
def report(
    data: Data = Path("data"),
    out: Annotated[Path, typer.Option("--out", help="Output directory.")] = Path("out"),
) -> None:
    """Write report.md with aggregate tables only."""
    frame, config = _load(data)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "report.md"
    target.write_text(build_report(frame, config), encoding="utf-8")
    typer.echo(f"wrote {target}")
