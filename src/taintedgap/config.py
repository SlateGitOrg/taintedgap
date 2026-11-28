"""Audit configuration: which factors may explain pay and which controls are suspect."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "legitimate_factors": [
        {"name": "level", "kind": "ordinal"},
        {"name": "site", "kind": "categorical"},
        {"name": "shift_pattern", "kind": "categorical"},
        {"name": "years_experience", "kind": "numeric", "cap": 20},
    ],
    "tainted_candidates": ["performance_rating", "years_in_role"],
    "rating_column": "performance_rating",
    "category": ["job_family", "level"],
    "gap_threshold": 0.05,
    "min_group_size": 5,
    "fdr_q": 0.05,
    "band_sd": 0.5,
}


@dataclass(frozen=True)
class Factor:
    """One legitimate pay factor.

    kind is "categorical" (unordered), "ordinal" (ordered numeric codes) or
    "numeric" (entered linearly, optionally capped).
    """

    name: str
    kind: str
    cap: float | None = None


@dataclass(frozen=True)
class AuditConfig:
    factors: tuple[Factor, ...]
    candidates: tuple[str, ...]
    rating_column: str
    category: tuple[str, ...]
    gap_threshold: float
    min_group_size: int
    fdr_q: float
    band_sd: float


def parse_config(raw: dict[str, Any]) -> AuditConfig:
    merged = {**DEFAULT_CONFIG, **raw}
    factors = []
    for item in merged["legitimate_factors"]:
        kind = item["kind"]
        if kind not in {"categorical", "ordinal", "numeric"}:
            raise ValueError(f"unknown factor kind {kind!r} for {item['name']!r}")
        cap = item.get("cap")
        factors.append(Factor(item["name"], kind, None if cap is None else float(cap)))
    return AuditConfig(
        factors=tuple(factors),
        candidates=tuple(merged["tainted_candidates"]),
        rating_column=str(merged["rating_column"]),
        category=tuple(merged["category"]),
        gap_threshold=float(merged["gap_threshold"]),
        min_group_size=int(merged["min_group_size"]),
        fdr_q=float(merged["fdr_q"]),
        band_sd=float(merged["band_sd"]),
    )


def default_config() -> AuditConfig:
    return parse_config({})


def load_config(path: Path) -> AuditConfig:
    """Read audit.yaml; any malformed content raises ValueError naming the file."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping at the top level")
        return parse_config(raw)
    except (yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid audit config {path}: {error}") from error


CONFIG_HEADER = """\
# Audit configuration.
# legitimate_factors: objective, gender-neutral criteria that may explain pay. The job
#   family always enters as a fixed effect in the pooled model.
# tainted_candidates: controls that could themselves carry bias. They are screened by
#   `taintedgap taint` and are never used by `adjust`, `remediate` or the decomposition.
# category: the category-of-workers definition used for directive metrics.
"""


def dump_config(config_dict: dict[str, Any] | None = None) -> str:
    body = yaml.safe_dump(config_dict or DEFAULT_CONFIG, sort_keys=False)
    return CONFIG_HEADER + body
