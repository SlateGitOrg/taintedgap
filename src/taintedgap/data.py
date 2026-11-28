"""Loading the workforce table and derived pay columns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from taintedgap.config import AuditConfig, default_config, load_config

FEMALE = "F"
MALE = "M"


def with_pay(frame: pd.DataFrame) -> pd.DataFrame:
    """Add total hourly pay, its log and the female indicator."""
    out = frame.copy()
    out["total_pay"] = out["hourly_base_pay"] + out["hourly_shift_allowance"]
    out["log_pay"] = np.log(out["total_pay"])
    out["female"] = (out["gender"] == FEMALE).astype(float)
    return out


def load_workforce(data_dir: Path) -> tuple[pd.DataFrame, AuditConfig]:
    data_dir = Path(data_dir)
    csv = data_dir / "employees.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found; run `taintedgap generate --out {data_dir}`")
    frame = pd.read_csv(csv)
    config_path = data_dir / "config" / "audit.yaml"
    config = load_config(config_path) if config_path.exists() else default_config()
    needed = [f.name for f in config.factors] + [*config.candidates, *config.category]
    missing = sorted({c for c in needed if c not in frame.columns})
    if missing:
        raise ValueError(f"{csv} has no column named {', '.join(missing)} (set in audit.yaml)")
    return with_pay(frame), config
