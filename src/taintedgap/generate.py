"""Seeded synthetic workforce for a hospital group, with planted pay patterns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taintedgap.config import dump_config

SITES = ("harbour", "north", "valley")
SITE_PROBS = (0.35, 0.45, 0.20)
SITE_EFFECT = {"harbour": 0.03, "north": 0.0, "valley": -0.025}
SHIFTS = ("day", "night")
LEVELS = (1, 2, 3, 4, 5, 6)
LEVEL_PROFILES = {
    "frontline": (0.28, 0.27, 0.22, 0.13, 0.07, 0.03),
    "professional": (0.10, 0.18, 0.25, 0.22, 0.15, 0.10),
    "laboratory": (0.08, 0.14, 0.40, 0.20, 0.12, 0.06),
}
LEVEL_STEP = 0.085
EXPERIENCE_RATE = 0.012
EXPERIENCE_CAP = 20.0
MERIT_RATE = 0.05
NOISE_SD = 0.06
NIGHT_ALLOWANCE_RATE = 0.12
HOURS = (40, 36, 30, 24, 20)
HOURS_PROBS = {"M": (0.62, 0.20, 0.10, 0.05, 0.03), "F": (0.45, 0.25, 0.15, 0.10, 0.05)}

STREAM = 0
PHARMACY_GAP = 0.94  # women paid 6% less at equal legitimate factors
LAB_LEVEL3_PREMIUM = 1.09  # historical retention allowance for women
RATING_PENALTY = 0.8  # women's mean rating deficit in the biased families
BIASED_RATING_FAMILIES = ("facilities_engineering", "information_technology")


@dataclass(frozen=True)
class Family:
    name: str
    n: int
    female_share: float
    base_pay: float
    profile: str
    night_share: float


FAMILIES = (
    Family("registered_nursing", 1100, 0.88, 33.0, "professional", 0.38),
    Family("nursing_assistants", 450, 0.85, 19.0, "frontline", 0.38),
    Family("allied_health", 300, 0.75, 38.0, "professional", 0.05),
    Family("pharmacy", 150, 0.65, 58.0, "professional", 0.10),
    Family("laboratory", 200, 0.72, 30.0, "laboratory", 0.20),
    Family("imaging", 150, 0.60, 42.0, "professional", 0.10),
    Family("patient_access", 250, 0.78, 19.0, "frontline", 0.30),
    Family("environmental_services", 250, 0.55, 16.0, "frontline", 0.35),
    Family("facilities_engineering", 200, 0.30, 38.0, "frontline", 0.25),
    Family("food_services", 180, 0.60, 16.0, "frontline", 0.20),
    Family("information_technology", 220, 0.22, 64.0, "professional", 0.08),
    Family("finance", 120, 0.62, 45.0, "professional", 0.0),
    Family("human_resources", 80, 0.80, 38.0, "professional", 0.0),
    Family("advanced_practice_providers", 150, 0.70, 68.0, "professional", 0.15),
)

COLUMNS = [
    "employee_id",
    "gender",
    "job_family",
    "level",
    "site",
    "shift_pattern",
    "years_in_role",
    "years_experience",
    "performance_rating",
    "contracted_hours",
    "hourly_base_pay",
    "hourly_shift_allowance",
]


def generate_employees(seed: int) -> pd.DataFrame:
    parts = []
    for index, family in enumerate(FAMILIES):
        rng = np.random.default_rng([seed, STREAM, index])
        n = family.n
        female = rng.random(n) < family.female_share
        gender = np.where(female, "F", "M")
        level = rng.choice(LEVELS, size=n, p=LEVEL_PROFILES[family.profile])
        site = rng.choice(SITES, size=n, p=SITE_PROBS)
        night = rng.random(n) < family.night_share
        experience = np.clip(rng.normal(2.0 + 2.6 * level, 3.0), 0.0, 38.0).round(1)
        in_role = (experience * rng.uniform(0.2, 1.0, n)).round(1)
        hours = np.empty(n, dtype=int)
        for code, probs in HOURS_PROBS.items():
            mask = gender == code
            hours[mask] = rng.choice(HOURS, size=int(mask.sum()), p=probs)
        mean_rating = np.full(n, 3.3)
        if family.name in BIASED_RATING_FAMILIES:
            mean_rating = mean_rating - RATING_PENALTY * female
        rating = np.clip(np.rint(rng.normal(mean_rating, 0.75)), 1, 5).astype(int)
        noise = rng.normal(0.0, NOISE_SD, n)
        log_pay = (
            np.log(family.base_pay)
            + LEVEL_STEP * (level - 1)
            + EXPERIENCE_RATE * np.minimum(experience, EXPERIENCE_CAP)
            + np.array([SITE_EFFECT[s] for s in site])
            + MERIT_RATE * (rating - 3)
            + noise
        )
        if family.name == "pharmacy":
            log_pay = log_pay + np.log(PHARMACY_GAP) * female
        if family.name == "laboratory":
            log_pay = log_pay + np.log(LAB_LEVEL3_PREMIUM) * (female & (level == 3))
        base = np.exp(log_pay)
        parts.append(
            pd.DataFrame(
                {
                    "gender": gender,
                    "job_family": family.name,
                    "level": level,
                    "site": site,
                    "shift_pattern": np.where(night, "night", "day"),
                    "years_in_role": in_role,
                    "years_experience": experience,
                    "performance_rating": rating,
                    "contracted_hours": hours,
                    "hourly_base_pay": base.round(2),
                    "hourly_shift_allowance": np.where(
                        night, base * NIGHT_ALLOWANCE_RATE, 0.0
                    ).round(2),
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "employee_id", [f"E{i:05d}" for i in range(1, len(frame) + 1)])
    return frame[COLUMNS]


def truth_summary(seed: int) -> dict[str, Any]:
    return {
        "seed": seed,
        "employees": sum(f.n for f in FAMILIES),
        "families": {f.name: {"n": f.n, "female_share": f.female_share} for f in FAMILIES},
        "pay_model": {
            "level_step_log": LEVEL_STEP,
            "experience_rate_log_per_year": EXPERIENCE_RATE,
            "experience_cap_years": EXPERIENCE_CAP,
            "merit_log_per_rating_point": MERIT_RATE,
            "noise_sd_log": NOISE_SD,
            "night_allowance_rate": NIGHT_ALLOWANCE_RATE,
        },
        "injected": {
            "pharmacy_women_pay_ratio": PHARMACY_GAP,
            "laboratory_level3_women_pay_ratio": LAB_LEVEL3_PREMIUM,
            "biased_rating_families": list(BIASED_RATING_FAMILIES),
            "rating_penalty_points_for_women": RATING_PENALTY,
            "rating_pay_gap_in_biased_families_log": -MERIT_RATE * RATING_PENALTY,
        },
    }


def write_dataset(seed: int, out: Path) -> dict[str, Path]:
    out = Path(out)
    (out / "config").mkdir(parents=True, exist_ok=True)
    employees = out / "employees.csv"
    generate_employees(seed).to_csv(employees, index=False, lineterminator="\n")
    config = out / "config" / "audit.yaml"
    config.write_text(dump_config(), encoding="utf-8")
    truth = out / "truth.json"
    truth.write_text(json.dumps(truth_summary(seed), indent=2) + "\n", encoding="utf-8")
    return {"employees": employees, "config": config, "truth": truth}
