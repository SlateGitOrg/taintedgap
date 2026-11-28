import json
import re

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from taintedgap.cli import app
from taintedgap.config import load_config
from taintedgap.generate import FAMILIES, generate_employees

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def clean(text):
    return " ".join(ANSI.sub("", text).split())


def test_generator_is_deterministic_and_seed_sensitive():
    a, b, c = generate_employees(19), generate_employees(19), generate_employees(20)
    assert a.equals(b)
    assert not a.equals(c)


def test_generator_shape_and_ranges():
    frame = generate_employees(19)
    assert len(frame) == 3800
    counts = frame["job_family"].value_counts()
    assert counts["registered_nursing"] == 1100 and counts["human_resources"] == 80
    assert {f.name: f.n for f in FAMILIES} == counts.to_dict()
    assert set(frame["performance_rating"]) == {1, 2, 3, 4, 5}
    assert frame["level"].between(1, 6).all()
    assert frame["employee_id"].is_unique
    assert frame["hourly_base_pay"].gt(0).all()
    assert (frame.loc[frame["shift_pattern"] == "day", "hourly_shift_allowance"] == 0).all()


def test_female_shares_are_realistic():
    frame = generate_employees(19)
    share = frame.groupby("job_family")["gender"].apply(lambda g: (g == "F").mean())
    assert share["registered_nursing"] == pytest.approx(0.88, abs=0.03)
    assert share["pharmacy"] == pytest.approx(0.65, abs=0.08)
    assert share["information_technology"] == pytest.approx(0.22, abs=0.06)


def test_rating_is_biased_only_in_facilities_and_it():
    frame = generate_employees(19)
    diff = frame.groupby(["job_family", "gender"])["performance_rating"].mean().unstack()
    gaps = diff["M"] - diff["F"]
    assert gaps["facilities_engineering"] > 0.5 and gaps["information_technology"] > 0.5
    assert gaps.drop(["facilities_engineering", "information_technology"]).abs().max() < 0.5


def test_generate_command_writes_the_three_files(data_dir):
    assert (data_dir / "employees.csv").exists()
    truth = json.loads((data_dir / "truth.json").read_text())
    assert truth["seed"] == 19 and truth["injected"]["pharmacy_women_pay_ratio"] == 0.94
    config = load_config(data_dir / "config" / "audit.yaml")
    assert config.category == ("job_family", "level")
    assert "performance_rating" in config.candidates
    raw = yaml.safe_load((data_dir / "config" / "audit.yaml").read_text())
    assert raw["fdr_q"] == 0.05


def test_csv_round_trip_keeps_the_audit_results(data_dir, workforce, config):
    from taintedgap.data import load_workforce

    loaded, _ = load_workforce(data_dir)
    assert len(loaded) == len(workforce)
    assert loaded["total_pay"].sum() == pytest.approx(workforce["total_pay"].sum(), rel=1e-4)
    assert list(pd.read_csv(data_dir / "employees.csv").columns)[:3] == [
        "employee_id",
        "gender",
        "job_family",
    ]


def invoke(*args):
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return clean(result.output)


def test_metrics_command_lists_flagged_categories(data_dir):
    out = invoke("metrics", "--data", str(data_dir))
    assert "mean gap +" in out and "Pay quartile bands" in out
    assert "laboratory / L3" in out


def test_metrics_command_shows_suppressed_categories_as_suppressed(data_dir):
    out = invoke("metrics", "--data", str(data_dir))
    assert re.search(r"/ L\d +\d+/\d+ +suppressed +suppressed", out)
    assert "mean gap +" in out


def test_report_lists_every_category_with_suppressed_ones_marked(data_dir, tmp_path):
    invoke("report", "--data", str(data_dir), "--out", str(tmp_path))
    text = (tmp_path / "report.md").read_text()
    rows = [line for line in text.splitlines() if re.match(r"\| [a-z ]+ / L\d ", line)]
    assert len(rows) == 84
    assert sum("suppressed" in line for line in rows) == 17
    assert any(line.endswith("|  |") for line in rows)  # unflagged, shown with no flag


def test_adjust_command_withholds_a_tainted_control(data_dir):
    out = invoke("adjust", "--data", str(data_dir))
    assert re.search(r"facilities engineering .*withheld tainted", out)
    assert re.search(r"all employees .*withheld tainted", out)


def test_adjust_command_marks_significant_families(data_dir):
    out = invoke("adjust", "--data", str(data_dir))
    assert re.search(r"pharmacy \d+/\d+ -\d\.\d+% <0\.0001", out)
    assert "all employees" in out


def test_decompose_and_taint_commands(data_dir):
    assert "explained share of raw gap" in invoke("decompose", "--data", str(data_dir))
    flagged = invoke("taint", "--data", str(data_dir), "--flagged")
    assert flagged.count("TAINTED") == 2
    assert "facilities engineering" in flagged and "information technology" in flagged


def test_remediate_command_variants(data_dir):
    assert "Remediation plan: uniform" in invoke("remediate", "--data", str(data_dir))
    band = invoke("remediate", "--plan", "band", "--budget", "100000", "--data", str(data_dir))
    assert "budget: 100,000" in band


def test_remediate_rejects_bad_options(data_dir):
    bad_plan = runner.invoke(app, ["remediate", "--plan", "other", "--data", str(data_dir)])
    assert bad_plan.exit_code != 0
    uniform_budget = runner.invoke(
        app, ["remediate", "--plan", "uniform", "--budget", "5", "--data", str(data_dir)]
    )
    assert uniform_budget.exit_code != 0
    assert "band plan only" in clean(uniform_budget.output)


def test_negative_budget_is_a_clean_error(data_dir):
    result = runner.invoke(
        app, ["remediate", "--plan", "band", "--budget", "-5", "--data", str(data_dir)]
    )
    assert result.exit_code == 2
    assert "must not be negative" in clean(result.output)
    assert "Traceback" not in clean(result.output)


def test_unknown_adjust_control_is_a_clean_error(data_dir):
    result = runner.invoke(app, ["adjust", "--with", "no_such_column", "--data", str(data_dir)])
    assert result.exit_code == 2
    assert "no_such_column" in clean(result.output)
    assert not isinstance(result.exception, KeyError)


def test_malformed_audit_config_is_a_clean_error(data_dir, tmp_path):
    bad = tmp_path / "bad"
    (bad / "config").mkdir(parents=True)
    (bad / "employees.csv").write_text((data_dir / "employees.csv").read_text())
    for text in ("legitimate_factors: [unclosed\n", "legitimate_factors:\n  - {name: level}\n"):
        (bad / "config" / "audit.yaml").write_text(text)
        result = runner.invoke(app, ["metrics", "--data", str(bad)])
        assert result.exit_code == 2
        assert "invalid audit config" in clean(result.output)


def test_config_naming_a_missing_column_is_a_clean_error(data_dir, tmp_path):
    bad = tmp_path / "missing"
    (bad / "config").mkdir(parents=True)
    (bad / "employees.csv").write_text((data_dir / "employees.csv").read_text())
    config = yaml.safe_load((data_dir / "config" / "audit.yaml").read_text())
    config["tainted_candidates"] = ["no_such_column"]
    (bad / "config" / "audit.yaml").write_text(yaml.safe_dump(config))
    result = runner.invoke(app, ["taint", "--data", str(bad)])
    assert result.exit_code == 2
    assert "no_such_column" in clean(result.output)


def test_missing_data_directory_is_a_clean_error(tmp_path):
    result = runner.invoke(app, ["metrics", "--data", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "taintedgap generate" in clean(result.output)


def test_report_has_every_section_and_no_individual_values(data_dir, tmp_path):
    out_dir = tmp_path / "out"
    invoke("report", "--data", str(data_dir), "--out", str(out_dir))
    text = (out_dir / "report.md").read_text()
    for heading in ("## 1. Directive metrics", "## 3. Decomposition", "## 4. Taint screen"):
        assert heading in text
    assert "## 5. Remediation" in text
    assert not re.search(r"E\d{5}", text)  # no employee ids
    frame = pd.read_csv(data_dir / "employees.csv")
    assert len(text.splitlines()) < len(frame) / 10  # aggregates, not rows


def test_report_never_prints_a_planted_pay_value(data_dir, tmp_path):
    frame = pd.read_csv(data_dir / "employees.csv")
    frame.loc[0, "hourly_base_pay"] = 987654.32
    planted = tmp_path / "planted"
    (planted / "config").mkdir(parents=True)
    frame.to_csv(planted / "employees.csv", index=False)
    invoke("report", "--data", str(planted), "--out", str(tmp_path / "o"))
    assert "987654" not in (tmp_path / "o" / "report.md").read_text()


def test_outputs_are_identical_across_runs(data_dir, tmp_path):
    runs = []
    for name in ("a", "b"):
        invoke("report", "--data", str(data_dir), "--out", str(tmp_path / name))
        runs.append((tmp_path / name / "report.md").read_bytes())
    assert runs[0] == runs[1]
    one = invoke("remediate", "--plan", "band", "--budget", "250000", "--data", str(data_dir))
    two = invoke("remediate", "--plan", "band", "--budget", "250000", "--data", str(data_dir))
    assert one == two
