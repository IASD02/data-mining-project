import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "integrate", Path("pipeline/08_integrate.py")
)
integrate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(integrate)


REQUIRED = [
    "classification/importance.csv",
    "classification/metrics.json",
    "clustering/summary.json",
    "teammates/leaderboard.csv",
    "association/rules_run_a.csv",
    "association/rules_run_b.csv",
]


@pytest.fixture()
def empty_results(tmp_path):
    return tmp_path / "results"


def test_fails_if_any_upstream_dir_missing(empty_results):
    for rel in REQUIRED[:4]:
        p = empty_results / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    (empty_results / "association").mkdir()
    with pytest.raises(FileNotFoundError, match="association"):
        integrate.run(results_dir=empty_results, out_dir=empty_results / "out")


def test_fails_if_results_root_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        integrate.run(results_dir=tmp_path / "nope",
                      out_dir=tmp_path / "out")


def test_builds_outputs_from_real_results(tmp_path):
    out = tmp_path / "out"
    summary = integrate.run(results_dir=Path("results"), out_dir=out)

    md = (out / "integration.md").read_text()
    js = json.loads((out / "integration.json").read_text())
    assert len(md) > 500
    assert js == summary

    assert isinstance(summary["headline"], str) and len(summary["headline"]) > 40

    grouped = summary["grouped_importance"]
    assert set(grouped) == {"finish_tier", "is_dnf", "dnf_cause"}
    for task, row in grouped.items():
        shares = [row["share_car"], row["share_driver"], row["share_context"]]
        assert abs(sum(shares) - 1.0) < 1e-6, task
        assert row["best_model"] in {"logistic", "random_forest",
                                     "hist_gradient_boosting"}

    mates = summary["top_teammates"]
    assert len(mates) == 10
    assert all(m["significant_pairings"] >= 1 for m in mates)
    ranks = [m["significant_pairings"] for m in mates]
    assert ranks == sorted(ranks, reverse=True)

    rules = summary["strongest_rules"]["run_a"]
    assert rules["car"]["lift"] >= rules["car"]["lift"]  # car rule exists
    assert "form_" not in rules["car"]["antecedent"]
    assert "form_" in rules["driver"]["antecedent"]
    assert rules["driver"]["lift"] >= 1.2
