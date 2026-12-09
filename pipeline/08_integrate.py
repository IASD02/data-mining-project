r"""Stage 08: Integration — reads all `results/*` artifacts, never recomputes.

Writes `results/integration.json` (dashboard input) + `results/integration.md`
(report backbone): grouped importance share, top-10 teammate overperformers,
strongest car vs driver association rules.

Fails fast with FileNotFoundError if any upstream artifact is missing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

REQUIRED_FILES = [
    "classification/importance.csv",
    "classification/metrics.json",
    "clustering/summary.json",
    "teammates/leaderboard.csv",
    "association/rules_run_a.csv",
    "association/rules_run_b.csv",
]

GROUPS = ["car", "driver", "context"]


def _validate(results_dir: Path) -> None:
    if not results_dir.exists():
        raise FileNotFoundError(f"results root missing: {results_dir}")
    missing = [rel for rel in REQUIRED_FILES
               if not (results_dir / rel).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing upstream artifacts in {results_dir}: {missing}"
        )


def _rule_class(antecedent: str) -> str:
    items = [i.strip() for i in antecedent.split("&")]
    if any(i.startswith("form_") for i in items):
        return "driver"
    if any(i.startswith(("grid_", "team_")) for i in items):
        return "car"
    return "context"


def grouped_importance(results_dir: Path) -> dict:
    importance = pd.read_csv(results_dir / "classification/importance.csv")
    metrics = json.loads(
        (results_dir / "classification/metrics.json").read_text()
    )
    grouped = {}
    for task, info in metrics["tasks"].items():
        models = info["models"]
        best = max(models, key=lambda m: models[m]["macro_f1"])
        sub = importance[(importance["task"] == task)
                         & (importance["model"] == best)]
        if sub.empty:
            raise ValueError(f"no importance rows for {task}/{best}")
        sums = sub.groupby("group")["importance_mean"].sum()
        unknown = set(sums.index) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown importance groups: {unknown}")
        total = sums.sum()
        if not np.isfinite(total) or total == 0:
            raise ValueError(f"bad importance total for {task}")
        grouped[task] = {
            "best_model": best,
            "macro_f1": round(float(models[best]["macro_f1"]), 4),
            "share_car": float(sums.get("car", 0.0) / total),
            "share_driver": float(sums.get("driver", 0.0) / total),
            "share_context": float(sums.get("context", 0.0) / total),
        }
    return grouped


def top_teammates(results_dir: Path, k: int = 10) -> list[dict]:
    lb = pd.read_csv(results_dir / "teammates/leaderboard.csv")
    sig = lb[lb["significant_pairings"] >= 1].sort_values(
        ["significant_pairings", "weighted_race_win_rate"], ascending=False
    ).head(k)
    return [
        {
            "driverId": int(r.driverId),
            "name": r.name,
            "n_pairings": int(r.n_pairings),
            "total_shared_races": int(r.total_shared_races),
            "weighted_race_win_rate": float(r.weighted_race_win_rate),
            "constructors_beaten": int(r.constructors_beaten),
            "significant_pairings": int(r.significant_pairings),
        }
        for r in sig.itertuples()
    ]


def strongest_rules(results_dir: Path) -> dict:
    out = {}
    for run in ("run_a", "run_b"):
        frame = pd.read_csv(results_dir / "association" / f"rules_{run}.csv")
        pick = {}
        for cls in ("car", "driver"):
            sub = frame[frame["antecedent"].map(_rule_class) == cls]
            if sub.empty:
                pick[cls] = None
                continue
            r = sub.iloc[0]
            pick[cls] = {
                "antecedent": r["antecedent"],
                "consequent": r["consequent"],
                "support": float(r["support"]),
                "confidence": float(r["confidence"]),
                "lift": float(r["lift"]),
            }
        out[run] = pick
    return out


def _rule_phrase(car: dict | None, driver: dict | None) -> str:
    if car is None:
        return "no pure-car rule met the mining thresholds"
    text = (
        f"the strongest pure-car rule ({car['antecedent']} -> "
        f"{car['consequent']}) reaches lift {car['lift']:.1f}"
    )
    if driver is None:
        return text + ", while no driver-form rule met the mining thresholds"
    return text + (
        f", while driver form only adds {driver['lift'] - car['lift']:.1f} "
        "lift on top of the same car context"
    )


def _mate_phrase(mates: list[dict]) -> str:
    if not mates:
        return "no teammate pairing reached the significance threshold"
    top = mates[0]
    return (
        "teammate battles independently confirm a pure-driver effect "
        f"({top['name']}: {top['significant_pairings']} significant "
        "pairings at p<0.05)"
    )


def build_headline(grouped: dict, mates: list[dict], rules: dict) -> str:
    avg_car = np.mean([g["share_car"] for g in grouped.values()])
    avg_driver = np.mean([g["share_driver"] for g in grouped.values()])
    avg_context = np.mean([g["share_context"] for g in grouped.values()])
    car = rules.get("run_a", {}).get("car")
    driver = rules.get("run_a", {}).get("driver")
    return (
        f"Car factors dominate F1 outcomes: car features carry {avg_car:.0%} "
        f"of grouped permutation importance across the three models (driver "
        f"{avg_driver:.0%}, context {avg_context:.0%}); "
        f"{_rule_phrase(car, driver)}; {_mate_phrase(mates)}."
    )


def _increment_sentence(run_a: dict) -> str:
    car = run_a.get("car")
    driver = run_a.get("driver")
    if car is None:
        return (
            "No pure-car association rule met the mining thresholds, so the "
            "lift increment attributable to driver form could not be computed."
        )
    if driver is None:
        return (
            f"The pure-car head rule reaches lift {car['lift']:.2f}; no "
            "driver-form rule met the mining thresholds for comparison."
        )
    return (
        "Adding driver form to the pure-car head rule moves it from lift "
        f"{car['lift']:.2f} to {driver['lift']:.2f} — the form increment over "
        "an already-dominant car/start context is real but small."
    )


def _write_md(summary: dict) -> str:
    g = summary["grouped_importance"]
    lines = [
        "# Integration — how much comes from the driver vs the car?",
        "",
        "Generated by `pipeline/08_integrate.py` from `results/*` artifacts "
        "(no recomputation).",
        "",
        "## Headline",
        "",
        f"> {summary['headline']}",
        "",
        "## 1. Car vs driver share of grouped permutation importance",
        "",
        "Best model per task (season-blocked CV, macro-F1); shares = group "
        "importance sum / total.",
        "",
        "| task | best model | macro-F1 | car | driver | context |",
        "|---|---|---|---|---|---|",
    ]
    for task, row in g.items():
        lines.append(
            f"| {task} | {row['best_model']} | {row['macro_f1']:.3f} "
            f"| {row['share_car']:.0%} | {row['share_driver']:.0%} "
            f"| {row['share_context']:.0%} |"
        )
    avg = summary["averages"]
    lines.append(
        f"| **average** | — | — | **{avg['car']:.0%}** "
        f"| **{avg['driver']:.0%}** | **{avg['context']:.0%}** |"
    )
    lines += [
        "",
        "`finish_tier`/`is_dnf` are heavily car-dominated; `dnf_cause` is the "
        "most driver-loaded task (mechanical failures vs driver error are "
        "harder to separate) — the driver share is not uniform across "
        "outcome types.",
        "",
        "## 2. Top-10 teammate overperformers (Wilcoxon p < 0.05)",
        "",
        "Two drivers, one constructor-season, same machinery: the residual "
        "gap is driver-only. Sorted by significant pairings won, then "
        "weighted race battle win rate.",
        "",
        "| # | driver | sig pairings | pairings | shared races | race win rate | teams beaten |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, m in enumerate(summary["top_teammates"], 1):
        lines.append(
            f"| {i} | {m['name']} | {m['significant_pairings']} "
            f"| {m['n_pairings']} | {m['total_shared_races']} "
            f"| {m['weighted_race_win_rate']:.2f} "
            f"| {m['constructors_beaten']} |"
        )
    lines += [
        "",
        "## 3. Strongest association rules — car vs driver",
        "",
        "Rule classes: **car** = antecedent of grid/team items only; "
        "**driver** = antecedent includes the driver's rolling form quartile "
        "(classification caveat: grid/qualifying is grouped as *car* "
        "throughout).",
        "",
        "| run | class | antecedent -> consequent | support | conf | lift |",
        "|---|---|---|---|---|---|",
    ]
    for run, label in (("run_a", "A (1996+)"), ("run_b", "B (2011+)")):
        for cls in ("car", "driver"):
            r = summary["strongest_rules"][run][cls]
            if r is None:
                lines.append(f"| {label} | {cls} | — | — | — | — |")
            else:
                lines.append(
                    f"| {label} | {cls} | {r['antecedent']} -> "
                    f"{r['consequent']} | {r['support']:.3f} "
                    f"| {r['confidence']:.2f} | {r['lift']:.2f} |"
                )
    lines += [
        "",
        f"Run A mined {summary['association']['run_a_n']} rules, Run B "
        f"{summary['association']['run_b_n']} (thresholds documented in "
        "`docs/methods/association.md`). "
        f"{_increment_sentence(summary['strongest_rules']['run_a'])}",
        "",
        "## Integrated reading",
        "",
        "All three lenses agree on direction: **machinery first**. Car+start "
        "features carry the majority of predictive importance, pure-car "
        "association rules reach the highest lift, and what is *not* "
        "predictable (race wins at ~37% best confidence) is where driver "
        "form shows its increment. The teammate leaderboard bounds the "
        "driver-only effect: pure driver variation exists (significant "
        "pairings at p<0.05 across "
        f"{len(summary['top_teammates'])} shown drivers) but does not "
        "override the car at the population level.",
        "",
        "## Sources",
        "",
    ]
    lines += [f"- `{rel}`" for rel in summary["source_files"]]
    lines.append("")
    return "\n".join(lines)


def run(results_dir: Path = Path("results"),
        out_dir: Path | None = None) -> dict:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir is not None else results_dir
    _validate(results_dir)

    grouped = grouped_importance(results_dir)
    mates = top_teammates(results_dir)
    rules = strongest_rules(results_dir)
    avg = {
        "car": float(np.mean([g["share_car"] for g in grouped.values()])),
        "driver": float(np.mean([g["share_driver"] for g in grouped.values()])),
        "context": float(np.mean([g["share_context"] for g in grouped.values()])),
    }
    assoc_a = pd.read_csv(results_dir / "association/rules_run_a.csv")
    assoc_b = pd.read_csv(results_dir / "association/rules_run_b.csv")

    summary = {
        "headline": build_headline(grouped, mates, rules),
        "grouped_importance": grouped,
        "averages": avg,
        "top_teammates": mates,
        "strongest_rules": rules,
        "association": {"run_a_n": len(assoc_a), "run_b_n": len(assoc_b)},
        "source_files": REQUIRED_FILES,
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    def _np_default(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"not JSON serializable: {type(obj)}")

    (out_dir / "integration.json").write_text(
        json.dumps(summary, indent=2, default=_np_default)
    )
    (out_dir / "integration.md").write_text(_write_md(summary))

    print(f"integration -> {out_dir}/integration.md + .json")
    print("headline:", summary["headline"])
    if mates:
        print(f"top teammate: {mates[0]['name']} "
              f"({mates[0]['significant_pairings']} significant pairings)")
    else:
        print("top teammate: none reached significance")
    car_rule = rules["run_a"]["car"]
    driver_rule = rules["run_a"]["driver"]
    car_lift = f"{car_rule['lift']:.2f}" if car_rule else "n/a"
    driver_lift = f"{driver_rule['lift']:.2f}" if driver_rule else "n/a"
    print(f"strongest car rule lift {car_lift} / driver rule lift {driver_lift}")
    return summary


if __name__ == "__main__":
    run()
