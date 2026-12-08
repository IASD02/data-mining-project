r"""Stage 07: Apriori association rules — Run A (1996+) and Run B (2011+).

Outputs:
  results/association/{rules_run_a.csv, rules_run_b.csv, top_rules.png, summary.json}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from f1dm.rules import build_transactions, mine_rules

FEATURES = Path("data/features/v1/driver_race.parquet")
OUT_DIR = Path("results/association")

SUP_A, SUP_B, MIN_CONF, MIN_LIFT, TOP_N = 0.02, 0.05, 0.35, 1.2, 30


def _fmt_items(items) -> str:
    return " & ".join(sorted(items))


def _to_frame(rules: pd.DataFrame, run_label: str) -> pd.DataFrame:
    out = rules.head(TOP_N).copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["antecedent"] = out["antecedents"].map(_fmt_items)
    out["consequent"] = out["consequents"].map(lambda s: sorted(s)[0])
    out["run"] = run_label
    return out[
        ["rank", "run", "antecedent", "consequent", "support", "confidence",
         "lift"]
    ]


def _bar(ax, frame: pd.DataFrame, title: str) -> None:
    d = frame.head(12).iloc[::-1]
    labels = [f"{r.antecedent} → {r.consequent}" for r in d.itertuples()]
    colors = {
        "out_win": "#d62728",
        "out_podium": "#ff7f0e",
        "out_top10": "#2ca02c",
        "out_none": "#7f7f7f",
    }
    ax.barh(
        range(len(d)),
        d["lift"],
        color=[colors.get(c, "#1f77b4") for c in d["consequent"]],
    )
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(MIN_LIFT, ls="--", lw=1, color="black", alpha=0.5)
    ax.set_title(f"{title} — top 12 by lift (n={len(frame)})")
    ax.set_xlabel("lift")


def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dr = pd.read_parquet(FEATURES)

    rows_a = dr[dr["year"] >= 1996]
    tx_a = build_transactions(rows_a, include_pit=False)
    rules_a = mine_rules(tx_a, min_support=SUP_A, min_conf=MIN_CONF,
                         min_lift=MIN_LIFT)

    rows_b = dr[dr["year"] >= 2011]
    tx_b = build_transactions(rows_b, include_pit=True)
    rules_b = mine_rules(tx_b, min_support=SUP_B, min_conf=MIN_CONF,
                         min_lift=MIN_LIFT)

    frame_a = _to_frame(rules_a, "A (1996+)")
    frame_b = _to_frame(rules_b, "B (2011+ — pit bins descriptive only)")
    frame_a.to_csv(OUT_DIR / "rules_run_a.csv", index=False)
    frame_b.to_csv(OUT_DIR / "rules_run_b.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
    _bar(axes[0], frame_a, "Run A (1996+, support 0.02)")
    _bar(axes[1], frame_b, "Run B (2011+, support 0.05)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top_rules.png", dpi=150)
    plt.close()

    def cons_counts(frame: pd.DataFrame) -> dict:
        return frame["consequent"].value_counts().to_dict()

    summary = {
        "thresholds": {
            "run_a_support": SUP_A,
            "run_b_support": SUP_B,
            "min_confidence": MIN_CONF,
            "min_lift": MIN_LIFT,
            "top_n": TOP_N,
            "amended": "2026-11-27: original conf 0.6 unattainable for "
                       "positive outcomes (base win 0.047/podium 0.095)",
        },
        "run_a": {
            "rows": int(len(rows_a)),
            "n_rules": int(len(rules_a)),
            "kept_top": int(len(frame_a)),
            "consequents_kept": cons_counts(frame_a),
            "top_rule": frame_a.head(1).to_dict("records"),
        },
        "run_b": {
            "rows": int(len(rows_b)),
            "n_rules": int(len(rules_b)),
            "kept_top": int(len(frame_b)),
            "consequents_kept": cons_counts(frame_b),
            "top_rule": frame_b.head(1).to_dict("records"),
            "label": "descriptive-not-predictive (pit bins concurrent "
                     "with the race outcome)",
        },
        "vocabulary_note": "items: grid tier, team tier, era band, form "
                          "quartile, pit bin (B only) -> outcome",
    }
    def _np_default(obj):
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"not JSON serializable: {type(obj)}")

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_np_default)
    )

    for name, frame in [("A", frame_a), ("B", frame_b)]:
        top = frame.head(3)
        print(f"run {name}: {summary[f'run_{name.lower()}']['n_rules']} rules "
              f"-> top {len(frame)} written")
        for r in top.itertuples():
            print(f"    {r.antecedent} -> {r.consequent}  "
                  f"sup={r.support:.3f} conf={r.confidence:.2f} "
                  f"lift={r.lift:.2f}")
    print(f"positive-outcome rules in A: "
          f"{frame_a['consequent'].isin(['out_win', 'out_podium']).sum()}")


if __name__ == "__main__":
    run()
