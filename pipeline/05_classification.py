r"""Stage 05: classification analysis on the modern view (1996+).

Three tasks x three models, evaluated with season-blocked CV.
Outputs: results/classification/{metrics.json, importance.csv, confusion_*.png}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1dm.eval import (
    IMPORTANCE_GROUP,
    SeasonBlockedCV,
    classification_metrics,
    grouped_importance,
)
from f1dm.features import FEATURE_COLS
from f1dm.leakage import assert_leak_free

FEATURES_DIR = Path("data/features/v1")
OUT_DIR = Path("results/classification")

CATEGORICAL = ["grid_tier", "team_tier", "era_band"]
NUMERIC = [c for c in FEATURE_COLS if c not in CATEGORICAL]
RANDOM_STATE = 42

TASKS = {
    "finish_tier": {
        "labels": ["win", "podium", "top10", "none"],
        "row_filter": lambda df: ~df["is_dnf"],
        "target": "finish_tier",
    },
    "is_dnf": {
        "labels": ["finished", "dnf"],
        "row_filter": lambda df: np.ones(len(df), dtype=bool),
        "target": "_is_dnf_label",
    },
    "dnf_cause": {
        "labels": ["mechanical", "crash", "other"],
        "row_filter": lambda df: df["is_dnf"],
        "target": "dnf_cause",
    },
}


def build_models() -> dict[str, Pipeline]:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # Trees can take NaN, but an all-NaN column (q2/q3 pre-2000 folds)
    # breaks HistGradientBoosting's binner -> constant-fill those columns.
    tree_pre = ColumnTransformer(
        [
            ("cat", ohe, CATEGORICAL),
            (
                "num",
                SimpleImputer(strategy="median", keep_empty_features=True),
                NUMERIC,
            ),
        ]
    )
    logreg_pre = ColumnTransformer(
        [
            ("cat", ohe, CATEGORICAL),
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
        ]
    )
    return {
        "logistic": Pipeline(
            [
                ("pre", logreg_pre),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, class_weight="balanced"),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("pre", tree_pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("pre", tree_pre),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run_task(name: str, spec: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows = df[spec["row_filter"](df)].copy()
    y_all = rows[spec["target"]].astype(str)
    X_all = rows[FEATURE_COLS]
    groups = rows["year"].to_numpy()

    cv = SeasonBlockedCV(n_splits=5, gap_seasons=1)
    labels = spec["labels"]

    def scorer(estimator, X, y):
        return f1_score(
            y, estimator.predict(X), average="macro",
            labels=labels, zero_division=0,
        )

    task_result: dict = {
        "n_rows": int(len(rows)),
        "n_scored_hint": "metrics cover the 5 blocked test seasons only",
        "class_balance": {
            str(k): round(v, 4) for k, v in y_all.value_counts(normalize=True).items()
        },
        "models": {},
    }
    predictions: dict[str, dict] = {}
    importance_acc: dict[str, list[np.ndarray]] = {}

    for model_name, model in build_models().items():
        y_pred = pd.Series(index=rows.index, dtype="object")
        fold_scores: list[float] = []
        importances = []

        for train_idx, test_idx in cv.split(X_all, groups=groups):
            X_train, X_test = X_all.iloc[train_idx], X_all.iloc[test_idx]
            y_train, y_test = y_all.iloc[train_idx], y_all.iloc[test_idx]
            model.fit(X_train, y_train)
            y_pred.iloc[test_idx] = model.predict(X_test)
            fold_scores.append(
                f1_score(
                    y_test, y_pred.iloc[test_idx], average="macro",
                    labels=spec["labels"], zero_division=0,
                )
            )
            res = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=5,
                random_state=RANDOM_STATE,
                scoring=scorer,
                n_jobs=-1,
            )
            importances.append(res.importances_mean)

        scored = y_pred.notna()
        metrics = classification_metrics(
            y_all[scored], y_pred[scored].values, spec["labels"]
        )
        metrics["fold_macro_f1"] = [round(s, 4) for s in fold_scores]
        task_result["models"][model_name] = metrics
        predictions[model_name] = y_pred
        importance_acc[model_name] = importances

    # per-feature importance: mean over folds
    importance_rows = []
    grouped_by_model = {}
    for model_name, folds in importance_acc.items():
        mean_imp = np.mean(folds, axis=0)
        imp_map = dict(zip(FEATURE_COLS, mean_imp))
        grouped_by_model[model_name] = grouped_importance(imp_map)
        for feature in FEATURE_COLS:
            importance_rows.append(
                {
                    "task": name,
                    "model": model_name,
                    "feature": feature,
                    "importance_mean": float(imp_map[feature]),
                    "group": IMPORTANCE_GROUP[feature],
                }
            )
    imp_df = pd.DataFrame(importance_rows)

    best = max(
        task_result["models"],
        key=lambda m: task_result["models"][m]["macro_f1"],
    )
    task_result["best_model"] = best
    task_result["grouped_importance"] = grouped_by_model[best]

    # confusion matrix figure for the best model
    labels = spec["labels"]
    cm = np.asarray(task_result["models"][best]["confusion"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"{name} — {best} (macro-F1 {task_result['models'][best]['macro_f1']:.3f})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"confusion_{name}.png", dpi=150)
    plt.close()
    return task_result, imp_df


def run() -> None:
    import warnings

    # early-fold training sets have no q2/q3 observations at all;
    # the logreg imputer legitimately drops those columns there
    warnings.filterwarnings(
        "ignore", message="Skipping features without any observed values"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(FEATURES_DIR / "driver_race.parquet")
    df = df[df["year"] >= 1996].copy()
    assert_leak_free(FEATURE_COLS)
    df["pit_lane_start"] = df["pit_lane_start"].astype(float)
    df["is_dnf"] = df["is_dnf"].astype(bool)
    df["_is_dnf_label"] = np.where(df["is_dnf"], "dnf", "finished")
    df["dnf_cause"] = df["dnf_cause"].astype(str)

    report = {
        "era": "1996+",
        "features": "v1 (18, leak-checked)",
        "cv": "SeasonBlockedCV(n_splits=5, gap_seasons=1)",
        "tasks": {},
    }
    all_importance = []
    for name, spec in TASKS.items():
        result, imp_df = run_task(name, spec, df)
        report["tasks"][name] = result
        all_importance.append(imp_df)
        best = result["best_model"]
        print(
            f"{name:12s} best={best:24s} macro-F1={result['models'][best]['macro_f1']:.3f} "
            f"| car={result['grouped_importance']['car']:.2f} "
            f"driver={result['grouped_importance']['driver']:.2f} "
            f"context={result['grouped_importance']['context']:.2f}"
        )

    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    pd.concat(all_importance).to_csv(OUT_DIR / "importance.csv", index=False)
    print(f"-> {OUT_DIR}/metrics.json, importance.csv, confusion_*.png")


if __name__ == "__main__":
    run()
