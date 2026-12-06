r"""Evaluation utilities: season-blocked CV and imbalance-aware metrics."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

# How each feature is grouped for the driver-vs-car importance split.
# Caveat documented in docs/methods/classification.md: grid and qualifying
# reflect both car pace and driver input; they are grouped as "car" and the
# teammate analysis isolates the pure driver effect.
IMPORTANCE_GROUP: dict[str, str] = {
    "constructor_form": "car",
    "team_tier": "car",
    "constructor_standings_pts_entering": "car",
    "grid": "car",
    "grid_tier": "car",
    "qual_pos": "car",
    "qual_q1_s": "car",
    "qual_q2_s": "car",
    "qual_q3_s": "car",
    "driver_form_pct": "driver",
    "driver_starts_entering": "driver",
    "age_entering": "driver",
    "era_band": "context",
    "year": "context",
    "round": "context",
    "circuit_id": "context",
    "circuit_alt": "context",
    "pit_lane_start": "context",
}


class SeasonBlockedCV:
    """Expanding-window, season-blocked cross-validation.

    Test seasons are spread evenly across the available seasons; training uses
    only seasons strictly older than (test - gap_seasons). The gap season(s)
    are excluded from training entirely, blocking autocorrelated form features
    from leaking across the train/test boundary.
    """

    def __init__(self, n_splits: int = 5, gap_seasons: int = 1):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if gap_seasons < 0:
            raise ValueError("gap_seasons must be >= 0")
        self.n_splits = n_splits
        self.gap_seasons = gap_seasons

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("SeasonBlockedCV requires groups=season per row")
        seasons = np.asarray(groups)
        uniq = np.unique(seasons)
        if len(uniq) < self.n_splits + 2:
            raise ValueError(
                f"need at least n_splits + 2 seasons, got {len(uniq)}"
            )
        positions = np.linspace(1, len(uniq) - 1, self.n_splits + 2)[1:-1]
        test_seasons = uniq[positions.astype(int)]

        for test_season in test_seasons:
            train = np.where(seasons <= test_season - 1 - self.gap_seasons)[0]
            test = np.where(seasons == test_season)[0]
            if len(train) == 0 or len(test) == 0:
                raise ValueError(
                    f"empty fold for test season {test_season} "
                    f"(train={len(train)}, test={len(test)})"
                )
            yield train, test


def classification_metrics(y_true, y_pred, labels) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
        "per_class_f1": {
            str(label): float(v)
            for label, v in zip(
                labels,
                f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0),
            )
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "accuracy": float((y_true == y_pred).mean()),
        "n_test": int(len(y_true)),
    }


def grouped_importance(importances: dict[str, float]) -> dict[str, float]:
    """Aggregate per-feature importance into car / driver / context shares."""
    totals: dict[str, float] = {"car": 0.0, "driver": 0.0, "context": 0.0}
    for feature, value in importances.items():
        totals[IMPORTANCE_GROUP[feature]] += float(value)
    total = sum(totals.values())
    if total > 0:
        totals = {k: v / total for k, v in totals.items()}
    return totals
