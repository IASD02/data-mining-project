import numpy as np
import pytest

from f1dm.eval import IMPORTANCE_GROUP, SeasonBlockedCV, classification_metrics
from f1dm.features import FEATURE_COLS


def _groups(years_per_season=4):
    return np.repeat(np.arange(1996, 2025), years_per_season)


def test_yields_expected_number_of_folds():
    groups = _groups()
    cv = SeasonBlockedCV(n_splits=5, gap_seasons=1)
    splits = list(cv.split(np.zeros(len(groups)), groups=groups))
    assert len(splits) == 5
    assert cv.get_n_splits() == 5


def test_no_season_appears_in_both_train_and_test():
    groups = _groups()
    X = np.zeros((len(groups), 2))
    cv = SeasonBlockedCV(n_splits=5, gap_seasons=1)
    for train, test in cv.split(X, groups=groups):
        train_seasons = set(groups[train])
        test_seasons = set(groups[test])
        assert train_seasons.isdisjoint(test_seasons), (
            f"season leakage: {train_seasons & test_seasons}"
        )


def test_gap_season_is_excluded_from_train():
    groups = _groups()
    X = np.zeros((len(groups), 2))
    cv = SeasonBlockedCV(n_splits=5, gap_seasons=1)
    for train, test in cv.split(X, groups=groups):
        t = int(groups[test][0])
        train_seasons = set(groups[train])
        assert t - 1 not in train_seasons, "gap season leaked into training"
        assert max(train_seasons) <= t - 2
        assert all(s < t for s in train_seasons)


def test_folds_are_non_empty_and_strictly_ordered():
    groups = _groups()
    X = np.zeros((len(groups), 2))
    cv = SeasonBlockedCV(n_splits=5, gap_seasons=1)
    for train, test in cv.split(X, groups=groups):
        assert len(train) > 0 and len(test) > 0
        assert len(np.unique(groups[test])) == 1


def test_rejects_too_few_seasons():
    groups = np.repeat(np.arange(2000, 2004), 5)  # only 4 seasons
    with pytest.raises(ValueError):
        list(SeasonBlockedCV(n_splits=5).split(np.zeros((20, 1)), groups=groups))


def test_classification_metrics_contract():
    y_true = np.array(["win", "podium", "none", "none", "win"])
    y_pred = np.array(["win", "podium", "none", "win", "none"])
    out = classification_metrics(y_true, y_pred, labels=["win", "podium", "none"])
    assert set(out) >= {"macro_f1", "per_class_f1", "confusion", "n_test", "accuracy"}
    assert 0.0 <= out["macro_f1"] <= 1.0
    assert out["n_test"] == 5
    assert set(out["per_class_f1"]) == {"win", "podium", "none"}
    assert len(out["confusion"]) == 3


def test_importance_groups_cover_every_feature():
    assert set(IMPORTANCE_GROUP) == set(FEATURE_COLS)
    assert set(IMPORTANCE_GROUP.values()) <= {"car", "driver", "context"}
