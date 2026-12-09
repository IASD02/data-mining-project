import numpy as np
import pandas as pd
import pytest

from f1dm.clustering import (
    CLUSTER_COLS,
    build_leaderboard,
    fit_dbscan,
    k_distance_sorted,
    knee_eps,
    scaled_profile_matrix,
    sweep_dbscan,
)
from f1dm.leakage import assert_leak_free

CAREER = pd.read_parquet("data/features/v1/driver_profiles_career.parquet")
PAIRS = pd.read_parquet("data/features/v1/teammate_pairs.parquet")


def test_cluster_cols_are_leak_free():
    assert_leak_free(CLUSTER_COLS)
    assert len(CLUSTER_COLS) == 7


def test_scaled_matrix_has_no_missing_values():
    X, filled = scaled_profile_matrix(CAREER)
    assert X.shape == (len(CAREER), len(CLUSTER_COLS))
    assert np.isfinite(X).all(), "NaNs survived into the clustering matrix"


def test_kdistance_and_knee_on_synthetic_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack(
        [rng.normal(0, 0.3, (50, 2)), rng.normal(6, 0.3, (50, 2))]
    )
    dists = k_distance_sorted(X, k=5)
    assert len(dists) == 100
    assert (np.diff(dists) >= 0).all(), "k-distances must be sorted"
    eps = knee_eps(dists)
    assert dists.min() <= eps <= dists.max()


def test_sweep_covers_the_planned_range():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (120, 3))
    eps_values = np.round(np.arange(0.5, 4.0, 0.1), 1)
    sweep = sweep_dbscan(X, eps_values, min_samples=5)
    assert np.allclose(sweep["eps"].values, eps_values)
    assert sweep["noise_share"].between(0, 1).all()
    assert (sweep["n_clusters"] >= 0).all()
    assert sweep["noise_share"].is_monotonic_decreasing


def test_fit_dbscan_separates_distant_blobs():
    rng = np.random.default_rng(2)
    X = np.vstack(
        [rng.normal(0, 0.2, (40, 2)), rng.normal(8, 0.2, (40, 2))]
    )
    labels = fit_dbscan(X, eps=1.0, min_samples=5)
    assert len(labels) == 80
    clusters = set(labels) - {-1}
    assert len(clusters) == 2
    assert (labels[:40] == labels[0]).all()
    assert (labels[40:] == labels[40]).all()


def test_leaderboard_respects_min_shared_and_rates():
    lb = build_leaderboard(PAIRS, min_shared=8)
    assert len(lb) > 50
    assert lb["weighted_race_win_rate"].between(0, 1).all()
    assert lb["weighted_quali_win_rate"].between(0, 1).all()
    assert (lb["n_pairings"] >= 1).all()
    assert (lb["constructors_beaten"] >= 0).all()
    assert lb["weighted_race_win_rate"].is_monotonic_decreasing


def test_leaderboard_threshold_actually_filters():
    lb8 = build_leaderboard(PAIRS, min_shared=8)
    lb15 = build_leaderboard(PAIRS, min_shared=15)
    assert len(lb15) <= len(lb8)


def test_beaten_constructors_only_count_wins():
    lb = build_leaderboard(PAIRS, min_shared=8)
    wins = PAIRS[PAIRS["race_battle_win_rate"] > 0.5]
    per_driver_wins = wins.groupby("driverId")["constructorId"].nunique()
    for row in lb.itertuples():
        expected = int(per_driver_wins.get(row.driverId, 0))
        assert row.constructors_beaten == expected


def test_leaderboard_zero_quali_shared_does_not_warn():
    import warnings

    pairs = pd.DataFrame(
        {
            "driverId": [1, 1],
            "partner_driverId": [2, 3],
            "constructorId": [10, 11],
            "year": [2010, 2011],
            "shared_races": [10, 10],
            "quali_shared": [0, 0],
            "race_battle_win_rate": [0.6, 0.7],
            "quali_win_rate": [0.5, 0.5],
            "wilcoxon_p": [0.01, 0.02],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lb = build_leaderboard(pairs, min_shared=8)
    assert len(lb) == 1
    assert np.isnan(lb["weighted_quali_win_rate"].iloc[0])
