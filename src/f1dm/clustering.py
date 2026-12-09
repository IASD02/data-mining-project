r"""DBSCAN clustering of career profiles + teammate leaderboard aggregation."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from f1dm.leakage import assert_leak_free

CLUSTER_COLS = [
    "z_win",
    "z_podium",
    "z_top10",
    "z_dnf",
    "z_qual_beat",
    "z_pos_gain",
    "z_pos_sd",
]


def scaled_profile_matrix(career: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Era-normalized profile matrix for clustering.

    Missing z-scores (e.g. qual-beat for pre-1994 careers with no qualifying)
    are filled with 0 = the era mean, keeping the driver in the matrix without
    inventing information.
    """
    assert_leak_free(CLUSTER_COLS)
    filled = career[CLUSTER_COLS].fillna(0.0)
    X = StandardScaler().fit_transform(filled.values)
    return X, filled


def k_distance_sorted(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Sorted distances from each point to its k-th nearest neighbor."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nn.kneighbors(X)
    return np.sort(dists[:, -1])


def knee_eps(kdist: np.ndarray) -> float:
    """Knee of the k-distance curve: point farthest from the chord
    joining the curve's endpoints."""
    y = np.asarray(kdist, dtype=float)
    n = len(y)
    if n < 3:
        raise ValueError("need at least 3 k-distances")
    x = np.arange(n, dtype=float)
    x0, y0 = x[0], y[0]
    x1, y1 = x[-1], y[-1]
    denom = np.hypot(x1 - x0, y1 - y0)
    if denom == 0:
        return float(y[len(y) // 2])
    dist = np.abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / denom
    return float(y[int(np.argmax(dist))])


def sweep_dbscan(
    X: np.ndarray, eps_values: np.ndarray, min_samples: int = 5
) -> pd.DataFrame:
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X)
        found = labels[labels != -1]
        rows.append(
            {
                "eps": round(float(eps), 2),
                "n_clusters": int(len(set(found))),
                "noise_share": float((labels == -1).mean()),
            }
        )
    return pd.DataFrame(rows)


def fit_dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def build_leaderboard(pairings: pd.DataFrame, min_shared: int = 8) -> pd.DataFrame:
    """Aggregate teammate pairings into one row per driver, best record first.

    Pairings below min_shared are dropped again at this boundary, so the
    leaderboard can never expose an under-threshold comparison.
    """
    p = pairings[pairings["shared_races"] >= min_shared].copy()
    if p.empty:
        raise ValueError(f"no pairings with >= {min_shared} shared races")

    def agg(group: pd.DataFrame) -> pd.Series:
        shared = group["shared_races"]
        qshared = group["quali_shared"]
        wins = group["race_battle_win_rate"] > 0.5
        qtotal = qshared.sum()
        weighted_quali = (
            float((group["quali_win_rate"] * qshared).sum() / qtotal)
            if qtotal > 0
            else float("nan")
        )
        return pd.Series(
            {
                "n_pairings": len(group),
                "seasons_active": group["year"].nunique(),
                "partners": group["partner_driverId"].nunique(),
                "total_shared_races": int(shared.sum()),
                "weighted_race_win_rate": float(
                    (group["race_battle_win_rate"] * shared).sum() / shared.sum()
                ),
                "weighted_quali_win_rate": weighted_quali,
                "constructors_beaten": int(
                    group.loc[wins, "constructorId"].nunique()
                ),
                "significant_pairings": int(
                    (
                        (group["wilcoxon_p"] < 0.05)
                        & (group["race_battle_win_rate"] > 0.5)
                    ).sum()
                ),
            }
        )

    board = (
        p.groupby("driverId")
        .apply(agg, include_groups=False)
        .reset_index()
        .sort_values(
            ["weighted_race_win_rate", "constructors_beaten"], ascending=False
        )
        .reset_index(drop=True)
    )
    return board
