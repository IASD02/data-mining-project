r"""Stage 06: DBSCAN clustering of career profiles + teammate leaderboard.

Outputs:
  results/clustering/{eps_sweep.png, pca_scatter.png, labels.csv, summary.json}
  results/teammates/leaderboard.csv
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
from sklearn.decomposition import PCA

from f1dm.clustering import (
    CLUSTER_COLS,
    build_leaderboard,
    fit_dbscan,
    k_distance_sorted,
    knee_eps,
    scaled_profile_matrix,
    sweep_dbscan,
)

FEATURES_DIR = Path("data/features/v1")
CLUSTER_DIR = Path("results/clustering")
TEAMMATE_DIR = Path("results/teammates")
MIN_SAMPLES = 5
EPS_VALUES = np.round(np.arange(0.5, 4.0, 0.1), 1)


def run() -> None:
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    TEAMMATE_DIR.mkdir(parents=True, exist_ok=True)

    career = pd.read_parquet(FEATURES_DIR / "driver_profiles_career.parquet")
    drivers = pd.read_parquet("data/staging/drivers.parquet")
    drivers["name"] = (
        drivers["forename"].fillna("") + " " + drivers["surname"].fillna("")
    ).str.strip()

    X, _ = scaled_profile_matrix(career)

    # --- eps selection: k-distance knee, shown against the full sweep ---
    kdist = k_distance_sorted(X, k=MIN_SAMPLES)
    knee = knee_eps(kdist)
    eps_used = float(np.clip(round(knee * 10) / 10, EPS_VALUES[0], EPS_VALUES[-1]))
    sweep = sweep_dbscan(X, EPS_VALUES, min_samples=MIN_SAMPLES)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(kdist, lw=1.8, color="slateblue")
    knee_idx = int(np.argmin(np.abs(kdist - knee)))
    axes[0].scatter([knee_idx], [kdist[knee_idx]], color="red", zorder=3,
                    label=f"knee ≈ {knee:.2f}")
    axes[0].set_title("k-distance graph (k=5)")
    axes[0].set_xlabel("points sorted by 5-NN distance")
    axes[0].set_ylabel("distance")
    axes[0].legend()

    axes[1].plot(sweep["eps"], sweep["n_clusters"], "o-", color="teal", label="clusters")
    axes[1].axvline(eps_used, ls="--", color="red", lw=1,
                    label=f"chosen eps = {eps_used}")
    ax2 = axes[1].twinx()
    ax2.plot(sweep["eps"], sweep["noise_share"], "s--", color="gray", alpha=0.6)
    ax2.set_ylabel("noise share")
    axes[1].set_title("DBSCAN sweep: clusters vs eps")
    axes[1].set_xlabel("eps")
    axes[1].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CLUSTER_DIR / "eps_sweep.png", dpi=150)
    plt.close()

    # --- final clustering ---
    labels = fit_dbscan(X, eps=eps_used, min_samples=MIN_SAMPLES)
    found = sorted(set(labels) - {-1})
    noise_share = float((labels == -1).mean())

    out = career[["driverId", "era_band", "n_races", "win_rate"]].copy()
    out["cluster"] = labels
    out["is_noise"] = labels == -1
    out = out.merge(drivers[["driverId", "name", "driverRef"]], on="driverId",
                    how="left")
    out.to_csv(CLUSTER_DIR / "labels.csv", index=False)

    # --- PCA(2) scatter ---
    coords = PCA(n_components=2, random_state=0).fit_transform(X)
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    noise = labels == -1
    scatter = ax.scatter(coords[~noise, 0], coords[~noise, 1],
                          c=labels[~noise], cmap="tab10", s=28, alpha=0.75)
    ax.scatter(coords[noise, 0], coords[noise, 1], marker="x", s=34,
               color="red", label=f"noise / outliers ({int(noise.sum())})")
    ax.set_title(f"DBSCAN on career profiles — eps={eps_used}, "
                 f"{len(found)} clusters")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="best")
    plt.colorbar(scatter, ax=ax, label="cluster")
    plt.tight_layout()
    plt.savefig(CLUSTER_DIR / "pca_scatter.png", dpi=150)
    plt.close()

    # --- teammate leaderboard ---
    pairs = pd.read_parquet(FEATURES_DIR / "teammate_pairs.parquet")
    board = build_leaderboard(pairs, min_shared=8)
    board = board.merge(drivers[["driverId", "name", "driverRef"]], on="driverId",
                        how="left")
    board.to_csv(TEAMMATE_DIR / "leaderboard.csv", index=False)

    top_outliers = (
        out[out["is_noise"]]
        .sort_values("win_rate", ascending=False)
        .head(10)[["driverId", "name", "era_band", "win_rate", "n_races"]]
        .to_dict("records")
    )
    summary = {
        "n_drivers": int(len(career)),
        "features": CLUSTER_COLS,
        "min_samples": MIN_SAMPLES,
        "eps_used": eps_used,
        "knee_raw": round(knee, 3),
        "n_clusters": len(found),
        "noise_share": round(noise_share, 4),
        "noise_count": int(noise.sum()),
        "cluster_sizes": {
            str(c): int((labels == c).sum()) for c in found
        },
        "top_outliers_by_win_rate": top_outliers,
        "leaderboard_top5": board.head(5)[
            ["driverId", "name", "weighted_race_win_rate",
             "constructors_beaten", "significant_pairings"]
        ].to_dict("records"),
    }
    def _np_default(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"not JSON serializable: {type(obj)}")

    (CLUSTER_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_np_default)
    )

    print(
        f"DBSCAN eps={eps_used} (knee {knee:.2f}) -> {len(found)} clusters, "
        f"noise {noise_share:.1%} ({int(noise.sum())}/{len(career)})"
    )
    print(f"leaderboard rows={len(board)} -> {TEAMMATE_DIR}/leaderboard.csv")
    print(
        "top noise by win rate:",
        ", ".join(
            f"{r['name']} ({r['win_rate']:.0%})" for r in top_outliers[:5]
        ),
    )
    print(
        "leaderboard head:",
        ", ".join(
            f"{r['name']} {r['weighted_race_win_rate']:.2f} vs {r['constructors_beaten']} teams"
            for r in summary["leaderboard_top5"]
        ),
    )


if __name__ == "__main__":
    run()
