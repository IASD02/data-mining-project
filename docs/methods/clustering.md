# Method note — Clustering + teammate battles (analysis 2)

**Stage:** `pipeline/06_clustering.py` · **Inputs:** `data/features/v1/driver_profiles_career.parquet` (861 drivers) and `teammate_pairs.parquet` (371 pairings, ≥ 8 shared races).

## Part A — DBSCAN on career profiles

**Matrix:** the 7 era-normalized z-scores (`z_win, z_podium, z_top10, z_dnf, z_qual_beat, z_pos_gain, z_pos_sd`), leak-checked, missing z's filled with 0 (= era mean; mostly pre-1994 careers with no qualifying data), then `StandardScaler`. Era z-scoring is what makes a 1950s win rate comparable to a 2010s one.

**Parameter choice:** `min_samples = 5` (locked in spec); `eps` chosen by the **k-distance knee** method — 5th-nearest-neighbor distances sorted, knee = point farthest from the chord of the curve (raw knee 1.64 → `eps = 1.6`, on the 0.5–3.9 grid). The full sweep (n_clusters and noise share vs eps) is saved in `eps_sweep.png` so the choice is auditable.

**Result (2026-11-27):** `eps=1.6` → **2 clusters + 7.7% noise (66/861)**

| Group | n | mean win rate | mean races |
|---|---|---|---|
| cluster 0 | 767 | 0.5% | 30 |
| cluster 1 | 28 | 0.0% | **1** (single-race careers) |
| noise (−1) | **66** | **9.2%** | 56 |

**Reading:** the dense cluster is ordinary career profiles; cluster 1 isolates single-race appearances; the **noise points are overwhelmingly the sport's outliers** — top noise by win rate: Wallard 50%, Fangio 47%, Ascari 41%, Vukovich 40%, Clark 35% (all pre-1970 champions whose win rates are extreme in *any* era representation). Caveat for the report: noise mixes genuine greatness with early-era drivers whose career shapes are sparse in the qualifying-dependent dimensions.

`labels.csv` holds every driver with cluster id, name, era, win rate. `pca_scatter.png` shows the 2-D projection (PCA fitted on the scaled matrix, for visualization only — clustering ran in 7-D).

## Part B — Teammate leaderboard (the pure driver-vs-car instrument)

Two drivers in the same constructor-season drive the **same car**, so the gap between them is machinery-free. `build_leaderboard(pairs, min_shared=8)` re-enforces the threshold at this boundary, aggregates per driver, and sorts by the shared-race-weighted race battle win rate:

| column | meaning |
|---|---|
| `weighted_race_win_rate` | Σ(win rate × shared races) / Σ shared races across pairings |
| `weighted_quali_win_rate` | same weighting for qualifying battles |
| `constructors_beaten` | distinct teammates-beaten constructors (win rate > 0.5) |
| `significant_pairings` | pairings where Wilcoxon signed-rank p < 0.05 **and** win rate > 0.5 |

**Top of the board (92 drivers with ≥ 8 shared races qualify):**

| Driver | pairings | shared races | weighted win rate | teams beaten | significant |
|---|---|---|---|---|---|
| Pedro de la Rosa | 1 | 20 | 0.89 | 1 | 1 |
| Jules Bianchi | 2 | 34 | 0.84 | 1 | 1 |
| Max Verstappen | 9 | 176 | 0.84 | 2 | 4 |
| Fernando Alonso | 15 | 295 | **0.78** | **5** | **10** |
| Michael Schumacher | 10 | 179 | 0.73 | 3 | 5 |
| Sebastian Vettel | 14 | 272 | 0.66 | 3 | 5 |

**Interpretation guard:** 30 of 92 drivers have a *single* pairing (de la Rosa and Bianchi top the list on one strong partnership each). The multi-team column is the credibility signal: **Alonso — 15 pairings, 295 shared races, 5 different teammates beaten, 10 statistically significant pairings — is the strongest evidence in the dataset of driver skill independent of machinery.** Verstappen's 0.84 across 9 pairings is the strongest active-career case.

## Artifacts

`results/clustering/{eps_sweep.png, pca_scatter.png, labels.csv, summary.json}` · `results/teammates/leaderboard.csv`.
