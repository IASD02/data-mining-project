# Method note — Classification (analysis 1)

**Stage:** `pipeline/05_classification.py` · **Input:** `data/features/v1/driver_race.parquet` filtered to **1996+** (11,496 rows) · **Guard:** `assert_leak_free(FEATURE_COLS)` runs before any fitting.

## Tasks

| Task | Target | Rows | Class balance |
|---|---|---|---|
| A1 `finish_tier` | win / podium / top10 / none (classified finishes only) | 8,494 | 6.4% win, 12.8% podium, 44.1% top10, 36.7% none |
| A2 `is_dnf` | finished / dnf (all starts) | 11,496 | 73.9% / 26.1% |
| A3 `dnf_cause` | mechanical / crash / other (DNF rows) | 3,002 | 56.2% / 37.0% / 6.8% |

## Models

1. **Logistic regression** (baseline) — one-hot categoricals, median-imputed + standardized numerics (all-NaN columns like q2/q3 in pre-2000 folds are dropped), `class_weight='balanced'`.
2. **Random forest** — 500 trees, `class_weight='balanced'`, NaN median-filled (constant where a fold has no observations).
3. **Hist gradient boosting** — sklearn's XGBoost-equivalent, `class_weight='balanced'`.

All use the same 18 pre-race features; no target-derived column is reachable (leakage guard).

## Validation: season-blocked CV

`SeasonBlockedCV(n_splits=5, gap_seasons=1)` — expanding window: test seasons spread across 1996–2024 (2001, 2006, 2011, 2015, 2020), training on **all seasons ≤ test−2**; the gap season is never trained on. A unit test proves no season appears in both sides. Random row splits would leak serially-correlated form features and inflate scores; we do not use them.

**Metric:** macro-F1 (primary), plus per-class F1, accuracy, confusion matrices. Metrics are pooled over the 5 test seasons; fold-wise scores are reported alongside (see `metrics.json`).

## Results (2026-11-26 run)

| Task | Best model | macro-F1 | runner-up |
|---|---|---|---|
| A1 finish_tier | random forest | **0.576** (folds 0.54–0.60) | logistic 0.553, HGB 0.554 |
| A2 is_dnf | random forest | **0.593** | HGB 0.581, logistic 0.574 |
| A3 dnf_cause | hist gradient boosting | **0.409** | RF 0.373, logistic 0.356 |

Reading: A1/A2 sit ~0.55–0.60 macro-F1 against majority baselines near 0.3–0.4 — pre-race information is informative but far from deterministic (racing is stochastic: collisions, strategy, weather, safety cars). A3 is weak-to-moderate, consistent with the "other" class being only 6.8% and retirement causes being partly chance.

## Feature importance → driver-vs-car split

Permutation importance (`n_repeats=5`, macro-F1 scoring) per fold, averaged, then grouped:

| Task | **Car** | Driver | Context |
|---|---|---|---|
| A1 finish_tier | **0.90** | 0.16 | −0.06 |
| A2 is_dnf | **0.76** | 0.06 | 0.18 |
| A3 dnf_cause | **0.55** | 0.32 | 0.13 |

Groups (`IMPORTANCE_GROUP` in `src/f1dm/eval.py`):

- **car** = `constructor_form, team_tier, constructor_standings_pts_entering, grid, grid_tier, qual_*` (9)
- **driver** = `driver_form_pct, driver_starts_entering, age_entering` (3)
- **context** = `era_band, year, round, circuit_*, pit_lane_start` (6)

Shares are normalized to sum to 1 per model; individual permutation importances may be **negative** (feature worse than random when permuted), which is why context shows −0.06 for A1 — treated as zero signal, not as a negative effect.

**Interpretation and caveat:** car-grouped features dominate A1/A2 (0.90 / 0.76) — the headline evidence that machinery drives outcomes. The caveat, stated in the report: `grid` and `qual_*` contain *both* car pace and driver qualifying skill; assigning them wholly to "car" is an approximation. The teammate analysis (Task 8) isolates the pure driver effect, and Task 10 combines the two views.

## Artifacts

`results/classification/metrics.json` (all models, folds, grouped importance) · `importance.csv` (task × model × feature) · `confusion_{finish_tier,is_dnf,dnf_cause}.png`.
