# F1 Driver vs Car — Design Spec

**Date:** 2026-11-26 · **Status:** Approved · **Scope:** Full project (single person, all deliverables)

**Goal:** Build a reproducible data-mining pipeline over the 14 Ergast CSVs that answers *"how much of F1 success comes from the driver, and how much from the car?"* via three independent analyses, integrated into one conclusion, with a Streamlit dashboard, written report, slides, and a documented repository.

**Architecture:** Immutable `archive/*.csv` → 8 numbered pipeline stages, each writing versioned parquet/JSON artifacts → three independent analyses → integration → dashboard/report. Notebooks only for EDA. `run.py` rebuilds everything end to end; stage logic lives in the testable `src/f1dm/` package.

**Tech stack:** Python 3.12, pandas, scikit-learn (RandomForest / HistGradientBoosting / DBSCAN), mlxtend (Apriori), Streamlit, pyarrow, pytest. Environment managed with `uv` against the existing `.venv`.

## 1. Data reality (verified 2026-11-26)

| Table | Rows | Coverage | Notes |
|---|---|---|---|
| results | 26,759 | 1950–2024 | `position` empty on 10,953 rows; `grid=0` on 1,638 (pit lane, not pole) |
| races | 1,125 | 1950–2024 | fp/quali/sprint columns sparse pre-modern |
| qualifying | 10,494 | 1994–2024 | q3 missing 65%, q2 44% |
| lap_times | 589,081 | 1996–2024 | — |
| pit_stops | 11,371 | 2011–2024 | only 285 races |
| sprint_results | 360 | 2021–2024 | not used |
| status | 139 values | full | Engine 2026, Accident 1062, Collision 854, Gearbox 810, Spun off 795 … |

Missing values are coded `\N` → must be read as NaN or numeric columns load as text. Points systems change repeatedly (1960 max 8 → 1990: 9 → 2003: 10 → 2010: 25 → 2021: 26) → raw points are never comparable across eras.

## 2. Locked decisions

| Decision | Value | Rationale |
|---|---|---|
| Era strategy | Dual-era: full 1950+ core, modern view 1996+, pit view 2011+ | matches actual coverage of each table |
| Primary classifier | `HistGradientBoostingClassifier` (XGBoost-equivalent in sklearn) | no extra native dependency |
| Baselines | LogisticRegression + RandomForest, all `class_weight='balanced'` | imbalance: win/podium classes are rare |
| Target `finish_tier` | win / podium (2–3) / top10 (4–10) / none, by `positionOrder` | era-independent (unlike points) |
| DNF definition | `statusId` not in {Finished, +N Laps, Classified} | `+N Lap` statuses are finishers |
| DNF causes | mechanical / crash / other via `DFN_CAUSE_MAP` | needs documented mapping |
| Teammate minimum | ≥ 8 shared races per pairing | small-sample guard |
| Association runs | Run A: 1996+ (support 0.02) · Run B: 2011+ adds pit bins (support 0.05) — *amended 2026-11-27 from 0.05/0.1* | pit data only exists 2011+; avoids contaminating Run A |
| Rules filter | lift ≥ 1.2 and confidence ≥ 0.35, top 30 by lift — *amended 2026-11-27 from conf 0.6: with 4-way outcomes (win base 0.047, podium 0.095) no positive-outcome rule can reach 0.6 confidence (best antecedent 0.37); 0.35 admits them while still beating base rates by 3–8× lift* | report-relevant subset |
| Leakage rule | every feature must be in the pre-race whitelist; pipeline fails otherwise | post-race columns are labels/metrics only |
| Dashboard | Streamlit, tabs read `results/` only, never recompute | keeps demo reproducible |

## 3. Leakage policy (non-negotiable)

Post-race columns: `position, positionOrder, points, time, milliseconds, rank, fastestLap, fastestLapTime, fastestLapSpeed, laps, statusId, is_dnf, finish_tier, dnf_cause`.

- May be a **label** (classification target) or an **analysis metric** (e.g. grid-to-finish delta, teammate battle) — never a feature.
- Form/strength features use only prior races: `groupby().shift(1)` semantics, standings rows from races before the current one.
- Pit-stop count is *concurrent* with the race → allowed only in association rules (descriptive), labeled non-predictive.

## 4. Feature layer (v1)

**driver_race** (one row per driver per race): `grid` (0→NaN + `pit_lane_start`), `grid_tier` (P1–3/4–10/11+), `qual_pos`, `qual_q1_s..q3_s`, `constructor_form` (mean positionOrder of prior 5 races, shifted), `constructor_standings_pts_entering`, `team_tier` (top3/mid/back from entering strength), `driver_form_pct` (prior-5 position percentile), `driver_starts_entering`, `age_entering`, `era_band` (1950–93 / 1994–2010 / 2011+), `year`, `circuit_id`, `circuit_alt`.

**driver_profiles** (driver × season, plus career view): `win_rate, podium_rate, top10_rate, dnf_rate, qual_beat_rate, avg_pos_gain, pos_sd`, all plus era-normalized z-scores.

**teammate_pairs** (season × constructor × driver, only pairs with ≥ 8 shared races): `shared_races, quali_win_rate, race_battle_win_rate, points_pct_diff, wilcoxon_p`.

Outputs: `data/features/v1/{driver_race,driver_profiles,teammate_pairs}.parquet`, version folder pinned by analyses, `CHANGELOG.md` entry per version.

## 5. Analyses

1. **Classification** (`results/classification/`): A1 `finish_tier` on finishing rows; A2 `is_dnf` binary; A3 stretch `dnf_cause` 3-class. **Season-blocked CV** (train seasons ≤ Y, test Y+1, gap 1 — never random row splits). Metrics: macro-F1, per-class F1, confusion matrix, class-balance table. Importance via `permutation_importance`, grouped into **car** vs **driver** vs **context** — the core evidence for the research question.
2. **Clustering** (`results/clustering/`, `results/teammates/`): DBSCAN on scaled profiles, `min_samples=5`, eps chosen by k-distance knee (sweep 0.5–3.9 step 0.1); noise = outlier drivers; PCA(2) projection for the dashboard. Teammate leaderboard by `race_battle_win_rate` with Wilcoxon p; flag drivers who beat teammates in ≥ 3 different constructors.
3. **Association** (`results/association/`): Apriori on binned transactions — Run A (1996+): grid_tier × team_tier × era_band × driver_form quartile → finish_tier, support 0.02. Run B (2011+): + `pit_bin` (≤1/2/≥3), support 0.05, labeled descriptive-not-predictive. (Support/confidence amended 2026-11-27 — see locked table.)

**Integration** (`results/integration.md`): (1) car-vs-driver share of grouped permutation importance, (2) top 10 teammate overperformers at p<0.05, (3) strongest car-dominated vs driver-dominated rules. Fails if any upstream results dir is missing.

## 6. Deliverables

- `dashboard/app.py` — 6 tabs: Overview, Classification, Clustering, Teammates, Association (A/B toggle), Data.
- `report/report.md` — RQ → data & preprocessing → feature layer → methods → results → integrated discussion → limitations → conclusion.
- `slides/` — 12–15 slides, headline = integration statement.
- Docs: README, architecture, data-dictionary, data-quality-log, feature-spec, decisions, methods/{classification,clustering,association}.md, CHANGELOG.

## 7. Verification

- `pytest -q`: ingest schema/`\N` handling, row counts (26,759), zero orphan FKs, zero duplicate (raceId, driverId), status→cause map completeness, no feature backfill across a driver's first race, leakage whitelist rejects `points`, CV season disjointness, rule item vocabulary, teammate threshold, dashboard smoke test.
- Final gate: `rm -rf data/staging data/processed data/features results && python run.py --force` exits 0.

## 8. Timeline

- **M1:** Tasks 1–6 (scaffold, ingest, quality log, master, features, EDA)
- **M2:** Tasks 7–9 (classification, clustering, association — independent)
- **M3:** Tasks 10–11 (integration, dashboard)
- **M4:** Tasks 12–13 (report, slides, final verification)
