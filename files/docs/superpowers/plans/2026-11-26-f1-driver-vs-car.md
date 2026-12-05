# F1 Driver vs Car — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One person builds a reproducible data-mining pipeline over the 14 Ergast CSVs that answers "how much of F1 success comes from the driver vs the car" via three independent analyses (classification, clustering, association rules), integrated into one conclusion, with a Streamlit dashboard, a full report, and a documented repo.

**Architecture:** Immutable `archive/*.csv` → 8 numbered pipeline stages, each writing versioned parquet/JSON artifacts → three independent analyses → integration → dashboard/report. Notebooks only for EDA. A single `run.py` rebuilds everything; stage logic lives in a testable `src/f1dm/` package.

**Tech Stack:** Python 3.12, pandas, scikit-learn (RF / HistGradientBoosting / DBSCAN), mlxtend (Apriori), Streamlit, pyarrow, pytest. Env managed with `uv` against the existing `.venv`.

**Spec:** `docs/superpowers/specs/2026-11-26-f1-driver-vs-car-design.md`

## Global Constraints

- `archive/` is read-only; never edit raw CSVs.
- All features must come from the pre-race whitelist in `docs/feature-spec.md`; pipeline **fails** on any non-whitelisted column (`src/f1dm/leakage.py`).
- Verified facts: master = **26,668 rows** (raw 26,759 minus 91 rows from 85 duplicate driver-race groups); modern view (1996+) = 11,496 rows; qualifying fully covered from 2003, partial 1996-2002.
- Locked thresholds: teammate pair ≥ **8 shared races**; modern era = **1996+**; pit-era = **2011+**; DNF = `statusId` not in {Finished, +N Laps, Classified}.
- `finish_tier` = {win, podium(2–3), top10(4–10), none} by `positionOrder` — era-independent, **not** points.
- Post-race columns may only be a *label* or an *analysis metric*, never a feature.
- Commit only: `docs/`, `tests/`, `src/`, `pipeline/`, `dashboard/`, `report/`, `slides/`, `data/processed/`, `data/features/`, `results/`, `run.py`, `requirements.txt`, `README.md`. Gitignored: `data/staging/`, `archive/`, `.venv/`, `.ipynb_checkpoints/`.

## File structure

```
run.py                      # runs stages 01→08 in order, --force rebuilds
pipeline/01_ingest.py … 08_integrate.py
src/f1dm/{io,schema,master,statusmap,features,leakage,eval,rules}.py
notebooks/00_eda.ipynb
dashboard/app.py
tests/{test_ingest,test_master,test_features,test_leakage,test_eval}.py
docs/{README,architecture,data-dictionary,data-quality-log,feature-spec,decisions}.md
docs/methods/{classification,clustering,association}.md
report/report.md   slides/   results/   CHANGELOG.md
```

---

### Task 1 — Scaffold, deps, spec ✅ (2026-11-26)

**Files:** `requirements.txt`, `.gitignore`, `README.md`, `docs/superpowers/specs/2026-11-26-f1-driver-vs-car-design.md`

- [x] Install deps into `.venv` with `uv pip install --python .venv/bin/python scikit-learn mlxtend streamlit pyarrow scipy pytest jupyter nbconvert`
- [x] Pin everything: `uv pip freeze --python .venv/bin/python > requirements.txt`
- [x] `.gitignore`: `.venv/`, `archive/`, `data/staging/`, `__pycache__/`, `.ipynb_checkpoints/`
- [x] README with repo map, pipeline diagram, quickstart
- [x] Design spec written
- [x] Verify: `python -c "import sklearn, mlxtend, streamlit, pyarrow, scipy, pytest"` → OK (sklearn 1.9.1, streamlit 1.67.0)
- [x] `git init` + initial commit

### Task 2 — Ingestion + schema (`01_ingest`) ✅ (2026-11-26)

**Files:** Create `src/f1dm/schema.py`, `src/f1dm/io.py`, `pipeline/01_ingest.py`, `tests/test_ingest.py`

**Interfaces:**
- `load_raw(name: str) -> pd.DataFrame` — reads `archive/<name>.csv` with `na_values=['\\N']`, `keep_default_na=True`
- `INGEST_FILES: dict[str, list[str]]` — expected columns per file (14 files)
- Produces `data/staging/<name>.parquet` (pyarrow) for every file

**Steps:**
- [x] Write failing tests: every CSV's columns match `schema.py` exactly; `\N` never appears in staging; `results.position` loads float; `results.milliseconds` loads float
- [x] Run `python -m pytest tests/test_ingest.py -v` → FAIL
- [x] Implement `schema.py` (column lists from the raw headers) + `io.py` + stage runner
- [x] Run tests → PASS
- [x] Commit `feat: raw ingestion with \N handling and schema check`

### Task 3 — Quality log (`02_quality`) ✅ (2026-11-26)

**Files:** Create `pipeline/02_quality.py`; outputs `docs/data-quality-log.md`, `docs/data-coverage.md`

- [x] Auto-generate per-table row/col counts + top missing columns % as Markdown
- [x] Generate races-per-season counts for results, qualifying, lap_times, pit_stops
- [x] Verify stated facts: results 1950–2024 (1,125 races), qualifying 1994+, lap_times 1996+, pit_stops 2011+ (285 races)
- [x] Manually append "Decision" entries: grid=0 (1,638 rows) → NaN + flag; `position` empty (10,953) → DNF marker; points system drift → never use raw points cross-era; `\N` → NaN
- [x] Commit `docs: data quality log`

### Task 4 — Master table + DNF (`03_master`, `04_status`) ✅ (2026-11-26)

**Files:** Create `src/f1dm/master.py`, `src/f1dm/statusmap.py`, `pipeline/03_master.py`, `tests/test_master.py`

**Interfaces:**
- `build_master() -> pd.DataFrame` — results⋈races⋈drivers⋈constructors⋈circuits⋈status (`validate='m:1'`) + qualifying left join + `results` year from races
- `DFN_CAUSE_MAP: dict[str, list[str]]` — {'mechanical': [...], 'crash': [...], 'other': [...]} covering all 139 status strings
- Produces `data/processed/master_driver_race.parquet` (full 1950+) and `master_modern.parquet` (≥1996) with `is_dnf`, `dnf_cause`, `finish_tier`

**Steps:**
- [x] Failing tests: 26,759 rows; zero orphan raceId/driverId/constructorId; zero duplicate `(raceId, driverId)`; `set(status) <= set(DFN_CAUSE_MAP)`; `finish_tier` has no nulls; `master_modern` > 15,000 rows
- [x] Run → FAIL; implement; run → PASS
- [x] Commit `feat: master table with DNF cause and finish tier`

### Task 5 — Feature layer + leakage guard (`05_features`) ✅ (2026-11-26)

**Files:** Create `src/f1dm/features.py`, `src/f1dm/leakage.py`, `pipeline/04_features.py`, `tests/test_features.py`, `tests/test_leakage.py`, `docs/feature-spec.md`

**Interfaces:**
- `build_driver_race(master) -> pd.DataFrame` — grid (0→NaN + `pit_lane_start`), grid_tier, qual_pos, qual times, constructor_form (prior-5 mean, `shift`), constructor_standings_pts_entering, team_tier, driver_form_pct (prior-5), driver_starts_entering, age_entering, era_band, circuit_id, circuit_alt
- `build_profiles(master) -> pd.DataFrame` — win_rate, podium_rate, top10_rate, dnf_rate, qual_beat_rate, avg_pos_gain, pos_sd + era z-scores
- `build_teammate_pairs(master, min_shared=8) -> pd.DataFrame` — shared_races, quali_win_rate, race_battle_win_rate, points_pct_diff, wilcoxon_p
- `assert_leak_free(cols: list[str]) -> None` — raises unless `cols ⊆ ALLOWED_FEATURES`
- `POST_RACE_COLS = {'position','positionOrder','points','time','milliseconds','rank','fastestLap','fastestLapTime','fastestLapSpeed','laps','statusId','is_dnf','finish_tier','dnf_cause'}`
- Produces `data/features/v1/{driver_race,driver_profiles,teammate_pairs}.parquet` + `CHANGELOG.md` entry

**Steps:**
- [x] Failing tests: no feature in `POST_RACE_COLS`; first race of a driver has NaN form (no backfill); all pairs `shared_races>=8`; adding `points` to a feature list raises `AssertionError`
- [x] Implement → PASS
- [x] Commit `feat: leak-safe feature layer v1`

### Task 6 — EDA notebook ✅ (2026-11-26)

**Files:** Create `notebooks/00_eda.ipynb` (reads master only)

- [x] Sections: table inventory, class balance of finish_tier/is_dnf, finish-position distribution by era, points-system proof (max points per year), qualifying coverage, DNF cause mix by decade, grid→finish relationship
- [x] Execute top-to-bottom: `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/00_eda.ipynb`
- [x] Commit `docs: EDA notebook`

### Task 7 — Classification ✅ (2026-11-27)

**Files:** Create `src/f1dm/eval.py`, `pipeline/05_classification.py`, `docs/methods/classification.md`

**Interfaces:**
- `SeasonBlockedCV(n_splits=5, gap_seasons=1)` — train seasons ≤ Y, test Y+1
- A1 `finish_tier` (finishing rows), A2 `is_dnf` (all rows), A3 stretch `dnf_cause` (DNF rows)
- Models: `LogisticRegression(max_iter=2000, class_weight='balanced')`, `RandomForestClassifier(n_estimators=500, class_weight='balanced')`, `HistGradientBoostingClassifier(class_weight='balanced')`
- `permutation_importance` grouped into car / driver / context
- Produces `results/classification/{metrics.json, confusion_*.png, importance.csv}`

**Steps:**
- [x] Failing test: no season appears in both train and test folds of `SeasonBlockedCV`
- [x] Implement stage → test PASS, metrics.json keys verified (macro_f1 per model, class balance, n_rows)
- [x] Commit `feat: classification analysis`

### Task 8 — Clustering + teammates ✅ (2026-11-27)

**Files:** Create `pipeline/06_clustering.py`, `docs/methods/clustering.md`

- [x] DBSCAN on `StandardScaler`d profiles, `min_samples=5`, eps k-distance sweep `np.arange(0.5, 4.0, 0.1)` → `results/clustering/eps_sweep.png`, pick knee
- [x] PCA(2) projection → `pca_scatter.png`, labels → `labels.csv`
- [x] Teammate leaderboard (min 8 shared races) sorted by race_battle_win_rate with wilcoxon_p; flag ≥3-constructor beaters → `results/teammates/leaderboard.csv`
- [x] Test: leaderboard has no row with `shared_races<8`; eps sweep file exists
- [x] Commit `feat: clustering and teammate analysis`

### Task 9 — Association rules (two runs) ✅ (2026-11-27)

**Files:** Create `src/f1dm/rules.py`, `pipeline/07_association.py`, `docs/methods/association.md`

**Threshold amendment (2026-11-27, evidence-driven):** original conf ≥ 0.6 is unattainable for positive-outcome rules under the 4-way outcome split (base rates win 0.047 / podium 0.095; best antecedent `grid_p1_3 & team_top` reaches conf 0.356/0.366) — inventory collapsed to 94% majority-class `out_none` rules. Revised: support A 0.05→**0.02**, B 0.1→**0.05** (keeps B = 2×A), confidence 0.6→**0.35**; lift ≥1.2 and top-30-by-lift unchanged. Also: the original `|Run A| > |Run B|` test assumption is false (Run B's pit dimension adds itemsets: 36 > 31 at original thresholds) — replaced with substantive invariants.

- [x] Run A (1996+): items = grid_tier × team_tier × era_band × driver_form quartile → finish_tier; `apriori(min_support=0.02)`, filter lift≥1.2 & confidence≥0.35, top 30 by lift → `rules_run_a.csv`
- [x] Run B (2011+): + pit_bin (≤1/2/≥3 from pit_stops), `min_support=0.05` → `rules_run_b.csv`, labeled descriptive-not-predictive
- [x] Tests: items ⊆ declared vocabulary; supports ∈ [0,1]; both runs non-empty; run A contains win/podium-consequent rules with lift ≥ 3
- [x] Commit `feat: association rules, modern + pit eras`

### Task 10 — Integration ✅ (2026-11-27)

**Files:** Create `pipeline/08_integrate.py`

- [x] Reads all `results/*`, writes `results/integration.md` + `.json`: grouped importance share, top-10 teammate overperformers (p<0.05), strongest car- vs driver-dominated rules
- [x] Test: fails if any upstream `results/` dir missing
- [x] Commit `feat: integration stage`

### Task 11 — Dashboard ✅ (2026-11-27)

**Files:** Create `dashboard/app.py`

- [x] Tabs: Overview (headline from integration.json), Classification (cards + confusion + importance bar split car/driver), Clustering (PCA scatter), Teammates (leaderboard), Association (Run A/B toggle), Data (coverage + quality summary)
- [x] Reads only `results/` and `docs/` — never recomputes
- [x] Test: `streamlit.testing.v1.AppTest.from_file("dashboard/app.py").run()` → no exceptions, 6 tabs
- [x] Commit `feat: streamlit dashboard`

### Task 12 — Report + slides ✅ (2026-11-29)

**Files:** Create `report/report.md`, `slides/`

- [x] Report structure: RQ → data & preprocessing (from data-quality-log) → feature layer & leakage controls → 3 methods → results → integrated discussion → limitations (era effects, teammate samples, points drift, rule descriptiveness) → conclusion
- [x] Methods sections draw from `docs/methods/*.md`; headline = integration statement
- [x] Slides 12–15
- [x] Commit `docs: report and slides`

### Task 13 — Final verification ✅ (2026-11-29)

- [x] `python -m pytest -q` all green
- [x] Fresh rebuild: `rm -rf data/staging data/processed data/features results && python run.py --force` → exit 0
- [x] `docs/architecture.md` + `docs/decisions.md` match final thresholds; `CHANGELOG.md` has v1 entry; no `\N` in outputs (grep)
- [x] Commit `chore: release candidate`
