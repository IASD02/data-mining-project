# Architecture

**F1 Driver vs Car** — a reproducible data-mining pipeline over 14 Ergast CSVs (1950–2024) answering *how much of F1 success comes from the driver vs the car* via classification, clustering/teammates, and association rules, fused into one integrated statement.

## Data flow

```
archive/*.csv  (read-only, git-ignored)
    │  01 ingest (schema-locked, \N → NaN)
    ▼
data/staging/*.parquet            14 tables
    │  02 quality (facts + coverage + quality log)
    │  03 master  (dedupe 26,668, status → cause, finish tiers)
    │  04 features (18 leak-safe pre-race features, profiles, pairs)
    ▼
data/features/v1/*.parquet        driver_race · profiles · teammate_pairs
    │
    ├─ 05 classification ──► results/classification/   (metrics, importance, confusion)
    ├─ 06 clustering     ──► results/clustering/ + results/teammates/
    ├─ 07 association    ──► results/association/
    ▼
08 integrate  ──► results/integration.{md,json}   ← single headline statement
    │
    ├─ dashboard/app.py     6 tabs (reads results/ + docs/ only)
    ├─ report/report.md     RQ → methods → results → discussion → conclusion
    └─ slides/              slides.md → slides.pptx (pandoc)
```

`python run.py --force` wipes `data/staging`, `data/processed`, `data/features`, `results` and reruns stages 01→08 as subprocesses in order, failing fast on any non-zero exit.

## Layout

| Path | Role |
|---|---|
| `archive/` | raw Ergast CSVs — read-only source of truth |
| `pipeline/01…08_*.py` | numbered stages; thin, each calls `src/f1dm/` |
| `src/f1dm/` | testable library: `io` `schema` `statusmap` `master` `features` `leakage` `eval` `clustering` `rules` |
| `tests/` | 82 tests — ingest schema, row counts, leakage, CV disjointness, teammate threshold, rule vocabulary, dashboard smoke, deliverable structure |
| `data/` | derived parquet (git-ignored except `features/v1/`) |
| `results/` | analysis artifacts (committed; dashboard input) |
| `docs/` | spec, plan, quality log, coverage, feature spec, methods notes, this file |
| `dashboard/` `report/` `slides/` | presentation layer — never recomputes |
| `run.py` | end-to-end rebuild |

## Pipeline stages

| # | Stage | Reads | Writes |
|---|---|---|---|
| 01 | ingest | `archive/*.csv` | `data/staging/*.parquet` (schema-locked) |
| 02 | quality | staging | `data/processed/` + `docs/data-coverage.md`, `docs/data-quality-log.md` |
| 03 | master | staging | `results`-free master tables → `data/features` precursors: master parquets (26,668 rows) |
| 04 | features | staging + master | `data/features/v1/` (driver_race 18 features, profiles, teammate_pairs) |
| 05 | classification | `driver_race` (1996+) | `results/classification/` |
| 06 | clustering | profiles + pairs | `results/clustering/`, `results/teammates/` |
| 07 | association | `driver_race` + pit_stops | `results/association/` |
| 08 | integrate | all `results/*` | `results/integration.{md,json}` |

Every analysis stage calls `assert_leak_free()` on its feature set before fitting.

## Leakage policy (enforced, not advisory)

- **Label/metric only** (never a feature): `points`, `position`, `positionOrder`, `status`, lap/pit/race-result columns, battle outcomes.
- **Feature whitelist**: `ALLOWED_FEATURES` in `src/f1dm/leakage.py`; a unit test proves the guard rejects banned columns (`points`, etc.).
- **Temporal integrity**: all form/strength features are `shift(1)`-prior (a driver's first race never inherits backfilled form — tested).
- **Exception**: pit-stop bins appear only in association Run B, explicitly labeled descriptive-not-predictive (concurrent with the outcome).

## Validation design

- **Season-blocked CV** (`SeasonBlockedCV`): expanding window, test seasons spread over 1996–2024, 1-season gap; unit test proves no season appears on both sides. No random row splits (they leak serially-correlated form).
- **DBSCAN eps** by k-distance knee with the full sweep plotted for audit.
- **Teammate pairings** ≥ 8 shared races, re-enforced at every aggregation boundary.
- **Association**: declared item vocabulary, enforced by tests; thresholds documented in `docs/methods/association.md`.

## Reproducibility

- Environment: Python 3.12 venv managed by `uv` (`requirements.txt` fully pinned).
- Seeds: `RANDOM_STATE` fixed in classification models and permutation importance; clustering/rule mining deterministic.
- Regenerate everything: `python run.py --force` → then `python -m pytest -q` (all green) and `streamlit run dashboard/app.py`.
