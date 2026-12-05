# F1 Driver vs Car — Data Mining Project

**Research question:** How much of Formula 1 success comes from the driver, and how much from the car?

Three independent data-mining analyses (classification, clustering, association rules) are run over a shared, leak-safe feature layer, then integrated into one conclusion, a Streamlit dashboard, and a written report.

## Quickstart

```bash
# 1. create/refresh environment (uv + existing .venv)
uv pip install --python .venv/bin/python -r requirements.txt

# 2. rebuild everything from raw CSVs (archive/ must be present)
.venv/bin/python run.py --force

# 3. run tests
.venv/bin/python -m pytest -q

# 4. dashboard
.venv/bin/streamlit run dashboard/app.py
```

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and the raw Ergast/Kaggle CSVs in `archive/`.

## Repository map

```
archive/              raw CSVs (read-only, git-ignored)
pipeline/             01_ingest … 08_integrate (stage runners)
src/f1dm/             testable package: io, master, features, leakage, eval, rules
notebooks/            00_eda.ipynb (exploratory only; never authoritative)
dashboard/            Streamlit app (reads results/ only)
tests/                pytest suite incl. leakage guard
docs/                 architecture, data dictionary, quality log, feature spec, decisions, methods/
report/               written report
slides/               presentation
data/staging/         intermediate parquet (git-ignored)
data/processed/       master tables (committed)
data/features/        versioned feature tables v1/ (committed)
results/              analysis outputs consumed by the dashboard (committed)
```

## Pipeline

```
archive/*.csv → 01 ingest → 02 quality → 03 master → 04 features
    → 05 classification | 06 clustering | 07 association
    → 08 integrate → dashboard / report / slides
```

## Documentation

| Doc | Contents |
|---|---|
| `docs/architecture.md` | data-flow diagram, stage contracts |
| `docs/data-dictionary.md` | every column: type, source, missing % |
| `docs/data-quality-log.md` | issues found → decisions taken (report preprocessing section) |
| `docs/feature-spec.md` | feature definitions + pre-race whitelist |
| `docs/decisions.md` | era cutoffs, thresholds, rationale (ADRs) |
| `docs/methods/` | one note per analysis |
