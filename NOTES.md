# Share 01 — Foundation, environment and data layer

**Apply FIRST.** Everyone else depends on this share.

## What you own
- Project scaffold: `README.md`, `requirements.txt`, `pytest.ini`, adjusted `.gitignore`
- Planning docs: `docs/superpowers/specs/…`, `docs/superpowers/plans/…`
- Library core: `src/f1dm/{__init__,schema,io,statusmap,master}.py`
- Pipeline: `pipeline/01_ingest.py`, `pipeline/02_quality.py`, `pipeline/03_master.py`
- Tests: `tests/test_ingest.py`, `tests/test_master.py`
- Docs: `docs/data-coverage.md`, `docs/data-quality-log.md`
- Data: `data/processed/*.parquet`, `archive/*.csv` (raw), `data/staging/*.parquet` (staged)

## How to apply
```bash
cd <your-clone>
git pull --rebase                      # always pull first
cp -a <this-part>/files/. .            # '.': also copies .gitignore
git add -A
git commit -F <this-part>/COMMIT_MESSAGE.txt
git push
```

## Verify before pushing
```bash
python -m pytest -q                    # suite must be green at every share
```

## Note
This share is the largest because it carries the raw/staged data (~27 MB) that
makes the whole project reproducible after cloning. The `.gitignore` here no
longer ignores `archive/` or `data/staging/` — on purpose.
