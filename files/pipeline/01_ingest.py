r"""Stage 01: raw CSVs -> data/staging/*.parquet (backslash-N -> NaN, schema-checked)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1dm.io import load_raw
from f1dm.schema import INGEST_FILES

STAGING_DIR = Path("data/staging")


def run() -> None:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for name in sorted(INGEST_FILES):
        df = load_raw(name)
        out = STAGING_DIR / f"{name}.parquet"
        df.to_parquet(out, index=False)
        print(f"{name:24s} rows={len(df):8d} cols={len(df.columns):3d} -> {out}")


if __name__ == "__main__":
    run()
