from pathlib import Path

import pandas as pd

from f1dm.schema import DTYPES, INGEST_FILES

RAW_DIR = Path("archive")
NA_REPRESENTATIONS = ["\\N"]


def load_raw(name: str, raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    if name not in INGEST_FILES:
        raise KeyError(f"unknown table {name!r}; expected one of {sorted(INGEST_FILES)}")
    path = Path(raw_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        na_values=NA_REPRESENTATIONS,
        keep_default_na=True,
        low_memory=False,
    )

    expected = INGEST_FILES[name]
    if list(df.columns) != expected:
        raise ValueError(
            f"schema drift in {path.name}: expected {expected}, got {list(df.columns)}"
        )

    for col, dtype in DTYPES.get(name, {}).items():
        df[col] = df[col].astype(dtype)
    return df
