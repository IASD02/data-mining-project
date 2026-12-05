import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from f1dm.io import load_raw
from f1dm.schema import INGEST_FILES

RAW_DIR = Path("archive")
STAGING_DIR = Path("data/staging")


@pytest.mark.parametrize("name", sorted(INGEST_FILES))
def test_schema_matches_raw_file_header(name):
    with open(RAW_DIR / f"{name}.csv", newline="") as fh:
        header = next(csv.reader(fh))
    assert header == INGEST_FILES[name], f"schema drift for {name}.csv"


def test_all_raw_files_are_covered_by_schema():
    raw_names = {p.stem for p in RAW_DIR.glob("*.csv")}
    assert raw_names == set(INGEST_FILES), (
        f"schema missing: {raw_names - set(INGEST_FILES)}; "
        f"schema extra: {set(INGEST_FILES) - raw_names}"
    )


@pytest.mark.parametrize("name", ["results", "races"])
def test_load_raw_converts_n_marker_to_nan(name):
    df = load_raw(name)
    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        assert not df[col].fillna("").str.contains(r"\\N").any(), (
            f"{name}.{col} still contains literal \\N"
        )


def test_results_numeric_dtypes():
    df = load_raw("results")
    assert pd.api.types.is_float_dtype(df["position"])
    assert pd.api.types.is_float_dtype(df["milliseconds"])
    assert pd.api.types.is_integer_dtype(df["grid"])
    assert pd.api.types.is_integer_dtype(df["statusId"])


def test_races_year_is_integer():
    df = load_raw("races")
    assert pd.api.types.is_integer_dtype(df["year"])
    assert df["year"].min() == 1950 and df["year"].max() == 2024


def test_stage_writes_staging_parquet():
    subprocess.run(
        [sys.executable, "pipeline/01_ingest.py"],
        check=True,
        capture_output=True,
        text=True,
    )
    expected = {f"{name}.parquet" for name in INGEST_FILES}
    produced = {p.name for p in STAGING_DIR.glob("*.parquet")}
    assert expected == produced, f"missing: {expected - produced}"

    staged = pd.read_parquet(STAGING_DIR / "results.parquet")
    assert len(staged) == 26759
    assert pd.api.types.is_float_dtype(staged["position"])
