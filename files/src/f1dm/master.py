r"""Build the master driver-race table from staged data.

One row per driver per race (1950-2024), with DNF flag, DNF cause,
finish tier, and a left-joined qualifying block.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from f1dm.statusmap import classify_status, is_finisher

STAGING_DIR = Path("data/staging")
PROCESSED_DIR = Path("data/processed")

RACE_COLS = [
    "raceId", "year", "round", "circuitId", "name", "date", "time",
]
DRIVER_COLS = [
    "driverId", "driverRef", "number", "code", "forename", "surname", "dob",
    "nationality",
]
CONSTRUCTOR_COLS = [
    "constructorId", "constructorRef", "name", "nationality",
]
CIRCUIT_COLS = [
    "circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt",
]
QUAL_COLS = ["qualifyId", "raceId", "driverId", "number", "position", "q1", "q2", "q3"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(STAGING_DIR / f"{name}.parquet")


def build_master() -> pd.DataFrame:
    results = _read("results")

    races = _read("races")[RACE_COLS].rename(
        columns={"name": "race_name", "date": "race_date", "time": "race_time"}
    )
    drivers = _read("drivers")[DRIVER_COLS].rename(
        columns={
            "number": "driver_number",
            "nationality": "driver_nationality",
            "dob": "driver_dob",
        }
    )
    constructors = _read("constructors")[CONSTRUCTOR_COLS].rename(
        columns={"name": "constructor_name", "nationality": "constructor_nationality"}
    )
    circuits = _read("circuits")[CIRCUIT_COLS].rename(
        columns={"name": "circuit_name", "location": "circuit_location"}
    )
    status = _read("status")
    qual = _read("qualifying")[QUAL_COLS].rename(
        columns={"number": "qual_number", "position": "qual_pos"}
    )

    df = results.merge(races, on="raceId", validate="m:1")
    df = df.merge(drivers, on="driverId", validate="m:1")
    df = df.merge(constructors, on="constructorId", validate="m:1")
    df = df.merge(circuits, on="circuitId", validate="m:1")
    df = df.merge(status, on="statusId", validate="m:1")

    # Ergast carries 85 (raceId, driverId) groups with multiple entries
    # (chassis changes in historic races, DNQ + DNPQ double listings).
    # Contract: one row per driver per race -> keep the best classified entry.
    df = (
        df.sort_values(["raceId", "driverId", "positionOrder", "resultId"])
        .drop_duplicates(subset=["raceId", "driverId"], keep="first")
        .sort_values("resultId")
        .reset_index(drop=True)
    )

    df = df.merge(
        qual,
        on=["raceId", "driverId"],
        how="left",
        validate="m:1",
    )

    df["driver_dob"] = pd.to_datetime(df["driver_dob"], errors="coerce")
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")

    df["is_dnf"] = ~df["status"].map(is_finisher)
    df["dnf_cause"] = df["status"].map(classify_status).astype("string")
    df["finish_tier"] = np.select(
        [
            df["positionOrder"] == 1,
            df["positionOrder"].between(2, 3),
            df["positionOrder"].between(4, 10),
        ],
        ["win", "podium", "top10"],
        default="none",
    )
    df.loc[df["is_dnf"], "finish_tier"] = "none"
    return df


def save() -> tuple[pd.DataFrame, pd.DataFrame]:
    master = build_master()
    modern = master[master["year"] >= 1996].reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    master.to_parquet(PROCESSED_DIR / "master_driver_race.parquet", index=False)
    modern.to_parquet(PROCESSED_DIR / "master_modern.parquet", index=False)
    return master, modern
