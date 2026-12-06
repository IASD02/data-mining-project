r"""Leak-safe feature layer v1.

All driver-race features are computed from information available strictly
before the race (groupby + shift semantics). Row grain and definitions are
documented in docs/feature-spec.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from f1dm.leakage import assert_leak_free

STAGING_DIR = Path("data/staging")

FEATURE_COLS: list[str] = [
    "grid",
    "pit_lane_start",
    "grid_tier",
    "qual_pos",
    "qual_q1_s",
    "qual_q2_s",
    "qual_q3_s",
    "constructor_form",
    "constructor_standings_pts_entering",
    "team_tier",
    "driver_form_pct",
    "driver_starts_entering",
    "age_entering",
    "era_band",
    "year",
    "round",
    "circuit_id",
    "circuit_alt",
]

PROFILE_MEASURES = [
    "win_rate",
    "podium_rate",
    "top10_rate",
    "dnf_rate",
    "qual_beat_rate",
    "avg_pos_gain",
    "pos_sd",
]

ERA_BANDS = ["1950-1993", "1994-2010", "2011+"]


def _race_order(df: pd.DataFrame) -> pd.Series:
    return df["year"] * 100 + df["round"]


def _to_seconds(value) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value)
    if ":" not in text:
        return float(text)
    minutes, seconds = text.split(":")
    return float(minutes) * 60 + float(seconds)


def _era_band(year: int) -> str:
    if year <= 1993:
        return "1950-1993"
    if year <= 2010:
        return "1994-2010"
    return "2011+"


def _rolling_prior(s: pd.Series, window: int = 5) -> pd.Series:
    return s.shift(1).rolling(window, min_periods=1).mean()


def _zscore_within_era(s: pd.Series, band: pd.Series) -> pd.Series:
    def z(g: pd.Series) -> pd.Series:
        mu, sd = g.mean(), g.std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            return g * 0.0
        return (g - mu) / sd

    return s.groupby(band, dropna=False).transform(z)
# --------------------------------------------------------------- driver-race


def build_driver_race(master: pd.DataFrame) -> pd.DataFrame:
    df = master.copy()
    df["_race_order"] = _race_order(df)

    raw_grid = df["grid"]
    df["pit_lane_start"] = raw_grid == 0
    df["grid"] = raw_grid.replace(0, np.nan)
    df["grid_tier"] = np.select(
        [raw_grid.between(1, 3), raw_grid.between(4, 10), raw_grid >= 11],
        ["p1_3", "p4_10", "p11p"],
        default="unknown",
    )

    for q in ["q1", "q2", "q3"]:
        df[f"qual_{q}_s"] = df[q].map(_to_seconds)

    # constructor form: mean finishing position per constructor-race,
    # then prior 5 races only (shift -> current race excluded)
    cr = (
        df.groupby(["constructorId", "_race_order"], as_index=False)["positionOrder"]
        .mean()
        .sort_values(["constructorId", "_race_order"])
    )
    cr["constructor_form"] = cr.groupby("constructorId")["positionOrder"].transform(
        _rolling_prior
    )
    df = df.merge(
        cr[["constructorId", "_race_order", "constructor_form"]],
        on=["constructorId", "_race_order"],
        how="left",
        validate="m:1",
    )

    # constructor championship points ENTERING this race
    cs = pd.read_parquet(STAGING_DIR / "constructor_standings.parquet")
    races = pd.read_parquet(STAGING_DIR / "races.parquet")[
        ["raceId", "year", "round"]
    ]
    cs = cs.merge(races, on="raceId", how="left", validate="m:1")
    cs = cs.drop_duplicates(subset=["constructorId", "raceId"])
    cs = cs.sort_values(["constructorId", "year", "round"])
    entering = cs.groupby(["constructorId", "year"])["points"].shift(1)
    cs["constructor_standings_pts_entering"] = entering.fillna(0.0)
    df = df.merge(
        cs[["constructorId", "raceId", "constructor_standings_pts_entering"]],
        on=["constructorId", "raceId"],
        how="left",
        validate="m:1",
    )

    df["team_tier"] = np.select(
        [
            df["constructor_form"].isna(),
            df["constructor_form"] <= 6,
            df["constructor_form"] <= 12,
        ],
        ["unknown", "top", "mid"],
        default="back",
    )

    # driver form: finish percentile within each race, prior 5 races only
    df = df.sort_values(["driverId", "_race_order", "resultId"])
    df["pos_pct"] = df.groupby("_race_order")["positionOrder"].rank(pct=True)
    df["driver_form_pct"] = df.groupby("driverId")["pos_pct"].transform(_rolling_prior)
    df["driver_starts_entering"] = df.groupby("driverId").cumcount()

    race_age = (df["race_date"] - df["driver_dob"]).dt.days / 365.25
    df["age_entering"] = race_age.round(1)
    df["era_band"] = df["year"].map(_era_band)
    df["circuit_alt"] = df["alt"]
    df["circuit_id"] = df["circuitId"]

    df = df.set_index("resultId").reindex(master["resultId"]).reset_index()
    assert_leak_free(FEATURE_COLS)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise AssertionError(f"feature columns missing from table: {missing}")
    return df

