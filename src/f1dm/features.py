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
