import numpy as np
import pandas as pd
import pytest

from f1dm.features import (
    FEATURE_COLS,
    build_career_profiles,
    build_driver_race,
    build_profiles,
    build_teammate_pairs,
)
from f1dm.master import build_master


@pytest.fixture(scope="module")
def master():
    return build_master()


@pytest.fixture(scope="module")
def driver_race(master):
    return build_driver_race(master)


def test_feature_table_row_count(driver_race, master):
    assert len(driver_race) == len(master) == 26668


def test_driver_form_has_no_backfill(driver_race):
    first = (
        driver_race.sort_values(["year", "round"])
        .groupby("driverId", sort=False)
        .head(1)
    )
    assert first["driver_form_pct"].isna().all(), "form backfilled into debut races"
    assert (first["driver_starts_entering"] == 0).all()
    assert first["constructor_form"].isna().sum() > 0, "constructor debut also NaN"


def test_constructor_form_uses_only_prior_races(driver_race, master):
    cr = (
        master.groupby(["constructorId", "year", "round"])["positionOrder"]
        .mean()
        .reset_index()
        .sort_values(["constructorId", "year", "round"])
    )
    checked = 0
    for cid, grp in cr.groupby("constructorId", sort=False):
        if len(grp) < 7:
            continue
        idx = grp.index[3]
        row = grp.loc[idx]
        year, rnd = row["year"], row["round"]
        prior = grp.loc[grp.index < idx, "positionOrder"].tail(5)
        expected = prior.mean()
        got = driver_race.loc[
            (driver_race["constructorId"] == cid)
            & (driver_race["year"] == year)
            & (driver_race["round"] == rnd),
            "constructor_form",
        ].iloc[0]
        assert np.isclose(got, expected), f"({cid},{year},{round}) {got} != {expected}"
        checked += 1
        if checked >= 25:
            break
    assert checked >= 20


def test_qualifying_time_parsed_to_seconds(driver_race):
    sub = driver_race[driver_race["qual_q1_s"].notna()]
    assert len(sub) > 9000
    assert sub["qual_q1_s"].between(15, 1100).all()
    sample = sub.iloc[0]
    assert pd.notna(sample["q1"])
    mins = int(str(sample["q1"]).split(":")[0])
    assert sample["qual_q1_s"] == pytest.approx(
        mins * 60 + float(str(sample["q1"]).split(":")[1])
    )


def test_era_band_and_context_columns(driver_race):
    assert set(driver_race["era_band"]) == {"1950-1993", "1994-2010", "2011+"}
    assert driver_race["year"].between(1950, 2024).all()


def test_grid_zero_becomes_nan_with_flag(driver_race):
    zero = pd.read_parquet("data/staging/results.parquet")
    zero = zero[zero["grid"] == 0]
    assert len(zero) > 1600
    merged = driver_race.merge(
        zero[["resultId"]], on="resultId", how="inner"
    )
    assert merged["grid"].isna().all()
    assert merged["pit_lane_start"].all()
    assert not driver_race.loc[driver_race["grid"].notna(), "pit_lane_start"].any()


# ---- profiles ----


def test_profiles_rates_are_consistent(master):
    profiles = build_profiles(master)
    assert set(profiles.columns) >= {
        "driverId", "year", "era_band", "n_races",
        "win_rate", "podium_rate", "top10_rate", "dnf_rate",
        "qual_beat_rate", "avg_pos_gain", "pos_sd",
        "z_win", "z_dnf",
    }
    for col in ["win_rate", "podium_rate", "top10_rate", "dnf_rate"]:
        assert profiles[col].between(0, 1).all()
    assert (profiles["n_races"] >= 1).all()

    sample = profiles.sample(40, random_state=0)
    for _, row in sample.iterrows():
        races = master[
            (master["driverId"] == row["driverId"]) & (master["year"] == row["year"])
        ]
        assert row["n_races"] == len(races)
        assert row["win_rate"] == pytest.approx((races["finish_tier"] == "win").mean())
        assert row["dnf_rate"] == pytest.approx(races["is_dnf"].mean())


def test_profiles_are_era_normalized(master):
    profiles = build_profiles(master)
    for band, grp in profiles.groupby("era_band"):
        assert grp["z_win"].mean() == pytest.approx(0.0, abs=1e-9)
        assert grp["z_win"].std(ddof=0) == pytest.approx(1.0, abs=1e-9)


def test_career_profiles(master):
    career = build_career_profiles(master)
    assert (career["n_races"] >= 1).all()
    assert career.duplicated(subset=["driverId"]).sum() == 0
    assert career["era_band"].notna().all()


# ---- teammate pairs ----


def test_teammate_pairs_respect_minimum(master):
    pairs = build_teammate_pairs(master, min_shared=8)
    assert len(pairs) > 100, "expected many qualifying teammate pairings"
    assert (pairs["shared_races"] >= 8).all()
    assert pairs["race_battle_win_rate"].between(0, 1).all()
    assert pairs["quali_win_rate"].between(0, 1).all()
    assert pairs["points_pct_diff"].between(-1, 1).all()
    p = pairs["wilcoxon_p"].dropna()
    assert ((p >= 0) & (p <= 1)).all()


def test_teammate_threshold_actively_filters(master):
    len8 = len(build_teammate_pairs(master, min_shared=8))
    len20 = len(build_teammate_pairs(master, min_shared=20))
    assert len20 < len8


def test_teammate_pairs_have_real_gap(master):
    pairs = build_teammate_pairs(master, min_shared=8)
    assert pairs["shared_races"].max() >= 15
