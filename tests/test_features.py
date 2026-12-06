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
