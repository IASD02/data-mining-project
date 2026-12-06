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
