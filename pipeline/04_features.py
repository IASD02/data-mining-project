r"""Stage 04: master -> data/features/v1/*.parquet (leak-safe feature layer)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from f1dm.features import (
    FEATURE_COLS,
    build_career_profiles,
    build_driver_race,
    build_profiles,
    build_teammate_pairs,
)
from f1dm.leakage import assert_leak_free
from f1dm.master import build_master

FEATURES_DIR = Path("data/features/v1")


def run() -> None:
    master = build_master()
    assert_leak_free(FEATURE_COLS)

    driver_race = build_driver_race(master)
    profiles = build_profiles(master, scope="season")
    career = build_career_profiles(master)
    teammates = build_teammate_pairs(master, min_shared=8)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    driver_race.to_parquet(FEATURES_DIR / "driver_race.parquet", index=False)
    profiles.to_parquet(FEATURES_DIR / "driver_profiles.parquet", index=False)
    career.to_parquet(FEATURES_DIR / "driver_profiles_career.parquet", index=False)
    teammates.to_parquet(FEATURES_DIR / "teammate_pairs.parquet", index=False)

    print(
        f"driver_race={len(driver_race):,} rows ({len(FEATURE_COLS)} features) | "
        f"profiles={len(profiles):,} season rows + {len(career):,} career rows | "
        f"teammate_pairs={len(teammates):,} -> {FEATURES_DIR}"
    )


if __name__ == "__main__":
    run()
