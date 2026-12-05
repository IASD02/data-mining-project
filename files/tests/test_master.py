import pandas as pd
import pytest

from f1dm.master import build_master
from f1dm.statusmap import DFN_CAUSE_MAP, FINISHER_STATUSES, classify_status, is_finisher


@pytest.fixture(scope="module")
def master():
    return build_master()


def test_row_count_is_preserved(master):
    # 26,759 raw result rows minus 91 extra rows from 85 duplicated
    # (raceId, driverId) groups (see data-quality-log issue 11)
    assert len(master) == 26668


def test_no_duplicate_driver_race(master):
    dup = master.duplicated(subset=["raceId", "driverId"], keep=False)
    assert not dup.any(), f"{int(dup.sum())} duplicate driver-race rows"


def test_no_orphan_foreign_keys(master):
    assert master["year"].notna().all(), "results joined to missing races"
    assert master["driverRef"].notna().all(), "results joined to missing drivers"
    assert master["constructorRef"].notna().all()
    assert master["status"].notna().all(), "statusId without status label"
    assert master["circuitRef"].notna().all()


def test_every_status_has_exactly_one_bucket():
    raw = pd.read_csv("archive/status.csv", na_values=["\\N"])
    statuses = set(raw["status"].astype(str))
    buckets = {"mechanical", "crash", "other"}
    for s in statuses:
        if is_finisher(s):
            continue
        cause = classify_status(s)
        assert cause in buckets, f"status {s!r} not mapped (got {cause!r})"
    all_mapped = set(DFN_CAUSE_MAP["mechanical"]) | set(DFN_CAUSE_MAP["crash"]) | set(
        DFN_CAUSE_MAP["other"]
    )
    non_finishers = {
        s for s in statuses if s != "Finished" and not s.startswith("+")
    }
    assert all_mapped == non_finishers, (
        f"unmapped: {non_finishers - all_mapped}; phantom: {all_mapped - non_finishers}"
    )


def test_dnf_flag_matches_status_definition(master):
    expected = ~master["status"].map(is_finisher)
    assert (master["is_dnf"] == expected).all()


def test_dnf_cause_only_present_on_dnf_rows(master):
    assert master.loc[~master["is_dnf"], "dnf_cause"].isna().all()
    assert master.loc[master["is_dnf"], "dnf_cause"].notna().all()


def test_lapped_finishers_are_not_dnfs(master):
    lapped = master[master["status"].str.startswith("+")]
    assert len(lapped) > 7000
    assert not lapped["is_dnf"].any()


def test_finish_tier_is_complete_and_valid(master):
    assert master["finish_tier"].notna().all()
    assert set(master["finish_tier"]) <= {"win", "podium", "top10", "none"}
    fin = master[~master["is_dnf"]]
    assert (fin.loc[fin["positionOrder"] == 1, "finish_tier"] == "win").all()
    assert (
        fin.loc[fin["positionOrder"].between(2, 3), "finish_tier"] == "podium"
    ).all()
    assert (
        fin.loc[fin["positionOrder"].between(4, 10), "finish_tier"] == "top10"
    ).all()
    assert (master.loc[master["is_dnf"], "finish_tier"] == "none").all()


def test_qualifying_is_a_left_join(master):
    assert len(master) == 26668
    full_era = master[master["year"] >= 2003]
    assert full_era["qual_pos"].notna().mean() > 0.95, "qualifying missing 2003+"
    pre_1994 = master[master["year"] < 1994]
    assert pre_1994["qual_pos"].isna().all(), "qualifying claimed pre-1994"
    sparse = master[master["year"].between(1996, 2002)]
    assert 0 < sparse["qual_pos"].notna().mean() < 0.9, (
        "qualifying 1996-2002 is partial; expected sparse coverage"
    )


def test_modern_view_exists(master):
    modern = master[master["year"] >= 1996]
    assert len(modern) > 10000
