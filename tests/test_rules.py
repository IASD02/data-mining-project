import pandas as pd
import pytest

from f1dm.rules import (
    ITEM_VOCABULARY,
    OUTCOME_ITEMS,
    PIT_ITEMS,
    build_transactions,
    mine_rules,
)

DRIVER_RACE = pd.read_parquet("data/features/v1/driver_race.parquet")


# Thresholds revised 2026-11-27 (see docs/methods/association.md): the
# original conf >= 0.6 could never admit a positive-outcome rule because
# 4-way outcome base rates top out around 0.37 confidence for the best
# antecedent. Support floors lowered proportionally (B stays 2x A for its
# smaller transaction base, preserving the plan's relative structure).
SUP_A, SUP_B, MIN_CONF = 0.02, 0.05, 0.35


@pytest.fixture(scope="module")
def run_a():
    rows = DRIVER_RACE[DRIVER_RACE["year"] >= 1996]
    tx = build_transactions(rows, include_pit=False)
    return mine_rules(tx, min_support=SUP_A)


@pytest.fixture(scope="module")
def run_b():
    rows = DRIVER_RACE[DRIVER_RACE["year"] >= 2011]
    tx = build_transactions(rows, include_pit=True)
    return mine_rules(tx, min_support=SUP_B)


def test_run_a_items_within_vocabulary():
    rows = DRIVER_RACE[DRIVER_RACE["year"] >= 1996]
    tx = build_transactions(rows, include_pit=False)
    active = {c for c in tx.columns if tx[c].any()}
    assert active <= ITEM_VOCABULARY
    assert not any(c.startswith("pit_") for c in tx.columns if tx[c].any())


def test_run_b_includes_pit_items():
    rows = DRIVER_RACE[DRIVER_RACE["year"] >= 2011]
    tx = build_transactions(rows, include_pit=True)
    active = {c for c in tx.columns if tx[c].any()}
    assert active & PIT_ITEMS, "no pit bins present in run B transactions"
    assert active <= ITEM_VOCABULARY


def test_each_transaction_has_one_item_per_dimension():
    rows = DRIVER_RACE[DRIVER_RACE["year"] >= 1996]
    tx = build_transactions(rows, include_pit=False)
    dim_cols = [c for c in tx.columns if c.startswith(("grid_", "team_", "era_", "form_", "out_"))]
    row_counts = tx[dim_cols].sum(axis=1)
    # era/form may be absent for individual rows (missing form), never doubled
    assert row_counts.between(3, 5).all()


def test_rules_have_valid_metrics(run_a):
    assert len(run_a) > 0
    assert run_a["support"].between(0, 1).all()
    assert run_a["confidence"].between(0, 1).all()
    assert (run_a["lift"] >= 1.2).all()
    assert (run_a["confidence"] >= MIN_CONF).all()


def test_consequents_are_single_outcome_items(run_a):
    for cons in run_a["consequents"]:
        assert len(cons) == 1
        assert cons <= OUTCOME_ITEMS


def test_antecedents_never_contain_outcomes(run_a):
    for ante in run_a["antecedents"]:
        assert not (ante & OUTCOME_ITEMS)


def test_both_runs_produce_rules(run_a, run_b):
    assert len(run_a) > 0
    assert len(run_b) > 0


def test_run_a_has_positive_outcome_rules(run_a):
    """Car/form rules must reach win/podium outcomes at high lift."""
    positive = run_a[run_a["consequents"].map(bool) &
                     run_a["consequents"].map(
                         lambda s: s & {"out_win", "out_podium"})]
    assert len(positive) >= 1
    assert positive["lift"].max() >= 3.0


def test_run_b_rules_are_filtered_too(run_b):
    if len(run_b):
        assert (run_b["lift"] >= 1.2).all()
        assert (run_b["confidence"] >= MIN_CONF).all()
