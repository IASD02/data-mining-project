r"""Association-rule mining (Apriori) over discretized driver-race transactions.

Each transaction = one driver-race encoded as one item per dimension:
grid tier, team tier, era band, rolling driver-form quartile, optional pit
stop bin (2011+ runs only), plus exactly one outcome item (finish tier).

Caveat carried into docs: rules are *descriptive*, not causal — run B pit
bins are concurrent with the race outcome.
"""
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

GRID_ITEMS = {"grid_p1_3", "grid_p4_10", "grid_p11p", "grid_unknown"}
TEAM_ITEMS = {"team_top", "team_mid", "team_back", "team_unknown"}
ERA_ITEMS = {"era_1950_1993", "era_1994_2010", "era_2011plus", "era_unknown"}
FORM_ITEMS = {"form_q1", "form_q2", "form_q3", "form_q4"}
PIT_ITEMS = {"pit_le1", "pit_2", "pit_3plus"}
OUTCOME_ITEMS = {"out_win", "out_podium", "out_top10", "out_none"}
ITEM_VOCABULARY = (
    GRID_ITEMS | TEAM_ITEMS | ERA_ITEMS | FORM_ITEMS | PIT_ITEMS | OUTCOME_ITEMS
)

FORM_ITEMS_SORTED = sorted(FORM_ITEMS)  # form_q1..form_q4 (q1 = best form)

GRID_MAP = {"p1_3": "grid_p1_3", "p4_10": "grid_p4_10", "p11p": "grid_p11p"}
TEAM_MAP = {"top": "team_top", "mid": "team_mid", "back": "team_back"}
ERA_MAP = {
    "1950-1993": "era_1950_1993",
    "1994-2010": "era_1994_2010",
    "2011+": "era_2011plus",
}
OUT_MAP = {"win": "out_win", "podium": "out_podium", "top10": "out_top10",
           "none": "out_none"}

_EMPTY_COLUMNS = ["antecedents", "consequents", "support", "confidence", "lift"]
_PIT_CACHE: pd.Series | None = None


def _pit_counts() -> pd.Series:
    """Stop count per (raceId, driverId) — drivers absent never pitted (0)."""
    global _PIT_CACHE
    if _PIT_CACHE is None:
        ps = pd.read_parquet(Path("data/staging/pit_stops.parquet"))
        _PIT_CACHE = ps.groupby(["raceId", "driverId"]).size()
    return _PIT_CACHE


def _pit_item(n: int) -> str:
    if n <= 1:
        return "pit_le1"
    if n == 2:
        return "pit_2"
    return "pit_3plus"


def build_transactions(rows: pd.DataFrame, include_pit: bool = False) -> pd.DataFrame:
    """One-hot boolean frame: one item per dimension per driver-race.

    driver_form_pct is quartile-binned (form_q1 = best recent form, lowest
    finishing-position percentile); null form (debut-era rows) simply yields
    no form item rather than an imputed one.
    """
    tx = pd.DataFrame(index=rows.index)

    tx["grid"] = rows["grid_tier"].map(GRID_MAP).fillna("grid_unknown")
    tx["team"] = rows["team_tier"].map(TEAM_MAP).fillna("team_unknown")
    tx["era"] = rows["era_band"].map(ERA_MAP).fillna("era_unknown")
    tx["out"] = rows["finish_tier"].map(OUT_MAP)
    if tx["out"].isna().any():
        raise ValueError("finish_tier produced unmapped outcome items")

    form = rows["driver_form_pct"]
    form_item = pd.Series(pd.NA, index=rows.index, dtype="object")
    valid = form.notna()
    if valid.any():
        ranks = form[valid].rank(method="first")
        bins = pd.qcut(ranks, 4, labels=list(FORM_ITEMS_SORTED))
        form_item.loc[valid] = bins.astype(str)
    tx["form"] = form_item

    if include_pit:
        counts = _pit_counts()
        key = pd.MultiIndex.from_frame(rows[["raceId", "driverId"]])
        stops = counts.reindex(key).fillna(0).astype(int)
        tx["pit"] = [_pit_item(n) for n in stops]

    # one item per non-null dimension → boolean columns over the vocabulary
    present = {v for col in tx.columns for v in tx[col].dropna().unique()}
    unknown = present - ITEM_VOCABULARY
    if unknown:
        raise ValueError(f"items outside declared vocabulary: {sorted(unknown)}")

    onehot = pd.DataFrame(False, index=rows.index,
                          columns=sorted(ITEM_VOCABULARY))
    for dim_col in tx.columns:
        sub = tx.loc[tx[dim_col].notna(), dim_col]
        for item in sub.unique():
            onehot.loc[sub.index[sub == item], item] = True
    return onehot


def mine_rules(
    tx: pd.DataFrame,
    min_support: float,
    min_conf: float = 0.35,
    min_lift: float = 1.2,
) -> pd.DataFrame:
    """Apriori + filter: single outcome consequent, lift >= min_lift,
    confidence >= min_conf.

    min_conf defaults to the revised 0.35 (2026-11-27): with the 4-way
    outcome split, base rates are win 0.047 / podium 0.095, so even the
    strongest antecedent (grid_p1_3 & team_top) reaches only conf 0.37 for a
    win — the original 0.6 floor made positive-outcome rules mathematically
    unattainable and the inventory collapsed to majority-class rules.
    """
    freq = apriori(tx, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame(columns=_EMPTY_COLUMNS)

    rules = association_rules(
    freq,
    metric="lift",
    min_threshold=1.0,
    return_metrics=["support", "confidence", "lift"]

)
    keep = (
        (rules["lift"] >= min_lift)
        & (rules["confidence"] >= min_conf)
        & (rules["consequents"].map(len) == 1)
        & (rules["consequents"].map(lambda s: s <= OUTCOME_ITEMS))
        & (rules["antecedents"].map(len) >= 1)
        & (rules["antecedents"].map(lambda s: not (s & OUTCOME_ITEMS)))
    )
    out = rules.loc[keep].copy()
    return out.sort_values("lift", ascending=False).reset_index(drop=True)
