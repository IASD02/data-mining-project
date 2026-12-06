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


# ----------------------------------------------------------------- profiles


def build_profiles(master: pd.DataFrame, scope: str = "season") -> pd.DataFrame:
    if scope not in {"season", "career"}:
        raise ValueError("scope must be 'season' or 'career'")
    df = master.copy()
    df["_race_order"] = _race_order(df)
    keys = ["driverId", "year"] if scope == "season" else ["driverId"]

    base = df.groupby(keys, as_index=False).agg(
        n_races=("resultId", "count"),
        win_rate=("finish_tier", lambda s: (s == "win").mean()),
        podium_rate=("finish_tier", lambda s: (s == "podium").mean()),
        top10_rate=("finish_tier", lambda s: (s == "top10").mean()),
        dnf_rate=("is_dnf", "mean"),
    )

    qual_ok = df[df["qual_pos"].notna()].copy()
    qual_ok["beat"] = (qual_ok["positionOrder"] < qual_ok["qual_pos"]).astype(float)
    qual_rate = qual_ok.groupby(keys, as_index=False).agg(
        qual_beat_rate=("beat", "mean")
    )
    base = base.merge(qual_rate, on=keys, how="left")

    fin = df[(~df["is_dnf"]) & (df["grid"] > 0)].copy()
    fin["gain"] = fin["grid"] - fin["positionOrder"]
    gain = fin.groupby(keys, as_index=False).agg(avg_pos_gain=("gain", "mean"))
    base = base.merge(gain, on=keys, how="left")

    classified = df[~df["is_dnf"]]
    sd = classified.groupby(keys, as_index=False).agg(
        pos_sd=("positionOrder", "std")
    )
    base = base.merge(sd, on=keys, how="left")

    base["starts"] = base["n_races"]
    if scope == "season":
        base["era_band"] = base["year"].map(_era_band)
    else:
        debut = df.groupby("driverId")["year"].min().rename("debut_year")
        base = base.merge(debut, on="driverId", how="left")
        base["era_band"] = base["debut_year"].map(_era_band)
        base = base.drop(columns=["debut_year"])

    Z_NAMES = {
        "win_rate": "z_win",
        "podium_rate": "z_podium",
        "top10_rate": "z_top10",
        "dnf_rate": "z_dnf",
        "qual_beat_rate": "z_qual_beat",
        "avg_pos_gain": "z_pos_gain",
        "pos_sd": "z_pos_sd",
    }
    for measure, z_name in Z_NAMES.items():
        base[z_name] = _zscore_within_era(base[measure], base["era_band"])
    return base


def build_career_profiles(master: pd.DataFrame) -> pd.DataFrame:
    return build_profiles(master, scope="career")


# ----------------------------------------------------------- teammate pairs


def build_teammate_pairs(
    master: pd.DataFrame, min_shared: int = 8, min_classified: int = 5
) -> pd.DataFrame:
    df = master.sort_values(["year", "round", "positionOrder"])
    rows = []
    for (year, cid), grp in df.groupby(["year", "constructorId"]):
        drivers = grp["driverId"].unique()
        if len(drivers) < 2:
            continue
        by_driver = {d: set(g["raceId"]) for d, g in grp.groupby("driverId")}
        for drv in drivers:
            shared_candidates = [
                (len(by_driver[drv] & by_driver[other]), other)
                for other in drivers
                if other != drv
            ]
            n_shared, partner = max(shared_candidates, key=lambda t: (-t[0], t[1]))
            shared = sorted(by_driver[drv] & by_driver[partner])
            if n_shared < min_shared:
                continue

            a = grp[grp["driverId"] == drv].set_index("raceId")
            b = grp[grp["driverId"] == partner].set_index("raceId")

            both_class = [
                r for r in shared if not a.at[r, "is_dnf"] and not b.at[r, "is_dnf"]
            ]
            if len(both_class) < min_classified:
                continue

            pos_a = a.loc[both_class, "positionOrder"].astype(float)
            pos_b = b.loc[both_class, "positionOrder"].astype(float)
            battle = float((pos_a < pos_b).mean())

            pts_a = a.loc[shared, "points"].sum()
            pts_b = b.loc[shared, "points"].sum()
            denom = pts_a + pts_b
            pct_diff = (pts_a - pts_b) / denom if denom > 0 else 0.0

            qual_shared = [
                r
                for r in shared
                if pd.notna(a.at[r, "qual_pos"]) and pd.notna(b.at[r, "qual_pos"])
            ]
            if len(qual_shared) < min_classified:
                continue
            q_a = a.loc[qual_shared, "qual_pos"].astype(float)
            q_b = b.loc[qual_shared, "qual_pos"].astype(float)
            quali_win = float((q_a < q_b).mean())

            try:
                _, p_value = wilcoxon(pos_a, pos_b)
            except ValueError:
                p_value = np.nan

            rows.append(
                {
                    "year": year,
                    "constructorId": cid,
                    "driverId": drv,
                    "partner_driverId": partner,
                    "shared_races": int(n_shared),
                    "classified_shared": len(both_class),
                    "quali_shared": len(qual_shared),
                    "quali_win_rate": quali_win,
                    "race_battle_win_rate": battle,
                    "points_pct_diff": pct_diff,
                    "wilcoxon_p": p_value,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["year", "constructorId", "driverId"]
    ).reset_index(drop=True)
