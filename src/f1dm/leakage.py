"""Leakage guard: post-race columns are labels/metrics, never features.

Two independent checks:
- POST_RACE_COLS: outcomes of the race being predicted — hard-banned.
- ALLOWED_FEATURES: the pre-race whitelist. Anything outside it is rejected.

Every analysis stage calls assert_leak_free() on its model-input columns.
A violation raises AssertionError and stops the pipeline instead of
producing fake accuracy.
"""

POST_RACE_COLS = frozenset(
    {
        "position",
        "positionText",
        "positionOrder",
        "points",
        "laps",
        "time",
        "milliseconds",
        "fastestLap",
        "fastestLapTime",
        "fastestLapSpeed",
        "rank",
        "statusId",
        "status",
        "is_dnf",
        "dnf_cause",
        "finish_tier",
    }
)

ALLOWED_FEATURES = frozenset(
    {
        # --- driver-race features (pre-race knowledge only) ---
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
        # --- driver profiles (clustering inputs; historical aggregates) ---
        "n_races",
        "starts",
        "win_rate",
        "podium_rate",
        "top10_rate",
        "dnf_rate",
        "qual_beat_rate",
        "avg_pos_gain",
        "pos_sd",
        "z_win",
        "z_podium",
        "z_top10",
        "z_dnf",
        "z_qual_beat",
        "z_pos_gain",
        "z_pos_sd",
        # --- teammate pairs (leaderboard metrics) ---
        "shared_races",
        "quali_win_rate",
        "race_battle_win_rate",
        "points_pct_diff",
        "wilcoxon_p",
        "partner_driverId",
        # --- identifiers / grouping keys ---
        "driverId",
        "constructorId",
        "raceId",
        "resultId",
        "circuitRef",
    }
)


def assert_leak_free(columns) -> None:
    cols = list(columns)
    post = [c for c in cols if c in POST_RACE_COLS]
    if post:
        raise AssertionError(
            f"post-race columns are labels/metrics, never features: {post}"
        )
    unknown = [c for c in cols if c not in ALLOWED_FEATURES]
    if unknown:
        raise AssertionError(f"columns not in pre-race whitelist: {unknown}")
