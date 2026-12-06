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
