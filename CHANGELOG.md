# Changelog

## v1 — 2026-11-26

Initial feature layer (`data/features/v1/`):

- `driver_race.parquet` — 26,668 rows, 18 leak-safe features (see `docs/feature-spec.md`)
- `driver_profiles.parquet` — driver × season profiles with era z-scores
- `driver_profiles_career.parquet` — career aggregates
- `teammate_pairs.parquet` — season × constructor pairings (≥ 8 shared races)

Notes:

- qualifying features are NaN pre-1996 and sparse 1996–2002 (quality log issue 12)
- constructor form uses race-level means, prior 5 races only
- `constructor_standings_pts_entering` resets to 0 at round 1 of each season

