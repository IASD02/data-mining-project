# Feature specification (v1)

Grain, definition, and leakage status for every feature. Analyses must treat
`FEATURE_COLS` in `src/f1dm/features.py` as the model-input whitelist; the
pipeline hard-fails otherwise (`src/f1dm/leakage.py`).

## 1. `driver_race` — one row per driver per race (26,668 rows)

All computed with `groupby + shift(1)` semantics: a race's own outcome never
contributes to its own row.

| Column | Grain | Definition | Pre-race? |
|---|---|---|---|
| `grid` | race | starting position; `0` → NaN | yes (set before start) |
| `pit_lane_start` | race | raw `grid == 0` (pit-lane start, not pole) | yes |
| `grid_tier` | race | `p1_3` / `p4_10` / `p11p` / `unknown` (from raw grid) | yes |
| `qual_pos` | race | qualifying position; NaN pre-1996, sparse 1996–2002 | yes |
| `qual_q1_s..q3_s` | race | qualifying times parsed to seconds (one raw lap: `16:42.640`) | yes |
| `constructor_form` | constructor | mean finishing position over the constructor's **prior 5 races** (race-level means, then `shift(1).rolling(5)`) | yes |
| `constructor_standings_pts_entering` | constructor | championship points as of the race **before** this one; 0 at round 1 (season reset) | yes |
| `team_tier` | race | from `constructor_form`: ≤6 `top`, ≤12 `mid`, >12 `back`, NaN `unknown` | yes |
| `driver_form_pct` | driver | finish percentile within each race (1st = 1/N), mean of driver's **prior 5 races**; NaN on debut | yes |
| `driver_starts_entering` | driver | number of prior race starts; 0 on debut | yes |
| `age_entering` | driver | `(race_date − dob) / 365.25` | yes |
| `era_band` | race | `1950-1993` / `1994-2010` / `2011+` | yes |
| `year`, `round`, `circuit_id`, `circuit_alt` | race | calendar context | yes |

**Labels (never features):** `finish_tier` (win / podium / top10 / none by
`positionOrder`, DNFs forced to `none`), `is_dnf`, `dnf_cause`
(mechanical / crash / other).
