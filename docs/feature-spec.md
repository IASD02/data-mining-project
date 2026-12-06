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

## 2. `driver_profiles` — driver × season (+ career file)

| Column | Definition |
|---|---|
| `n_races`, `starts` | races started in the season |
| `win_rate`, `podium_rate`, `top10_rate` | share of starts with that `finish_tier` |
| `dnf_rate` | share of starts with `is_dnf` |
| `qual_beat_rate` | share of races (qualifying known) where final position < qualifying position |
| `avg_pos_gain` | mean `grid − positionOrder` over classified finishes with grid > 0 |
| `pos_sd` | std of finishing position (consistency) over classified finishes |
| `z_*` | each measure standardized **within `era_band`** (mean 0, sd 1) — era effects controlled |

Career file: same measures over the whole career; `era_band` = band of the
driver's debut year. Rates over full career are **historical aggregates** —
legal for clustering (no target), but *not* a classification feature
(except in live prediction where history up to date T would be used).

## 3. `teammate_pairs` — season × constructor × driver

Only pairings with **≥ 8 shared races, ≥ 5 shared classified finishes, ≥ 5
shared qualifying sessions**. Partner = the other driver with the most shared
races in that constructor-season.

| Column | Definition |
|---|---|
| `shared_races` | races both drivers entered for that constructor |
| `quali_win_rate` | share of shared qualifying sessions with the better grid slot |
| `race_battle_win_rate` | share of shared *classified* races finishing ahead |
| `points_pct_diff` | `(Σpts_self − Σpts_partner) / Σpts_both` over shared races (same scoring system → era-safe) |
| `wilcoxon_p` | paired Wilcoxon signed-rank test on finishing positions across shared classified races |

## Leakage rule

`assert_leak_free(columns)` is called by every analysis stage. It raises
`AssertionError` if a column is either a post-race outcome
(`POST_RACE_COLS`) or outside `ALLOWED_FEATURES`. Changelog: see
`CHANGELOG.md`.
