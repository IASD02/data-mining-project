# Decision log

Locked design decisions and evidence-based amendments. The authoritative
day-to-day record also lives in `docs/superpowers/specs/2026-11-26-f1-driver-vs-car-design.md`
(locked table) and `docs/methods/*.md` (per-analysis notes).

## 2026-11-26 — initial lock (approved before implementation)

| Decision | Value | Rationale |
|---|---|---|
| Scope | solo project, full pipeline + dashboard + report + slides | — |
| Era policy | full core 1950–2024 (EDA/basic) · modern view **1996+** (classification, clustering, association Run A) · pit view **2011+** (Run B only) | qualifying from 1994 (sparse to 2002), lap times from 1996, pit stops from 2011 |
| Master row count | drop duplicate (raceId, driverId) keeping best classified entry → **26,668 rows** (from 26,759; 176 rows in 85 groups) | chassis changes / DNQ+DNPQ double listings |
| `grid = 0` | NaN + `pit_lane_start` flag, never pole (1,638 rows) | pit-lane starts |
| DNF definition | status ∉ {Finished, +N Laps, Classified} | `+N Laps` (7,487 rows) are finishers |
| `finish_tier` | win (1) · podium (2–3) · top10 (4–10) · none | by `positionOrder` |
| Points drift | raw points never compared across eras (8→25/season); tiers use `positionOrder`, form uses within-era percentiles | quality-log issue 4 |
| Teammate minimum | ≥ **8 shared races** per pairing (≥ 5 classified, ≥ 5 quali) | small-sample guard; re-enforced at leaderboard boundary |
| Classification | `HistGradientBoostingClassifier` (+ logistic baseline, random forest); **season-blocked CV** (expanding window, 1-season gap) | no random row splits — would leak form features |
| Importance grouping | car (grid/qual/team/constructor) vs driver (form/starts/age) vs context (era/year/round/circuit/pit-flag) | grid grouped as *car* — documented approximation; teammates isolate pure driver |
| DBSCAN | profiles grain (861 careers), `min_samples=5`, eps by **k-distance knee** over sweep 0.5–3.9 step 0.1 | auditable parameter choice |
| Association items | grid tier × team tier × era band × form quartile → finish tier (+ pit bins Run B) | one item per dimension, vocabulary test-enforced |
| Association Run A / B | 1996+ · 2011+ with pit bins, Run B labeled descriptive-not-predictive | pit data concurrent with results; never mixed into Run A |
| Rules filter | lift ≥ 1.2 · top 30 by lift | report-relevant subset |
| Dashboard | Streamlit, 6 tabs, reads `results/` + `docs/` only, never recomputes | demo stays reproducible |
| Team ranking | leaderboard sorted by significant pairings won, then weighted race battle win rate | credibility over raw rate (30/92 drivers have one pairing) |

## 2026-11-27 — association thresholds amended (evidence-driven)

**Original lock:** Run A support 0.05 · Run B support 0.1 · confidence ≥ 0.6 · lift ≥ 1.2.

**Why changed:** with the 4-way `finish_tier` consequent, base rates are `out_win` 0.047 and `out_podium` 0.095; the strongest possible antecedent (`grid_p1_3 & team_top`, n=817) reaches confidence 0.356 / 0.366. Consequences of the original lock, measured:

- joint itemset `{grid_p1_3, team_top, out_win}` support 0.025 < 0.05 → win rules structurally excluded by the support floor;
- confidence ≥ 0.6 could only ever be met by majority-class rules → inventory collapsed to 31 rules, **29 of 31 `out_none`**;
- the plan's assumed test `|Run A| > |Run B|` was factually false (Run B's pit dimension adds itemsets: 36 > 31).

**New values:** Run A support **0.02** · Run B support **0.05** (B = 2×A, preserving the plan's relative structure for the smaller N) · confidence **0.35** · lift ≥ 1.2 unchanged · top 30 unchanged.

**Outcome:** Run A 73 rules (7 positive-outcome), Run B 100; headline `form_q1 & grid_p1_3 & team_top → win` lift 7.75, pure-car `grid_p1_3 & team_top → win` lift 7.53. Every kept rule still beats its base rate by ≥ 1.2× lift. Recorded in spec locked table, plan Task 9, `docs/methods/association.md`, and CHANGELOG.

**Test replaced:** `|Run A| > |Run B|` → both-runs-non-empty + run A must contain a win/podium-consequent rule at lift ≥ 3.

## 2026-11-29 — release candidate

- `run.py` orchestrator (`--force` wipes derived outputs, runs stages 01→08, fails fast).
- Report (`report/report.md`) and 14-slide deck (`slides/slides.pptx`) carry the integration headline verbatim (test-enforced).
- Final gates: full pytest green · clean rebuild via `run.py --force` exit 0 · no literal `\N` in outputs · CHANGELOG v1 entry present.
