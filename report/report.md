# How much of Formula 1 success comes from the driver, and how much from the car?

**A data-mining analysis of 75 seasons of Ergast data (1950–2024)**

> **Headline — Car factors dominate F1 outcomes: car features carry 74% of grouped permutation importance across the three models (driver 18%, context 8%); the strongest pure-car rule (grid_p1_3 & team_top -> out_win) reaches lift 7.5, while driver form only adds 0.2 lift on top of the same car context; teammate battles independently confirm a pure-driver effect (Fernando Alonso: 10 significant pairings at p<0.05).**

---

## 1. Research question

**RQ: how much of F1 success comes from the driver vs the car?**

Success is deliberately multi-faceted — one model can hide the answer, so the question is attacked with three independent, complementary analyses on a shared feature layer:

1. **Classification** — how well can *pre-race* information predict a race outcome, and how does predictive power split between car features, driver features, and context?
2. **Clustering + teammate battles** — which drivers cluster as outliers, and when two drivers share *identical* machinery, how large is the residual driver-only gap?
3. **Association rules** — which combinations of starting position, team strength, driver form, and (in a restricted run) pit strategy co-occur with finishing outcomes, and how strong are those co-occurrences?

An **integration stage** fuses the three into one statement (Section 6) that becomes the dashboard headline and the answer to the RQ.

---

## 2. Data & preprocessing

**Source.** 14 CSV tables from the Ergast F1 database (read-only archive): `results` (26,759 rows, 1950–2024), `races` (1,125), `drivers` (861), `constructors` (212), `qualifying` (10,494, from 1994), `lap_times` (589,081, from 1996), `pit_stops` (11,371, from 2011), `status` (139 distinct statuses), plus standings, circuits, seasons and sprint tables.

**Ingestion & cleaning** (`pipeline/01_ingest.py`, `02_quality.py`, `03_master.py`). Twelve data-quality issues were found, logged, and resolved with locked decisions (`docs/data-coverage.md`, `docs/data-quality-log.md`). The material ones:

| Issue | Resolution |
|---|---|
| Missing values coded `\N` | parsed as NaN at ingest; tests assert no literal `\N` survives |
| `results.position` empty on 10,953 rows | not missing data: non-classified finishes → `is_dnf`, `finish_tier = none` |
| `grid = 0` means pit-lane start (1,638 rows) | converted to NaN + `pit_lane_start` flag, never read as pole |
| Points systems changed repeatedly (8 → 25 pts/season) | raw points never compared across eras; tiers use `positionOrder`, form uses within-era percentiles |
| `+N Laps` statuses look like DNFs (7,487 rows) | DNF = status ∉ {Finished, +N Laps, Classified} |
| Duplicate `(raceId, driverId)` rows (chassis changes, DNQ+DNPQ listings): 176 rows in 85 groups | keep best classified entry → **master = 26,668 rows** (exact count asserted by tests) |
| Qualifying sparse before 2003; absent before 1994 | modern view starts 1996+, qual features NaN pre-2003 (trees tolerate) |
| Pit stops exist only 2011+ (285 races) | association Run B only; never mixed into Run A |

**Era policy (locked).** Full core 1950–2024 for basic stats and EDA; **modern view 1996+** (11,496 driver-races) for classification, clustering and association Run A; **pit view 2011+** (5,980 driver-races) for association Run B.

**Status → cause mapping.** All 139 statuses map to mechanical / crash / other via a tested table (`src/f1dm/statusmap.py`), enabling the third classification task.

---

## 3. Feature layer & leakage controls

**`driver_race` (v1):** one row per driver per race, 18 **pre-race** features — `grid`, `grid_tier` (P1–3/4–10/11+), qualifying times, `constructor_form` (mean finish position of the team's two cars over the prior 5 races, shifted), constructor standings entering the race, `team_tier` (top = two-car average finish ≤ 6), `driver_form_pct` (prior-5 finishing-position percentile), driver starts/age entering, `era_band`, circuit id/altitude. Driver profiles add era-normalized z-scores of win/podium/top10/DNF/quali-beat/position-gain/pos-variability for career and season views.

**Leakage policy (non-negotiable).** Post-race columns (`points`, `position`, `status`, lap/pit data…) may be *labels* or *analysis metrics*, never features. Every feature must sit on a pre-race whitelist; every analysis stage calls `assert_leak_free()` before fitting, and a unit test proves the guard rejects banned columns (e.g. `points`). Form/strength features use `shift(1)` semantics — a driver's first race never inherits backfilled form (tested).

---

## 4. Methods

### 4.1 Classification (`docs/methods/classification.md`)

Three tasks on the 1996+ view, all with the same 18 pre-race features:

| Task | Target | Rows | Balance |
|---|---|---|---|
| A1 | finish tier (win/podium/top10/none) | 8,494 | 6.4 / 12.8 / 44.1 / 36.7% |
| A2 | DNF yes/no | 11,496 | 73.9 / 26.1% |
| A3 | DNF cause (mechanical/crash/other) | 3,002 | 56.2 / 37.0 / 6.8% |

Models: balanced logistic regression (baseline), random forest (500 trees), hist gradient boosting. **Validation is season-blocked CV** — 5 expanding-window test seasons (2001, 2006, 2011, 2015, 2020) with a one-season gap; a unit test proves no season appears on both sides. Random row splits would leak serially-correlated form features and are not used. Metric: macro-F1. Permutation importance (5 repeats, macro-F1) is averaged per fold and grouped into **car** (constructor form, team tier, entering points, grid, qual — 9 features), **driver** (form percentile, starts, age — 3), **context** (era, year, round, circuit, pit-lane flag — 6).

### 4.2 Clustering + teammate battles (`docs/methods/clustering.md`)

DBSCAN on the 7-D matrix of era-normalized profile z-scores (missing z → era mean), `min_samples = 5`, `eps` chosen by the k-distance knee (sweep 0.5–3.9 step 0.1, fully plotted for audit). Teammate pairings: same constructor-season, **≥ 8 shared races**; per pairing, race/qualifying battle win rates plus a Wilcoxon signed-rank test; drivers are aggregated into a leaderboard sorted by significant pairings won. Two drivers in the same car season isolate the driver-only effect by construction.

### 4.3 Association rules (`docs/methods/association.md`)

One transaction per driver-race: one item each from grid tier, team tier, era band, driver-form quartile, an outcome (finish tier), and — Run B only — a pit-stop bin. **Run A** = 1996+, support 0.02; **Run B** = 2011+, support 0.05, pit bins included and labeled *descriptive-not-predictive* (pit count is concurrent with the result). Filter: lift ≥ 1.2, confidence ≥ 0.35, single outcome consequent, top 30 by lift. *(Thresholds were amended 2026-11-27 with evidence: the original confidence ≥ 0.6 is mathematically unattainable for positive outcomes under a 4-way split — best antecedent reaches 0.37 — and would have collapsed the inventory to majority-class rules.)* The vocabulary of permitted items is declared and enforced by tests.

---

## 5. Results

### 5.1 Classification

| Task | Best model | macro-F1 | car | driver | context |
|---|---|---|---|---|---|
| A1 finish tier | random forest | **0.576** | **0.90** | 0.16 | −0.06 |
| A2 is DNF | random forest | **0.593** | **0.76** | 0.06 | 0.18 |
| A3 DNF cause | hist gradient boosting | **0.409** | **0.55** | **0.32** | 0.13 |
| **average** | — | — | **74%** | **18%** | **8%** |

Pre-race information is informative but far from deterministic (macro-F1 0.55–0.59 against majority baselines near 0.3–0.4) — racing is stochastic: collisions, strategy, weather, safety cars. The grouped importance split is the core RQ evidence: **car features dominate** for *whether* you score (A1/A2), while the driver share rises to 32% when the question becomes *how* a retirement happens (A3). Caveat carried from the method note: `grid`/`qual_*` mix car pace with driver qualifying skill and are grouped as *car*; the teammate analysis below isolates the pure driver effect.

### 5.2 Clustering

k-distance knee picked **eps = 1.6** → 2 clusters + **7.7% noise (66/861 drivers)**. Cluster 0 is the ordinary career mass (mean win rate 0.5%); cluster 1 isolates single-race appearances. The noise group is overwhelmingly the sport's outliers — top noise by win rate: Wallard 50%, **Fangio 47%**, Ascari 41%, Vukovich 40%, **Clark 35%**: the noise points are the legends.

### 5.3 Teammate leaderboard (92 drivers qualify)

| Driver | pairings | shared races | race win rate | teams beaten | significant (p<0.05) |
|---|---|---|---|---|---|
| Fernando Alonso | 15 | 295 | 0.78 | **5** | **10** |
| Michael Schumacher | 10 | 179 | 0.73 | 3 | 5 |
| Sebastian Vettel | 14 | 272 | 0.66 | 3 | 5 |
| Max Verstappen | 9 | 176 | 0.84 | 2 | 4 |

Interpretation guard: 30 of 92 drivers have a single pairing (e.g. de la Rosa tops the raw rate on one partnership) — the *teams beaten* and *significant pairings* columns are the credibility signal. **Alonso — 15 pairings, 295 shared races, 5 different teammates beaten, 10 significant pairings — is the strongest machinery-free evidence of driver skill in the dataset.**

### 5.4 Association rules

Run A mined 73 rules (7 positive-outcome), Run B 100. Strongest:

| Rule | support | conf | lift |
|---|---|---|---|
| `form_q1 & grid_p1_3 & team_top` → **win** | 0.025 | 0.37 | **7.75** |
| `grid_p1_3 & team_top` → **win** | 0.025 | 0.36 | **7.53** |
| `grid_p1_3` → podium (Run B) | 0.054 | 0.37 | 3.91 |
| `grid_p4_10 & pit_2 & team_mid` → top10 (Run B) | 0.053 | 0.68 | 2.04 |

Two findings. (i) The highest-lift rules are **car/start rules**: a front-row start in a top-tier car wins 7.5× more often than base rate. (ii) Predictability is asymmetric — *not scoring* rules reach confidence 0.89–0.92, while even the best positive rule tops out near 37%: the machinery-driven back of the field is the deterministic part of F1, and the podium is where uncertainty (and therefore drivers) remains.

---

## 6. Integrated discussion

All three lenses agree on direction — **machinery first, driver as the increment**:

1. **Predictive split:** car features carry 74% of grouped importance on average (90% for race outcomes), driver 18%.
2. **Co-occurrence:** the strongest pure-car rule reaches lift 7.53; adding the driver's best form quartile moves it to 7.75 — a real but **small (+0.2) increment on top of an already-dominant car/start context**.
3. **Same-machinery bounds:** teammate battles confirm the driver-only effect exists and is measurable (Alonso's 10 significant pairings across 5 teams), but it operates *within* the car's performance envelope — it explains who wins the intra-team fight, not whether the car wins at all.
4. **Where drivers matter most:** driver share is lowest for "will it finish/score" (0.06–0.16) and highest for "how does it end" (0.32) — drivers most affect the *manner* of the outcome and the *intra-team* outcome, least affect the *car-level* outcome.

The honest one-line answer to the RQ: **roughly three-quarters car, one-quarter driver — with the driver's quarter concentrated in the margins the machinery cannot decide.**

---

## 7. Limitations

- **Era effects.** Points systems, field sizes and reliability drift across 75 seasons; all profile comparisons are era-normalized (z-scores within band), and association/classification run on the modern view. Pre-1994 careers have no qualifying data, so their profiles rest on results alone.
- **Teammate samples.** The ≥8-shared-race threshold still leaves 30/92 drivers with a single pairing; significance is per-pairing Wilcoxon with no multiple-comparison correction across the leaderboard.
- **Points drift.** Raw points are never compared across eras (quality-log issue 4); anything points-based is restricted to within-season/within-era use.
- **Rule descriptiveness.** Association rules are co-occurrence, not causation; Run B pit bins are concurrent with the race outcome and are excluded from every predictive model by the leakage policy.
- **Grid as "car".** Grouping `grid`/`qual_*` wholly into *car* overstates the car share somewhat (they contain driver qualifying skill); the teammate leaderboard is the counterweight that isolates driver-only variation.
- **Predictability ceiling.** Best macro-F1 ≈ 0.59 and best positive-rule confidence ≈ 0.37 both say the same thing: racing outcomes retain irreducible variance (weather, safety cars, contact) that no feature set removes.

---

## 8. Conclusion

Across 26,668 classified driver-races, three independent methods converge: **the car is the first-order determinant of F1 success** — 74% of predictive importance, the strongest association rules (lift 7.5), and the structure of who does *not* score. **The driver is the decisive second-order factor**: the +0.2 lift of form on top of car context, the 18% importance share that rises to 32% for retirement causes, and the teammate battles where pure skill separates Alonso from 15 different partners under identical machinery. The data does not support "drivers make the car" or "cars make drivers" — it supports a layered picture: **machinery sets the podium window; drivers decide who fills it.**

---

*Artifacts: `results/*` (classification, clustering, teammates, association, integration), `docs/methods/*` (full method notes), `dashboard/app.py` (interactive view), `report/`, `slides/`. Rebuild everything with `python run.py --force`.*
