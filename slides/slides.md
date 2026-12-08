# Driver vs Car: 75 Seasons of Formula 1

**Data-mining analysis of Ergast data (1950–2024)**

> Car factors dominate F1 outcomes: car features carry **74%** of grouped permutation importance (driver 18%, context 8%) — while teammate battles confirm a pure-driver effect (Alonso: 10 significant pairings, p<0.05).

Data Mining Lab · 2026

---

# Research question

**How much of F1 success comes from the driver, and how much from the car?**

- One question, three independent analyses on one shared feature layer
- **Classification** — how predictable is a race, and what drives the prediction?
- **Clustering + teammates** — who are the outliers, and what happens when machinery is *identical*?
- **Association rules** — which combinations co-occur with success, and how strongly?
- Integration stage fuses all three into a single, quotable answer

---

# Data & scale

- 14 Ergast tables, 1950–2024: **26,759 results**, 1,125 races, 861 drivers, 212 constructors
- Qualifying from 1994 · lap times from 1996 · **pit stops only 2011+**
- 12 data-quality issues logged with locked decisions
- Duplicate driver-race entries resolved → **master = 26,668 rows** (test-asserted)
- Views: full core 1950+ · modern 1996+ (11,496 rows) · pit 2011+ (5,980 rows)

---

# Preprocessing highlights

| Issue | Decision |
|---|---|
| `\N` missing codes | parsed as NaN at ingest |
| Empty `position` (10,953 rows) | not missing → DNF / `finish_tier = none` |
| `grid = 0` (1,638 rows) | pit-lane start → NaN + flag, never pole |
| Points drift (8 → 25/season) | never compared across eras |
| `+N Laps` (7,487 rows) | finishers, not DNFs |
| 139 statuses | mapped to mechanical / crash / other |

---

# Feature layer & leakage controls

- **18 pre-race features** per driver-race: grid tier, qualifying, constructor form (prior-5, shifted), team tier, driver form percentile, age/starts entering, era, circuit
- Era-normalized z-scores for career/season profiles
- **Non-negotiable whitelist**: post-race columns are labels only — every stage runs `assert_leak_free()` before fitting (unit-tested)
- No backfill: a driver's first race never inherits form (`shift(1)` semantics, tested)

---

# Method 1 — Classification

- Tasks: **finish tier** (4 classes) · **is-DNF** · **DNF cause** (3 classes)
- Models: balanced logistic, random forest (500), hist gradient boosting
- **Season-blocked CV**: 5 test seasons with a 1-year gap — never random row splits (would leak form features)
- Metric: macro-F1; permutation importance (5 repeats) grouped into **car / driver / context**

---

# Result 1 — Car carries the prediction

- Pre-race features predict **whether** you score — but far from deterministic (racing is stochastic)
- Car share dominates every task; the **driver share peaks** when the question is *how* a race ends

| Task | Best model | macro-F1 | car | driver | context |
|---|---|---|---|---|---|
| finish tier | RF | 0.576 | **90%** | 16% | −6% |
| is DNF | RF | 0.593 | **76%** | 6% | 18% |
| DNF cause | HGB | 0.409 | 55% | **32%** | 13% |
| **avg** | | | **74%** | **18%** | **8%** |

---

# Method 2 — Clustering + teammate battles

- DBSCAN on 7-D era-normalized profiles; eps by **k-distance knee** (full sweep plotted)
- Teammate pairs: same car, same season, **≥ 8 shared races** → race & quali battle rates + Wilcoxon p
- Leaderboard credibility = *significant pairings* + *different teams beaten*

---

# Result 2 — Legends in the noise; Alonso in the data

- Knee eps = 1.6 → 2 clusters + **7.7% noise (66 drivers)**
- Noise = the outliers: **Fangio 47%, Ascari 41%, Clark 35%** win rates
- Teammate leaderboard (92 qualify):

| Driver | pairings | rate | teams beaten | significant |
|---|---|---|---|---|
| Alonso | 15 | 0.78 | **5** | **10** |
| Schumacher | 10 | 0.73 | 3 | 5 |
| Verstappen | 9 | 0.84 | 2 | 4 |

---

# Method 3 — Association rules

- One transaction per driver-race: grid × team × era × form → outcome
- **Run A** 1996+ (support 0.02) · **Run B** 2011+ adds pit bins (support 0.05, *descriptive only*)
- Filter: lift ≥ 1.2, confidence ≥ 0.35, top 30 by lift; item vocabulary enforced by tests
- Thresholds amended with evidence: conf ≥ 0.6 was unattainable for positive outcomes under 4-way splits

---

# Result 3 — Strongest rules

- Highest-lift rules are **car/start rules**; driver form adds only **+0.2** lift on top
- Asymmetry: *not scoring* is predictable (conf 0.92), winning is not (0.37)

| Rule | support | conf | lift |
|---|---|---|---|
| form_q1 & grid_p1_3 & team_top → **win** | 0.025 | 0.37 | **7.75** |
| grid_p1_3 & team_top → **win** | 0.025 | 0.36 | **7.53** |
| grid_p1_3 → podium | 0.054 | 0.37 | 3.91 |
| grid_p4_10 & pit_2 & team_mid → top10 | 0.053 | 0.68 | 2.04 |

---

# Integrated answer

1. **Predictive split:** car 74% · driver 18% · context 8%
2. **Co-occurrence:** pure-car rule lift 7.53 → form adds only +0.2
3. **Same machinery:** driver effect real but bounded — Alonso beats 5 teammates, 10 significant pairings
4. Drivers most affect the *manner* of the outcome (DNF cause: 32%), least the car-level outcome

> **Machinery sets the podium window; drivers decide who fills it.**

---

# Limitations

- **Era effects:** points/field/reliability drift — all comparisons era-normalized; no qualifying pre-1994
- **Teammate samples:** 30/92 drivers have one pairing; per-pairing Wilcoxon, no multiple-comparison correction
- **Points drift:** raw points never compared across eras
- **Rules are descriptive:** co-occurrence ≠ causation; pit bins concurrent with results (banned as features)
- **Grid grouped as *car*:** contains driver skill too — teammate battles are the counterweight
- **Predictability ceiling:** macro-F1 ≈ 0.59 — irreducible race variance remains

---

# Conclusion

- **First order: the car.** 74% of predictive importance · strongest rules (lift 7.5) · the predictable back-field
- **Second order, decisive: the driver.** +0.2 lift over car context · 18% → 32% share when causes matter · pure-skill separation under identical machinery
- Answer to the RQ: **roughly three-quarters car, one-quarter driver — the driver's quarter lives where machinery cannot decide**

**Sources: `report/report.md` · `results/*` · dashboard · `docs/methods/*`**
