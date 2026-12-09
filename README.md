# How Much of Formula 1 Success Comes From the Driver, and How Much From the Car?

**A data-mining study of 75 seasons of Formula 1 results (1950–2024)**

---

## Abstract

This report asks a single, long-debated question: **how much of Formula 1 success is attributable to the driver, and how much to the car?** Rather than relying on one model or one narrative, the question is attacked with three independent data-mining analyses built on one shared, leakage-controlled feature layer: (i) supervised classification of race outcomes with grouped permutation importance, (ii) density-based clustering of career profiles combined with a machinery-controlled teammate-battle analysis, and (iii) association-rule mining over binned driver-race transactions. The data comprise 26,668 classified driver-races derived from 14 Ergast tables spanning 1950–2024.

All three lenses converge on the same layered answer. Car-related features carry **74%** of grouped permutation importance on average (driver 18%, context 8%), peaking at **90%** for predicting the finish tier. The strongest pure-car association rule — a front-row start in a top-tier car implying a win — reaches **lift 7.53**, while adding the driver's best recent form quartile raises lift only to **7.75**, a real but small increment. At the same time, teammate battles provide independent, machinery-free evidence of driver skill: **Fernando Alonso** wins 78% of 295 shared races across 15 pairings, beating five different teammates, with 10 statistically significant pairings at *p* < 0.05. The evidence therefore supports a layered interpretation: **the car sets the performance envelope, and the driver decides outcomes within it**. Roughly three-quarters of the explainable outcome is car, and the driver's quarter is concentrated where the machinery cannot decide.

---

## Contents

1. [Introduction](#1-introduction)
2. [Dataset](#2-dataset)
3. [Data Quality and Preprocessing](#3-data-quality-and-preprocessing)
4. [Feature Engineering and Leakage Controls](#4-feature-engineering-and-leakage-controls)
5. [Methodology](#5-methodology)
6. [Results](#6-results)
7. [Discussion](#7-discussion)
8. [Limitations](#8-limitations)
9. [Conclusion](#9-conclusion)
10. [Reproducibility and Artifacts](#10-reproducibility-and-artifacts)
11. [References](#11-references)
12. [Appendix A: Feature Summary](#appendix-a-feature-summary)
13. [Appendix B: Key Decisions](#appendix-b-key-decisions)

---

## 1. Introduction

### 1.1 Background

Formula 1 is a team sport built around a technological arms race. Two drivers share broadly similar machinery within a constructor-season, but the gap between teams can be worth seconds per lap. Consequently, any attempt to attribute success to "the driver" must separate driver skill from car performance. Naive comparisons of championship standings confound the two: a great driver in a midfield car may finish behind an average driver in a dominant one.

The availability of 75 seasons of structured race data makes this separation empirically tractable. The challenge is methodological: the analyses must be leak-safe, era-aware, and robust to the fact that racing retains substantial irreducible randomness (weather, safety cars, collisions, strategy).

### 1.2 Research Question

> **RQ: How much of Formula 1 success comes from the driver, and how much from the car?**

"Success" is deliberately multi-faceted so that no single model can hide the answer. The question is decomposed into three complementary analytical lenses, each probing a different aspect of the driver–car relationship:

1. **Predictive attribution (classification).** How well can pre-race information predict a race outcome, and how does predictive power split between car features, driver features, and context?
2. **Same-machinery comparison (clustering and teammate battles).** Which drivers appear as statistical outliers, and when two drivers share identical machinery, how large is the residual driver-only gap?
3. **Co-occurrence structure (association rules).** Which combinations of starting position, team strength, driver form, and pit strategy co-occur with finishing outcomes, and how strong are those associations?

A final integration stage fuses the three results into one statement that answers the research question.

### 1.3 Objectives

- Build a reproducible, versioned data pipeline from raw Ergast CSV files to analysis-ready tables.
- Enforce strict temporal leakage controls so that no post-race information enters any model as a feature.
- Apply three independent data-mining methods on a shared feature layer.
- Quantify the car-versus-driver split and bound the driver-only effect using teammate data.
- Deliver reproducible artifacts: results files, figures, a dashboard, and this report.

### 1.4 Scope and Contributions

The study covers all races in the Ergast database through the 2024 season. The principal contributions are:

- A **dual-era design** that respects actual data coverage: full history for descriptive statistics, a modern view (1996+) for classification and clustering, and a pit-strategy view (2011+) only for descriptive association rules.
- A **test-enforced leakage guard** (`assert_leak_free`) and season-blocked cross-validation, preventing the optimistic bias common in sports-prediction studies.
- A **triangulated answer** in which classification, rule mining, and teammate battles are cross-validated against each other rather than reported in isolation.
- A **fully reproducible pipeline** rebuildable with one command.

---

## 2. Dataset

### 2.1 Source

The data are the public **Ergast Formula 1 database**, a widely used relational archive covering the Formula One World Championship from 1950 to 2024. It is distributed as 14 CSV tables and is used here strictly read-only. The data are public sports records; they contain no sensitive personal information beyond the public names of competitors.

### 2.2 Tables and Scale

| Table | Rows | Coverage | Role in this study |
|---|---:|---|---|
| `results` | 26,759 | 1950–2024 | Core race outcomes; source of labels |
| `races` | 1,125 | 1950–2024 | Calendar, circuit, round context |
| `drivers` | 861 | 1950–2024 | Driver identity and date of birth |
| `constructors` | 212 | 1950–2024 | Team identity |
| `qualifying` | 10,494 | 1994–2024 | Qualifying positions and lap times |
| `lap_times` | 589,081 | 1996–2024 | Lap-level pace (not used as features) |
| `pit_stops` | 11,371 | 2011–2024 | Pit counts; descriptive association only |
| `status` | 139 values | Full history | Retirement cause mapping |
| `driver_standings` | 34,863 | Full history | Championship context |
| `constructor_standings` | 13,391 | Full history | Entering team strength |
| `constructor_results` | 12,625 | Full history | Team race results |
| `circuits` | 77 | Full history | Circuit identity and altitude |
| `seasons` | 75 | 1950–2024 | Season metadata |
| `sprint_results` | 360 | 2021–2024 | Sprint races (not used) |

### 2.3 Coverage Constraints

Coverage is uneven across time, and the design treats this as a first-class constraint rather than ignoring it:

- **Qualifying** begins in 1994 and is sparse until 2003.
- **Lap times** begin in 1996.
- **Pit stops** exist only from 2011 onward (285 races).

This yields a locked era policy:

| View | Period | Driver-races | Used for |
|---|---|---:|---|
| Full core | 1950–2024 | 26,668 | Descriptive statistics, EDA |
| Modern view | 1996+ | 11,496 | Classification, clustering, association Run A |
| Pit view | 2011+ | 5,980 | Association Run B only |

---

## 3. Data Quality and Preprocessing

Twelve data-quality issues were identified, logged, and resolved with explicit, documented decisions. The full record is in [`docs/data-quality-log.md`](../docs/data-quality-log.md). The material issues are summarised below.

| # | Issue | Evidence | Decision |
|---|---|---|---|
| 1 | Missing values coded `\N` | All raw files | Parsed as NaN at ingest; tests assert no literal `\N` survives |
| 2 | Empty `position` | 10,953 rows | Not missing data: indicates non-classified finish → `is_dnf`, `finish_tier = none` |
| 3 | `grid = 0` | 1,638 rows | Pit-lane start, not pole → NaN + `pit_lane_start` flag |
| 4 | Points systems changed repeatedly | 8 → 9 → 10 → 25 → 26 points/season | Raw points never compared across eras; tiers use `positionOrder`, form uses within-era percentiles |
| 5 | Qualifying starts late | First year 1994 | Qualifying features NaN before 2003 |
| 6 | Lap times start late | First year 1996 | Restrict pace work to the modern view |
| 7 | Pit stops only recent | First year 2011 (285 races) | Association Run B only; never mixed into Run A |
| 8 | `+N Laps` statuses look like DNFs | 7,487 rows | Finishers, not DNFs |
| 9 | Renamed constructors and drivers | Fixed Ergast IDs | Joins use `constructorId` / `driverId`, never names |
| 10 | Sparse historical standings | Pre-1990s | Standings used only where present; form falls back to prior results |
| 11 | Duplicate `(raceId, driverId)` rows | 176 rows in 85 groups | Keep the best classified entry → master = 26,668 rows |
| 12 | Patchy qualifying coverage 1996–2002 | Partial race coverage | Qualifying features NaN before 2003; tree models tolerate missingness |

### 3.1 Outcome Construction

Race outcomes are encoded in an era-safe way:

- **`finish_tier`** is derived from `positionOrder`: `win` (P1), `podium` (P2–P3), `top10` (P4–P10), and `none` (outside the top 10 or not classified). This avoids cross-era points-system drift.
- **`is_dnf`** is true when the status is neither `Finished`, nor a `+N Laps` classified finish, nor `Classified`.
- **`dnf_cause`** maps all 139 status strings to `mechanical`, `crash`, or `other` through a tested lookup table.

### 3.2 Deduplication

A small number of driver-race pairs appear more than once because of chassis changes or combined DNQ/DNPQ listings. Keeping the best classified entry yields the analysis base of **26,668 driver-races**. The exact row count is asserted by the test suite.

---

## 4. Feature Engineering and Leakage Controls

### 4.1 The Shared Feature Layer

The feature layer `data/features/v1/` provides four tables:

- **`driver_race`** — one row per driver per race, with 18 pre-race features.
- **`driver_profiles`** — driver × season aggregates with era-normalised z-scores.
- **`driver_profiles_career`** — career aggregates.
- **`teammate_pairs`** — season × constructor pairings with at least eight shared races.

The 18 model-input features cover starting position and grid tier, qualifying results, constructor form over the prior five races, constructor standings entering the race, team tier, driver form percentile over the prior five races, career starts entering the race, age, era band, and circuit context. Full definitions appear in Appendix A and in [`docs/feature-spec.md`](../docs/feature-spec.md).

### 4.2 Leakage Policy

Leakage control is the methodological foundation of the study, not an afterthought:

- **Post-race columns are labels or evaluation metrics only.** These include `points`, `position`, `positionOrder`, `statusId`, `laps`, and all lap/pit timing columns.
- **Every feature must appear on a pre-race whitelist** (`ALLOWED_FEATURES` in `src/f1dm/leakage.py`). Each analysis stage calls `assert_leak_free()` before fitting. A unit test proves that the guard rejects banned columns such as `points`.
- **Form and strength features use prior races only.** `groupby(...).sort_values(...).shift(1)` semantics ensure that a race's own result never contributes to its own feature row. A driver's first race never inherits backfilled form; this is unit-tested.
- **Temporal validation respects serial correlation.** Classification uses season-blocked cross-validation, never random row splits, because random splits would leak serially correlated form features into the test set.

### 4.3 Pit-Stop Exception

Pit-stop count is concurrent with the race result and is therefore banned from every predictive model. It appears only in association Run B, where it is explicitly labelled **descriptive, not predictive**.

---

## 5. Methodology

### 5.1 Analysis 1 — Classification and Predictive Attribution

Three tasks are learned from the same 18 pre-race features on the 1996+ view:

| Task | Target | Rows | Class balance |
|---|---|---:|---|
| A1 | `finish_tier` (win / podium / top10 / none) | 8,494 | 6.4 / 12.8 / 44.1 / 36.7% |
| A2 | `is_dnf` (finished / DNF) | 11,496 | 73.9 / 26.1% |
| A3 | `dnf_cause` (mechanical / crash / other) | 3,002 | 56.2 / 37.0 / 6.8% |

**Models.** Three classifiers are fitted for every task: a class-balanced logistic regression as an interpretable baseline, a random forest with 500 trees, and a histogram-based gradient-boosting classifier. All use `class_weight='balanced'` to address rare outcomes.

**Validation.** `SeasonBlockedCV(n_splits=5, gap_seasons=1)` uses an expanding window. The test seasons are 2001, 2006, 2011, 2015, and 2020; each model trains only on seasons at least two years earlier. A unit test proves that no season appears on both sides of a split. Macro-F1 is the primary metric because it weights the rare win and podium classes equally with the majority classes.

**Attribution.** Permutation importance (`n_repeats=5`, macro-F1 scoring) is computed per fold, averaged, and grouped into three interpretable families:

- **Car (9 features):** `constructor_form`, `team_tier`, `constructor_standings_pts_entering`, `grid`, `grid_tier`, and qualifying features.
- **Driver (3 features):** `driver_form_pct`, `driver_starts_entering`, `age_entering`.
- **Context (6 features):** `era_band`, `year`, `round`, `circuit_id`, `circuit_alt`, `pit_lane_start`.

Group shares are normalised to sum to one per model. Individual permutation importances can be negative (a permuted feature performs worse than random chance); these are treated as zero signal rather than a negative effect.

### 5.2 Analysis 2 — Clustering and Teammate Battles

**Part A: DBSCAN on career profiles.** The clustering matrix contains seven era-normalised z-scores: win rate, podium rate, top-10 rate, DNF rate, qualifying-beat rate, average position gain, and position variability. Missing z-scores are filled with zero (the era mean), which primarily affects pre-1994 careers with no qualifying data. The matrix is standard-scaled and clustered with DBSCAN, using `min_samples = 5` and `eps` selected by the k-distance knee. The full `eps` sweep from 0.5 to 3.9 in steps of 0.1 is saved for audit.

**Part B: Teammate battles.** Two drivers in the same constructor-season drive the same car, so the gap between them is machinery-free by construction. A pairing is retained only if the drivers share at least eight races, five classified finishes, and five qualifying sessions. For each pairing, the analysis computes race and qualifying battle win rates plus a paired Wilcoxon signed-rank test on finishing positions. Drivers are aggregated into a leaderboard weighted by shared races and sorted by the number of statistically significant pairings won. A credibility check records how many distinct constructors each driver beat teammates in, because many drivers qualify on a single pairing.

### 5.3 Analysis 3 — Association Rules

Association-rule mining treats each driver-race as a transaction with one item per dimension: grid tier (`grid_p1_3`, `grid_p4_10`, `grid_p11p`), team tier (`team_top`, `team_mid`, `team_back`), era band, driver-form quartile (`form_q1`–`form_q4`), an outcome (`out_win`, `out_podium`, `out_top10`, `out_none`), and, in Run B only, a pit-stop bin. The item vocabulary is declared and enforced by tests; outcome items may never appear in an antecedent.

| Setting | Run A | Run B |
|---|---|---|
| Period | 1996+ | 2011+ |
| Rows | 11,496 | 5,980 |
| Minimum support | 0.02 | 0.05 |
| Minimum confidence | 0.35 | 0.35 |
| Minimum lift | 1.2 | 1.2 |
| Output | Top 30 by lift | Top 30 by lift |
| Special dimension | — | Pit-stop bin (descriptive only) |

The support and confidence thresholds were amended from the original plan on 2026-11-27, with evidence. Under a four-way outcome split, the base rates are only 4.7% for a win and 9.5% for a podium, and the strongest possible antecedent (`grid_p1_3 & team_top`) reaches confidence 0.356. A confidence floor of 0.6 was therefore mathematically unattainable for any positive-outcome rule and would have collapsed the inventory to majority-class `out_none` rules. The revised thresholds admit positive rules while still requiring every kept rule to beat its base rate by at least 1.2× lift. The full rationale is documented in [`docs/methods/association.md`](../docs/methods/association.md).

### 5.4 Integration

The integration stage reads only the committed result artifacts and produces one statement combining the car-versus-driver importance split, the strongest car-only versus driver-augmented rules, and the teammate leaderboard. It does not recompute any analysis, which keeps the headline reproducible and traceable.

---

## 6. Results

### 6.1 Classification

| Task | Best model | Macro-F1 | Car share | Driver share | Context share |
|---|---|---:|---:|---:|---:|
| A1 finish tier | Random forest | **0.576** | 0.90 | 0.16 | −0.06 |
| A2 is DNF | Random forest | **0.593** | 0.76 | 0.06 | 0.18 |
| A3 DNF cause | Hist gradient boosting | **0.409** | 0.55 | 0.32 | 0.13 |
| **Average** | — | — | **0.74** | **0.18** | **0.08** |

Pre-race information is informative but far from deterministic. The best macro-F1 scores (0.55–0.59) sit against majority-class baselines near 0.3–0.4: racing retains substantial irreducible variance from collisions, strategy, weather, and safety cars. The grouped importance split is the core evidence for the research question. **Car features dominate prediction of whether a driver scores** (90% for finish tier, 76% for DNF). **The driver share rises to 32% when the question becomes how a retirement happens**, suggesting that driver error versus mechanical failure is the most driver-loaded part of the outcome.

The classification results are illustrated by the confusion matrices and the importance table in [`results/classification/`](../results/classification/).

### 6.2 Clustering

The k-distance knee selected `eps = 1.6`, producing **two clusters plus 7.7% noise (66 of 861 drivers)**. Cluster 0 contains 767 ordinary career profiles with a mean win rate of 0.5%. Cluster 1 contains 28 single-race appearances. The noise group has a mean win rate of 9.2% and is overwhelmingly composed of the sport's statistical outliers: Lee Wallard (50%), Juan Manuel Fangio (47%), Alberto Ascari (41%), Bill Vukovich (40%), and Jim Clark (35%). The noise points are, in effect, the legends.

The full label file and the PCA projection are available in [`results/clustering/`](../results/clustering/).

### 6.3 Teammate Battles

Ninety-two drivers meet the minimum shared-race threshold. The top of the leaderboard is:

| Driver | Pairings | Shared races | Weighted race win rate | Teams beaten | Significant pairings (*p* < 0.05) |
|---|---:|---:|---:|---:|---:|
| Fernando Alonso | 15 | 295 | 0.78 | **5** | **10** |
| Michael Schumacher | 10 | 179 | 0.73 | 3 | 5 |
| Sebastian Vettel | 14 | 272 | 0.66 | 3 | 5 |
| Max Verstappen | 9 | 176 | 0.84 | 2 | 4 |
| Nico Rosberg | 9 | 171 | 0.53 | 2 | 3 |
| Kimi Räikkönen | 11 | 207 | 0.48 | 3 | 3 |
| George Russell | 5 | 111 | 0.66 | 2 | 2 |
| Lando Norris | 6 | 128 | 0.63 | 1 | 2 |
| Lewis Hamilton | 17 | 340 | 0.62 | 2 | 2 |
| Jenson Button | 10 | 184 | 0.60 | 4 | 2 |

An interpretation guard is essential: 30 of the 92 drivers qualify on a single pairing, so raw win rates can be dominated by one partnership (for example, Pedro de la Rosa tops the unweighted list on 20 shared races). The *teams beaten* and *significant pairings* columns are therefore the credibility signal. **Alonso — 15 pairings, 295 shared races, five different teammates beaten, and 10 significant pairings — is the strongest machinery-free evidence of driver skill in the dataset.** Verstappen's 0.84 win rate across nine pairings is the strongest active-career case.

The complete leaderboard is in [`results/teammates/leaderboard.csv`](../results/teammates/leaderboard.csv).

### 6.4 Association Rules

Run A produced 73 rules, of which seven have positive outcomes; Run B produced 100 rules. The strongest rules are:

| Run | Rule | Support | Confidence | Lift |
|---|---|---|---:|---:|
| A | `form_q1 & grid_p1_3 & team_top` → win | 0.025 | 0.37 | **7.75** |
| A | `grid_p1_3 & team_top` → win | 0.025 | 0.36 | **7.53** |
| B | `grid_p1_3` → podium | 0.054 | 0.37 | 3.91 |
| B | `grid_p4_10 & pit_2 & team_mid` → top10 | 0.053 | 0.68 | 2.04 |

Two findings stand out. First, the highest-lift rules are **car and starting-position rules**: a front-row start in a top-tier car wins about 7.5 times more often than the base rate. Second, predictability is asymmetric. Rules that predict *not scoring* reach confidence 0.89–0.92, while even the best positive-outcome rule tops out near 37%. The machinery-driven back of the field is the deterministic part of Formula 1; the podium is where uncertainty — and therefore driver influence — remains.

### 6.5 Integrated Result

The integration stage combines the three lenses into the following headline:

> **Car factors dominate F1 outcomes: car features carry 74% of grouped permutation importance across the three models (driver 18%, context 8%); the strongest pure-car rule (grid_p1_3 & team_top → out_win) reaches lift 7.5, while driver form only adds 0.2 lift on top of the same car context; teammate battles independently confirm a pure-driver effect (Fernando Alonso: 10 significant pairings at p<0.05).**

---

## 7. Discussion

### 7.1 Answering the Research Question

All three independent lenses agree on the direction of the answer:

1. **Predictive split.** Car features carry 74% of grouped importance on average and 90% for race outcomes; the driver accounts for 18%.
2. **Co-occurrence.** The strongest pure-car rule reaches lift 7.53. Adding the driver's best form quartile moves it to 7.75 — a real but small increment of roughly 0.2 lift on top of an already dominant car-and-start context.
3. **Same-machinery bounds.** Teammate battles confirm that a driver-only effect exists and is measurable — Alonso's 10 significant pairings across five teams — but it operates within the car's performance envelope. It explains who wins the intra-team fight, not whether the car wins at all.
4. **Where drivers matter most.** The driver's importance share is lowest for "will it finish or score" (6–16%) and highest for "how does it end" (32%). Drivers most affect the manner of the outcome and the intra-team outcome, and least affect the car-level outcome.

The honest one-line answer is therefore: **roughly three-quarters car and one-quarter driver, with the driver's quarter concentrated in the margins the machinery cannot decide.**

### 7.2 Interpretation

The results support a layered rather than a binary view. The car is the first-order determinant because it sets the window of achievable results: a dominant car converts a wide range of driver performances into wins, while a backmarker cannot win on driver skill alone. Within that window, the driver is the decisive second-order factor: improving the probability of converting opportunity into points, avoiding or causing retirements, and beating the one person with identical equipment.

This interpretation also explains the asymmetry in predictability. It is easy to predict who will not score, because the back of the field is structurally determined by machinery. It is hard to predict who will win, because multiple drivers in competitive cars have similar probabilities and race-level randomness dominates the final step.

### 7.3 Threats to Validity

- **Era effects.** Points systems, field sizes, and reliability change across 75 seasons. The analysis mitigates this with era-normalised z-scores and a modern analysis view, but historical comparisons remain approximate.
- **Grouping grid and qualifying as "car".** Grid position and qualifying pace contain both car performance and driver skill, so assigning them wholly to the car group likely overstates the car share somewhat. The teammate leaderboard is the deliberate counterweight that isolates driver-only variation.
- **Descriptive association.** Association rules measure co-occurrence, not causation. The Run B pit bins are concurrent with the outcome and are therefore excluded from all predictive models.
- **Teammate sample size.** The eight-shared-race threshold still leaves 30 of 92 drivers with a single pairing, and the per-pairing Wilcoxon tests are not corrected for multiple comparisons across the leaderboard.
- **Predictability ceiling.** The best macro-F1 of about 0.59 and the best positive-rule confidence of about 0.37 both indicate irreducible race variance that no available feature set removes.

---

## 8. Limitations

- **Retrospective design.** The study is observational; it cannot randomise drivers across cars. The teammate analysis is the closest available natural experiment.
- **No telemetry or car-development data.** The dataset lacks aerodynamic, engine, and setup information, so "car" is proxied by team form and standings rather than measured directly.
- **Reliability and regulation changes.** Safety-car rules, tyre regulations, and reliability regimes differ substantially across eras and are only partly captured by era bands.
- **Qualifying gaps.** Qualifying-dependent features are missing before 2003; tree models tolerate this, but the logistic baseline depends more heavily on imputation.
- **Single-dataset scope.** Results are tied to the Ergast archive through 2024; the exercise would need to be refreshed with a current data source for future seasons.

---

## 9. Conclusion

Across 26,668 classified driver-races and three independent methods, the evidence converges. **The car is the first-order determinant of Formula 1 success**: car features carry 74% of predictive importance, pure-car association rules reach lift 7.5, and the structure of who does not score is largely machinery-driven. **The driver is the decisive second-order factor**: form adds a measurable but modest increment on top of car context, the driver's importance share rises to 32% for retirement causes, and teammate battles show pure skill separating Alonso from 15 different partners under identical machinery.

The data do not support either extreme — "drivers make the car" or "cars make drivers." They support a layered picture: **machinery sets the podium window; drivers decide who fills it.**

---

## 10. Reproducibility and Artifacts

### 10.1 Environment

- Python 3.12 with dependencies pinned in [`requirements.txt`](../requirements.txt).
- Core libraries: pandas, scikit-learn, mlxtend, pyarrow, Streamlit, pytest.
- Fixed random seeds for model fitting and permutation importance; clustering and rule mining are deterministic.

### 10.2 End-to-End Rebuild

```bash
# Install the pinned environment
uv pip install --python .venv/bin/python -r requirements.txt

# Rebuild all eight pipeline stages from raw CSVs
.venv/bin/python run.py --force

# Run the test suite
.venv/bin/python -m pytest -q

# Launch the interactive dashboard
.venv/bin/streamlit run dashboard/app.py
```

`run.py --force` wipes derived outputs, executes stages 01 through 08 in order, and fails fast on any non-zero exit. The pipeline stages are:

```text
archive/*.csv → 01 ingest → 02 quality → 03 master → 04 features
    → 05 classification | 06 clustering | 07 association
    → 08 integrate → dashboard / report / slides
```

### 10.3 Verification

The test suite contains 82 collected tests covering ingest schema and `\N` handling, row counts and foreign-key integrity, duplicate resolution, status-to-cause completeness, the leakage whitelist, first-race form backfilling, cross-validation season disjointness, rule vocabulary, teammate thresholds, dashboard smoke behaviour, and deliverable structure.

### 10.4 Artifact Map

| Path | Contents |
|---|---|
| [`data/features/v1/`](../data/features/v1/) | Versioned, leak-safe feature tables |
| [`results/classification/`](../results/classification/) | Metrics, grouped importance, confusion matrices |
| [`results/clustering/`](../results/clustering/) | Labels, `eps` sweep, PCA projection |
| [`results/teammates/`](../results/teammates/) | Teammate leaderboard |
| [`results/association/`](../results/association/) | Rules for Run A and Run B, lift plot |
| [`results/integration.md`](../results/integration.md) | Integrated headline and cross-analysis table |
| [`dashboard/app.py`](../dashboard/app.py) | Six-tab Streamlit dashboard |
| [`docs/`](../docs/) | Architecture, data quality log, feature spec, method notes |
| [`slides/`](../slides/) | Presentation deck |

---

## 11. References

1. Ergast Developer API. *Formula One World Championship Data, 1950–2024.* https://ergast.com/mrd/
2. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
5. Fisher, A., Rudin, C., & Dominici, F. (2019). All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. *Journal of Machine Learning Research*, 20(177), 1–81.
6. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. *Proceedings of the 2nd International Conference on Knowledge Discovery and Data Mining*, 226–231.
7. Agrawal, R., & Srikant, R. (1994). Fast Algorithms for Mining Association Rules. *Proceedings of the 20th International Conference on Very Large Data Bases*, 487–499.
8. Raschka, S. (2018). MLxtend: Providing Machine Learning and Data Science Utilities and Extensions to Python's Scientific Computing Stack. *Journal of Open Source Software*, 3(24), 638.
9. Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 80–83.
10. Streamlit. *Streamlit Documentation.* https://docs.streamlit.io

---

## Appendix A: Feature Summary

The `driver_race` table uses `groupby` plus `shift(1)` semantics throughout, so a race's own outcome never contributes to its own feature row.

| Column | Grain | Definition | Pre-race? |
|---|---|---|---|
| `grid` | race | Starting position; `0` → NaN | Yes |
| `pit_lane_start` | race | Raw `grid == 0` flag | Yes |
| `grid_tier` | race | `p1_3` / `p4_10` / `p11p` / `unknown` | Yes |
| `qual_pos` | race | Qualifying position; NaN pre-1996, sparse to 2002 | Yes |
| `qual_q1_s`–`qual_q3_s` | race | Qualifying lap times in seconds | Yes |
| `constructor_form` | constructor | Mean finish position over the team's prior five races, shifted | Yes |
| `constructor_standings_pts_entering` | constructor | Championship points before the current race; resets at round 1 | Yes |
| `team_tier` | race | `top` (≤ 6), `mid` (≤ 12), `back` (> 12), `unknown` | Yes |
| `driver_form_pct` | driver | Mean finishing-percentile over the driver's prior five races | Yes |
| `driver_starts_entering` | driver | Prior race starts; 0 on debut | Yes |
| `age_entering` | driver | Age in years at the race date | Yes |
| `era_band` | race | `1950-1993` / `1994-2010` / `2011+` | Yes |
| `year`, `round`, `circuit_id`, `circuit_alt` | race | Calendar and circuit context | Yes |

**Labels (never features):** `finish_tier`, `is_dnf`, `dnf_cause`.

Profile tables add era-normalised z-scores for win, podium, top-10, DNF, qualifying-beat, position-gain, and position-variability measures. Teammate pairs add shared-race counts, battle win rates, points difference, and Wilcoxon *p*-values.

---

## Appendix B: Key Decisions

| Decision | Value | Rationale |
|---|---|---|
| Era strategy | Full core 1950+; modern 1996+; pit view 2011+ | Matches actual coverage of each table |
| Master row count | 26,668 after duplicate resolution | One best classified entry per driver-race |
| DNF definition | Status not in {Finished, +N Laps, Classified} | `+N Laps` statuses are finishers |
| Finish tiers | win / podium / top10 / none by `positionOrder` | Era-independent |
| Validation | Season-blocked CV, five expanding folds, one-season gap | Prevents leakage from serially correlated form |
| Importance groups | car / driver / context | Directly answers the research question |
| Clustering | DBSCAN, `min_samples = 5`, `eps` by k-distance knee | Auditable parameter choice |
| Teammate threshold | At least eight shared races, five classified, five qualifying | Small-sample guard |
| Association thresholds | Support 0.02 (A) / 0.05 (B), confidence 0.35, lift 1.2 | Positive outcomes are structurally rare; amended with evidence |
| Leakage | Pre-race whitelist enforced by `assert_leak_free()` | Post-race data may be labels or metrics, never features |
| Dashboard | Streamlit, reads committed results only | Reproducible demonstration without recomputation |

---

*This report is generated from committed analysis artifacts and is fully reproducible via `python run.py --force` followed by `python -m pytest -q`.*
