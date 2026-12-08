# Method note — Association rules (analysis 3)

**Stage:** `pipeline/07_association.py` · **Module:** `src/f1dm/rules.py` · **Outputs:** `results/association/{rules_run_a.csv, rules_run_b.csv, top_rules.png, summary.json}`

## Transactions

One transaction = one driver-race, encoded as **one item per dimension** (enforced by tests):

| dimension | items |
|---|---|
| grid tier | `grid_p1_3`, `grid_p4_10`, `grid_p11p`, `grid_unknown` |
| team tier | `team_top` (two-car avg finish ≤ 6), `team_mid`, `team_back`, `team_unknown` |
| era band | `era_1950_1993`, `era_1994_2010`, `era_2011plus` |
| driver form | `form_q1` (best recent quartile) … `form_q4` (worst); null form → no item |
| pit bin (Run B) | `pit_le1`, `pit_2`, `pit_3plus` — **descriptive only, concurrent with the race** |
| consequent | exactly one of `out_win`, `out_podium`, `out_top10`, `out_none` |

The item set is a declared vocabulary (`ITEM_VOCABULARY`); the builder raises if any generated item falls outside it, and `out_*` items are never allowed in an antecedent.

## Runs and thresholds (amended 2026-11-27)

| | Run A | Run B |
|---|---|---|
| rows | 11,496 (1996+) | 5,980 (2011+) |
| min_support | **0.02** | **0.05** (B = 2×A, plan's relative structure) |
| min_confidence | **0.35** | 0.35 |
| min_lift | 1.2 | 1.2 |
| rules found | **73** → top 30 written | **100** → top 30 written |

**Why the amendment (documented per decision protocol):** the plan originally locked confidence ≥ 0.6. Under a 4-way outcome split the base rates are `out_win` 0.047 and `out_podium` 0.095; the strongest possible antecedent (`grid_p1_3 & team_top`, n=817) reaches only conf 0.356 for a win and 0.366 for a podium — so **no positive-outcome rule could ever pass 0.6**, and the inventory collapsed to 29/31 majority-class `out_none` rules. Support floors were lowered proportionally for the same reason: the joint itemset `{grid_p1_3, team_top, out_win}` has support 0.025, below the original 0.05 floor. At the revised thresholds every filtered rule still clears lift ≥ 1.2, i.e. it beats its base rate by ≥ 20%.

The plan's original test `|Run A| > |Run B|` was also factually wrong: Run B's pit dimension adds itemsets (36 > 31 at the original thresholds). Replaced by substantive invariants (both runs non-empty; Run A must contain win/podium rules at lift ≥ 3).

## Results

**Run A — all 73 rules by consequent:** `out_top10` 13, `out_none` 10, `out_podium` 5, `out_win` 2 (top 30 written; **7 positive-outcome rules**).

| # | antecedent → consequent | support | conf | lift |
|---|---|---|---|---|
| 1 | `form_q1 & grid_p1_3 & team_top` → **win** | 0.025 | 0.37 | **7.75** |
| 2 | `grid_p1_3 & team_top` → **win** | 0.025 | 0.36 | **7.53** |
| 3 | `era_2011plus & form_q1 & grid_p1_3` → podium | 0.022 | 0.38 | 4.01 |
| 4 | `era_2011plus & grid_p1_3` → podium | 0.028 | 0.37 | 3.95 |
| 5 | `grid_p1_3 & team_top` → podium | 0.026 | 0.37 | 3.87 |

**Reading for the RQ:** the highest-lift rules are **car-position rules** — a front-row start in a top-tier car wins 7.5× more often than base rate (conf 0.36 vs base 0.047). Driver form adds on top: adding `form_q1` lifts win-conf from 0.356 → 0.367 (rule 1 vs 2). Note the asymmetry honestly: even the best car/start antecedent only reaches ~37% confidence for any single positive outcome — F1 outcomes are never determined by context alone, and 63% of those rows still end outside P1-3. Meanwhile `out_none` rules reach conf 0.89–0.92: *who does not score* is far more predictable than who wins — the predictable part of F1 is the machinery-driven back of the field.

**Run B — 100 rules:** `out_none` 16, `out_top10` 12, `out_podium` 2 (top 30 written). Top non-trivial rules: `grid_p4_10 & pit_2 & team_mid → out_top10` (conf 0.68, lift 2.04) and `grid_p1_3 → out_podium` (conf 0.37, lift 3.91). Pit bins behave descriptively as expected (a 2-stop mid-grid race is a clean-air race → top-10). **Run B rules are labeled descriptive-not-predictive**: pit-stop count is concurrent with the race result and is banned as a feature everywhere else by the leakage policy.

**Guardrails:** rules are associations, not causal effects; support floors are stated above; every CSV carries support/confidence/lift so readers can apply their own bar; `top_rules.png` shows the lift ranking with the 1.2 filter line.
