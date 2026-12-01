# Regression REAL — Stage 2 report

Regression Study 0, the 25-dataset exploratory feasibility study, is unchanged. Its code, pickles, and cluster checkout stay at commit `db11bf650443d72209723e7607b341c2571a8161` on `cursor/regression-epsilon-study1-1542`. This report is new work on `cursor/regression-stage2-verify-1542`, branched from that commit. No new cluster simulation was submitted.

The scientific question was whether near-optimal structural multiplicity is a useful one-step acquisition signal beyond the variability of bootstrap empirical risk minimization. On the exact four-atom problem below, it is not. Uniform UNREAL is the best of the three primary rules in 3 of 30 depth-and-population designs at epsilon 0, and in all three the margin over bootstrap ERM is in the fourth decimal or smaller. Enlarging epsilon grows committees and does not change a single selected query.

## 1. Verified objective and source references

PySORTD commit `d987ddfa9b0e019a7995d1b1613c22da32410d75`. The regression task is cost-complex regression.

The quantity minimized is a sum of squared errors plus a complexity penalty. It is not MSE and not a normalized SSE. With `leaf_penalty = true` the penalty equals λ times SST times the number of leaves.

SST is the weighted total sum of squares around the mean,

`SST = Σ y² − (Σ y)² / n`.

`PreprocessTrainData` stores that quantity as `cost_complexity_norm_coef` and sets `branching_cost = λ * SST` (`src/tasks/regression/cost_complex_regression.cpp`, lines 86–89). `normalize_scale` is hard-coded to 1 at line 46, so the SST scaling always runs. Equal feature vectors are merged and their weights are summed (lines 107–147).

A leaf predicts one number, the weighted mean (`SolveLeafNode`, lines 197–206; `GetLabel`, lines 254–256). The squared error of that leaf is `Σ y² − (Σ y)² / weight`. The Python binding puts every regression row in a single label bucket (`src/bindings.cpp`, lines 60–74), so the terminal solver’s label loop runs once. Alternative leaf constants are not enumerated. Each enumerated structure receives that one optimized mean per leaf.

The penalty accounting is:

- A depth-0 leaf, the constant model, pays one `branching_cost` (`SolveLeafNode`, lines 200–203).
- A depth-0 split pays `2 * branching_cost`, and every deeper split pays `1 * branching_cost` (`include/tasks/regression/cost_complex_regression.h`, lines 75–79).

Those two rules charge λ·SST once per leaf. `use_weights` is true (header line 48), so a bootstrap weight changes both the SSE, through the weighted means, and the SST that scales the penalty. The objective is data-dependent under resampling for both reasons.

The Rashomon acceptance rule is

`solver_objective_bound = (1 + rashomon_multiplier) * optimal_solver_objective`

(`src/solver/solver.cpp`, lines 235–236 and 1218; parameter text in `src/solver/define_parameters.cpp`, lines 216–223). The C++ default multiplier is 0.2. The Python `SORTDRegressor` default is 1.0. The regression lower-bound parameter defaults to `"kmeans"` in Python and `"equivalent"` in C++. That bound changes the search, not the objective formula.

`fit_result.score()` is not this objective. `ComputeTrainTestScore` divides by the training weight (header line 109). `GetTestBranchingCosts` returns 0 (header line 74), so a split tree’s stored score equals SSE/n. `GetTestLeafCosts` still charges the depth-0 leaf penalty, so the constant model’s score is `(SSE + λ·SST) / n`. On the balanced four-point sample the optimal tree has SSE 0 and objective 2.7; the installed solver’s `score()` is 0.0. The independent objective used in the tests is `SSE + λ·SST·n_leaves`, checked in `src/tests/test_stage2.py` and against the solver in `experiments/study3_regression/stage2/output/pysortd_audit.json`.

Study 0’s Gibbs weights recompute `(SSE + λ·SST·n_leaves) / n` in `PySORTDRegressorWrapper.get_ensemble_losses` (`src/utils/models.py`, lines 506–526). Dividing by n preserves the ranking at a fixed sample size. That historical path was not edited.

## 2. Enumeration completeness and uniqueness

A unique structure, in the exact experiment, is a rooted binary tree of feature tests. The left child is feature value 0 and the right child is feature value 1. A feature is not reused on a path. Each leaf carries its fitted mean. A unique predictive model is the length-4 prediction vector on the atoms `((0,0), (0,1), (1,0), (1,1))`, rounded to `1e-8`.

`ignore_trivial_extensions` drops a split whose two children are leaves with means within `SOLUTION_PRECISION = 1e-4` (`include/base.h`, line 51; `src/rashomon/split_tracker.cpp`, lines 93–95; `src/rashomon/rashomon_terminal_solver.cpp`, lines 482–486). On the balanced sample with the flag off, PySORTD returns five trees at epsilon 1. Two of them split the two `X1 = 0` rows, both labeled −2, and they duplicate the predictions of a simpler tree. With the flag on, those two disappear and three trees remain. The independent enumerator matches both counts and every prediction signature.

On that same sample the three retained trees are the depth-2 tree that equals `m(x)`, the saturated four-leaf tree with the same predictions, and the depth-1 split on `X1`. Structure count equals signature count once trivial splits are removed. The kept four-leaf tree is not predictively new.

The completeness flags do not certify a complete set.

- `is_proven_optimal` is assigned from `stopwatch.IsWithinTimeLimit()` after the optimal search (`solver.cpp`, line 217).
- `is_complete_enumaration` is assigned from the same clock check after `ConstructRashomonSet` (`solver.cpp`, line 250). It does not read `is_exhausted`.
- The stopwatch uses `time(nullptr)` and `difftime` (`include/utils/stopwatch.h`, lines 14–30), so its resolution is one second. sklearn also rejects `time_limit = 0`.

`ConstructRashomonSet` adds `GetNumSolutions()` for a whole bundle and only then compares the total with `max_num_trees` (`solver.cpp`, lines 1283–1286). A bundle can jump past the cap, and `is_exhausted` is then false.

Measured on the installed solver, recorded in `output/pysortd_audit.json`:

| Probe | Returned size | `is_optimal` | `is_complete_enumaration` | `is_exhausted` |
|---|---:|---|---|---|
| 4 binary rows, epsilon 1, cap 1, 2, or 3 | exactly the cap | true | true | false |
| 40×8 binary, depth 3, epsilon 1, cap 5 | 8 | true | true | false |
| 40×8 binary, depth 3, time limit `1e-4` or 30 | 5024 in about 0.007 s | true | true | true |
| 40×8 binary, depth 4, time limit 1 | 6,860,928 in 0.79 s | true | false | false |

The sub-second limit does not bind, because the clock has not ticked. The one-second limit does bind, and the optimal-search flag can still be true because the optimum was found before the tick. A capped fit can report a complete enumeration while `is_exhausted` is false. Study 0 pickles do not store either flag, so none of those fits can be certified from the saved files.

The independent enumerator reproduced every PySORTD prediction signature on the audited two-feature fits: counts `(1,1,1,1)` at epsilon 0, 0.1, 0.5, and 1, with and without trivial splits, and counts `(3,0,1,0)` at epsilon 1. The exact experiment therefore uses that enumerator and is a comparison against PySORTD on those instances. Solver tree text `[0,[-2],[1,[1],[3]]]` matches the structure `[0 leaf | [1 leaf | leaf]]`.

## 3. Confirmed implementation findings and what changed

Historical Study 0 and Study 1 code paths were left in place.

**Epsilon.** `rashomon_multiplier_from_adder` (`src/utils/calibration.py`, lines 11–21) returns `(loss + adder) / max(loss, 1e-6)`. Study 0 and Study 1 both store adder 0 (`experiments/study3_regression/master_config.py`, line 26; `experiments/study1_active_learning/master_config.py`). For a positive loss that quotient is 1.0, and `run_experiment.py` passes it to the solver as `rashomon_multiplier` (lines 171–181). The solver, now verified, treats 1.0 as the ε in `(1 + ε) · best`, so the bound is twice the optimal objective. Classification outputs were not modified and are not declared wrong as published numbers. The mapping from the stored adder to the solver argument is verified. The stage 2 experiment passes epsilon directly and uses `bound = (1 + epsilon) * optimal`. Committees are nested because the test is a threshold on the same objectives. Epsilon 0 keeps only trees at the optimal objective. Epsilon 0.1, 1, and the intermediate grid are the same rule with a wider threshold.

**Passive sampling.** `PassiveSelector.select` calls `DataFrame.sample(..., random_state=self.random_state)` on every query (`src/utils/query_strategies.py`, lines 46–54). The seed is fixed, so the same candidate frame returns the same row. That class was not edited. The stage 2 rule shuffles the eligible atom ids once with a persistent generator and then draws without replacement (`PersistentPermutation`). Both behaviors have unit tests.

**`max_features` for the p = d forest.** Study 0 writes `max_features: 1.0` as a float (`master_config.py`, line 177). `parse_additional_args` keeps a decimal string as `float` and an integer string as `int` (`run_experiment.py`, lines 86–98). On scikit-learn 1.9, a two-column `RandomForestRegressor(max_features=1.0)` fits trees with `max_features_ == 2`. The integer `max_features=1` fits trees with `max_features_ == 1`. The cluster environment is scikit-learn 1.7.2; the type in the config and the parser were checked in this repository, and the forest resolution was checked locally. M2’s integer `max_features=3` is a different setting. This forest remains a practical comparator. The new baseline is the exact conditional law of the tie-broken global penalized ERM.

**Solver diagnostics.** Every stage 2 PySORTD fit in the audit stores size, materialized count, `is_optimal`, `is_complete_enumaration`, `is_exhausted`, `score()`, and wall time. The exact experiment does not call PySORTD per state, because the enumerator matched on the audited instances. Its per-state record is the objective, the committee, the signatures, the bootstrap masses, the query, and the post-query risk.

## 4. Exact experimental specification

Atoms and responses:

| Atom | `(X1, X2)` | `m(x)` |
|---|---|---:|
| 0 | (0, 0) | −2 |
| 1 | (0, 1) | −2 |
| 2 | (1, 0) | 1 |
| 3 | (1, 1) | 3 |

`X1` and `X2` are the features. There is no noise and no quantile discretization. Depths are 1 and 2. Depth 2 can represent `m`. Depth 1 cannot: the best depth-1 tree on one row of each atom is the `X1` split, with SSE 2, predicting 2 on both `X1 = 1` atoms.

Primary penalty: λ = 0.05. On one row of each atom, SST = 18. The constant model has objective 18.9. The `X1` split has objective 3.8. The saturated four-leaf tree has objective 3.6. The tree `[0 leaf | [1 leaf | leaf]]` has SSE 0 and objective 2.7, and it is the unique optimum. The next structures enter at epsilon 1/3 and about 0.407, inside the prespecified grid. λ = 0.01, run on the uniform design at n = 4 and depth 2, leaves the one-step risks unchanged and only changes how large the committee is at epsilon 1.

Initial samples have size 4, 6, or 8 and are multinomial counts of the four atoms. An atom is eligible when its count is 0. In this noiseless problem that excludes an input that has already been seen. A later noisy experiment has to separate a repeated input from an observation id. A state with no eligible atom contributes to `no_query_probability` and is left out of the risk average.

Tie breaks are deterministic. The scored predictor is the minimum objective, then fewer leaves, then a fixed structure order. The query is the maximum score, then the smallest atom index. Equal scores are common, and the index rule changes the risk: under `mass_on_11` at n = 4 and depth 2, the probability of an UNREAL tie whose tied atoms have different post-query risks is 0.593.

The three primary rules, all scored with the same tie-broken optimum:

1. Uniform UNREAL. Predictive variance of the epsilon committee at each eligible atom.
2. Exact bootstrap ERM. Each bootstrap draw is a multinomial count of the observed atoms. The winner is the tie-broken penalized optimum. The score is the variance of that conditional mixture. Atoms absent from the sample stay absent.
3. Uniform passive. The reported risk is the mean post-query risk over eligible atoms, which is the expectation of a uniform draw.

The oracle diagnostic retrains after each eligible query and ranks atoms by the resulting population squared error. It is not an acquisition method. Population risk is `Σ_x P(x) (prediction(x) − m(x))²`.

Epsilon grid: 0, 0.01, 0.05, 0.10, 0.20, 0.50, 1. Critical epsilons are recorded per audited count vector. Evaluation probabilities `P` and sampling probabilities `Q` are separate arguments. The main grid uses `Q = P`. One extra design evaluates `mass_on_00` and samples from the uniform distribution.

Populations, as `(P00, P01, P10, P11)`: uniform `(0.25, 0.25, 0.25, 0.25)`; `mass_on_00` `(0.7, 0.1, 0.1, 0.1)`; `mass_on_11` `(0.1, 0.1, 0.1, 0.7)`; `mass_on_x1_0` `(0.4, 0.4, 0.1, 0.1)`; `mass_on_x1_1` `(0.15, 0.15, 0.35, 0.35)`. These were chosen as representative shapes, not by searching for a population on which UNREAL wins.

The averages below are conditional on the initial count having at least one unseen atom. `no_query_probability` is the complementary multinomial mass. That is the unconditional statement the experiment can make: with that probability there is no legal query, and otherwise the risk is the weighted average.

## 5. One-step risk

Depth 2, λ = 0.05, epsilon 0, `Q = P`. Risk is population squared error after one query and a refit.

| Population | n | UNREAL | Bootstrap ERM | Passive | Oracle query | P(no query) |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 4 | 0.3836 | 0.3147 | 0.2414 | 0.0776 | 0.094 |
| uniform | 6 | 0.1297 | 0.0966 | 0.0789 | 0.0260 | 0.381 |
| uniform | 8 | 0.0522 | 0.0373 | 0.0314 | 0.0104 | 0.623 |
| mass_on_00 | 4 | 1.0386 | 0.9266 | 0.4811 | 0.1667 | 0.017 |
| mass_on_00 | 6 | 0.6192 | 0.5010 | 0.3027 | 0.1132 | 0.074 |
| mass_on_00 | 8 | 0.3880 | 0.2856 | 0.1996 | 0.0793 | 0.154 |
| mass_on_11 | 4 | 0.2515 | 0.2469 | 0.4188 | 0.0986 | 0.017 |
| mass_on_11 | 6 | 0.1762 | 0.1754 | 0.2406 | 0.0508 | 0.074 |
| mass_on_11 | 8 | 0.1315 | 0.1312 | 0.1475 | 0.0273 | 0.154 |
| mass_on_x1_0 | 4 | 0.3914 | 0.3488 | 0.2552 | 0.1705 | 0.038 |
| mass_on_x1_0 | 6 | 0.1761 | 0.1571 | 0.1456 | 0.1249 | 0.160 |
| mass_on_x1_0 | 8 | 0.1070 | 0.1002 | 0.0997 | 0.0942 | 0.288 |
| mass_on_x1_1 | 4 | 0.3503 | 0.3220 | 0.2415 | 0.0571 | 0.066 |
| mass_on_x1_1 | 6 | 0.1148 | 0.1064 | 0.0678 | 0.0085 | 0.272 |
| mass_on_x1_1 | 8 | 0.0398 | 0.0375 | 0.0216 | 0.0013 | 0.464 |

Passive has the lowest risk in 12 of these 15 designs. Bootstrap has the lowest in the three `mass_on_11` designs. UNREAL has the lowest in none. Counting the seven epsilons as separate cells does not change the ranking, because the risks do not move: 84 cells favor passive, 21 favor bootstrap, and 0 favor UNREAL.

The oracle column is well below all three rules. The acquisition comparison is not a tie at the information limit.

Depth 1 cannot represent `m`, and the ranking is different. At epsilon 0, passive is best in 12 of 15 designs. UNREAL is best in the three `mass_on_11` designs, by a very small margin over bootstrap and a large margin over passive:

| n | UNREAL | Bootstrap | Passive | Oracle |
|---:|---:|---:|---:|---:|
| 4 | 0.47640358 | 0.47705452 | 0.718213 | 0.464877 |
| 6 | 0.41731427 | 0.41741678 | 0.538169 | 0.404777 |
| 8 | 0.42646074 | 0.42646118 | 0.471977 | 0.381172 |

At n = 8 the UNREAL–bootstrap gap is about `4 × 10⁻⁷`. This is a real ranking on this population and depth, and it is not evidence of a practically distinct acquisition signal.

The `Q ≠ P` design (evaluate `mass_on_00`, sample uniform, n = 4, depth 2) has the same ordering at every epsilon: UNREAL 0.1534, bootstrap 0.1259, passive 0.1121.

λ = 0.01 on uniform, n = 4, depth 2 reproduces the λ = 0.05 risks exactly at epsilon 0 and at epsilon 1. The mean committee size at epsilon 1 is 1.74 rather than 1.95.

Full precision is in `experiments/study3_regression/stage2/output/exact_summary.json`. The flat risk curves are `risk_vs_epsilon.png`. Oracle-match probabilities are `oracle_match_vs_epsilon.png`.

## 6. Epsilon, committees, and acquisition

On every population, both depths, and n in {4, 6, 8}, raising epsilon along the grid never changes the UNREAL query and never changes its one-step risk. Committees do grow. Under the uniform design at depth 2, the number of count vectors whose committee grows is 10 at n = 4, 34 at n = 6, and 72 at n = 8. Mean committee size on the uniform depth-2 design goes from 1.43 at epsilon 0 to 1.95 at epsilon 1 when n = 4. Unique-signature variance never selects a different atom from multiplicity-weighted variance (`variance_changes_query` is 0 on every averaged design).

The balanced sample has no eligible atom, so it is a committee example rather than a query example. Its critical epsilons, λ = 0.05, are:

| Epsilon | Objective | Leaves | Predictions | Structure |
|---:|---:|---:|---|---|
| 0 | 2.7 | 3 | (−2, −2, 1, 3) | `[0 leaf \| [1 leaf \| leaf]]` |
| 0.333 | 3.6 | 4 | (−2, −2, 1, 3) | saturated, root on `X2` |
| 0.407 | 3.8 | 2 | (−2, −2, 2, 2) | `[0 leaf \| leaf]` |
| 1.667 | 7.2 | 3 | (−0.5, −2, −0.5, 3) | `[1 leaf \| [0 leaf \| leaf]]` |
| 6.000 | 18.9 | 1 | (0, 0, 0, 0) | constant |

Epsilon 0 returns only the optimum. Epsilon 0.1 still returns only the optimum. Epsilon 0.5 and 1 return the first three structures. The installed solver returns the same three prediction signatures. The sets are nested. The four-leaf tree copies the optimum’s predictions, so it cannot move a variance.

Count vector `(2, 1, 1, 0)` has one eligible atom, atom 3. Every method queries it and the post-query risk is 0. At epsilon 0.5 a second tree enters. The query cannot change.

## 7. Successes and failures

**Bootstrap selects the informative query, and UNREAL does not, because the committee variance is zero.** Counts `(3, 0, 1, 0)`: three copies of `(0,0)` and one `(1,0)`. The only legal depth-2 optimum until epsilon 9.5 is the `X1` split, predicting `(−2, −2, 1, 1)`, objective 0.675. Eligible atoms are 1 and 3. Both have UNREAL variance 0, so the smallest index selects atom 1, whose label −2 is already implied by the three `(0,0)` rows. The refit still predicts atom 3 as 1, and population risk stays 1. Bootstrap variance is about 1.95 on atoms 2 and 3 and about 0.04 on atoms 0 and 1, because resamples that drop the single `(1,0)` row change the ERM. Bootstrap queries atom 3, the refit predicts `(−2, −2, 1, 3)`, and risk is 0. Passive averages the two risks and scores 0.5.

**High variance is shared by a useful atom and a useless atom, and the tie-break keeps the useless one.** Counts `(0, 3, 1, 0)`, already at epsilon 0. Two trees tie at objective 0.675: the `X1` split predicts `(−2, −2, 1, 1)`, and the `X2` split predicts `(1, −2, 1, −2)`. They disagree on atoms 0 and 3, each with variance 2.25. The index rule queries atom 0. Post-query risk stays 1. Querying atom 3 recovers `m` and risk 0. Bootstrap’s variance is concentrated on atom 3, and bootstrap recovers `m`. The same pattern appears for `(3, 0, 0, 1)`: both missing atoms have UNREAL variance 6.25, the index rule queries the extra copy of −2 (risk stays 1), and bootstrap queries `(1,0)` (risk 0). At n = 8, depth 2, epsilon 0, and uniform `P`, 14 count vectors have positive UNREAL variance on the chosen atom and still miss the oracle query.

**The smallest-index rule queries a duplicate label when every score is zero.** Counts `(4, 0, 0, 0)`. The only model is the constant −2, objective 0, pre-query risk 8.5. UNREAL and bootstrap both query atom 1 and the risk stays 8.5. The oracle queries atom 2 and the risk falls to 1. Passive, averaging atoms 1, 2, and 3, has risk 3.5. Querying another copy of −2 does not introduce the `X1 = 1` response.

**Every method agrees, for two different reasons.** Counts `(2, 2, 0, 0)`: both observed labels are −2, the constant model is optimal, and both missing atoms have post-query risk 1. Counts `(2, 1, 1, 0)`: the only missing atom is `(1,1)`, everyone queries it, and risk is 0.

**Larger epsilon neither helps nor harms acquisition on this grid.** It adds trees. On the uniform depth-2 states it never changes the argmax of the variance, once the index tie-break is fixed. The averaged risks in section 5 are therefore the same at epsilon 0 and at epsilon 1.

**A narrow UNREAL success.** Depth 1, `mass_on_11`, all three sample sizes. UNREAL beats bootstrap by less than `0.001` and beats passive by a wide margin. Depth 2 on that same population reverses the first comparison: bootstrap is slightly better than UNREAL, and both beat passive. Matching the oracle query more often is also not the same as lower risk. On `mass_on_x1_1`, n = 6, depth 2, UNREAL’s oracle-match probability is 0.924 and bootstrap’s is 0.877, while the risks are 0.1148 and 0.1064. The mismatches are not exchangeable.

**Passive wins the uniform design** because a large fraction of UNREAL states have a unique optimum, hence zero variance, and the index rule then spends the query on the lowest atom id. That atom is often another copy of a label the fit already has.

## 8. Reanalysis of Study 0

Existing pickles only, from `results/study3_regression/regression_predictor` on the cluster. Nothing was rewritten. A horizon of k additional labels is `rmse_history[k]`. Index 0 is the fit on the initial 20 rows. The paired difference is UNREAL RMSE minus the baseline RMSE, so a negative value favors UNREAL. The interval is a Student t interval on the per-seed differences, using the critical value at `n − 1` degrees of freedom. A pair is eligible when both files exist. It is observed when both histories reach the horizon. Seeds are not required to have finished every method or the whole pool.

There are 25 datasets and 25 seeds, 625 files per method. Airfoil and seoul-bike were not in the submitted set.

| Method | Files read | Missing | Unreadable | Full curves | Reach 10 | Reach 20 | Reach 50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 Random | 602 | 23 | 0 | 595 | 599 | 598 | 597 |
| M3 RF-QBC sqrt | 602 | 23 | 0 | 595 | 601 | 596 | 595 |
| M4 RF-QBC `max_features=1.0` | 602 | 23 | 0 | 586 | 598 | 594 | 587 |
| M5 UNREAL | 578 | 47 | 0 | 386 | 544 | 530 | 480 |

UNREAL is missing more often, and its curves stop early more often. Those failures were timeouts and memory limits in Study 0. The pairs that reach horizon 50 are the runs that finished. The averages are available-case estimates. They are not an unconditional performance claim.

Across the 25 datasets, how many have a negative mean paired difference, and how many have a 95% interval entirely below or entirely above zero:

| Horizon | Baseline | Mean difference negative | Interval favors UNREAL | Interval favors baseline | Observed pairs |
|---:|---|---:|---:|---:|---:|
| 10 | Random | 21 | 9 | 0 | 542 |
| 10 | RF sqrt | 15 | 4 | 2 | 544 |
| 10 | RF `max_features=1.0` | 17 | 8 | 0 | 543 |
| 20 | Random | 22 | 14 | 0 | 528 |
| 20 | RF sqrt | 17 | 5 | 2 | 529 |
| 20 | RF `max_features=1.0` | 21 | 2 | 0 | 528 |
| 50 | Random | 21 | 10 | 0 | 479 |
| 50 | RF sqrt | 17 | 4 | 3 | 479 |
| 50 | RF `max_features=1.0` | 16 | 6 | 1 | 478 |

Every dataset has at least two observed pairs at each of these horizons, so each dataset contributes an interval. RMSE is not on a common scale: the airquality mean difference versus random at 20 labels is about −3.9, and the synthetic baseline difference is about −0.14. A median of those means would mix units. The sign counts are the cross-dataset summary. Per-dataset means, intervals, and pair counts are in `output/study0_reanalysis.json`.

Two synthetic examples at 20 labels versus random, negative favoring UNREAL: `Synthetic_Regression_Phi_05`, 25 pairs, mean −0.218, interval (−0.330, −0.106); `Synthetic_Regression_Alpha_100`, 18 pairs, mean −0.021, interval (−0.087, 0.046). The second interval covers zero, and 7 of 25 UNREAL files for that design do not reach the horizon.

The pickles do not store predictions, test indices, or the solver’s optimality and completeness flags. The synthetic excess risk against `m(x)` cannot be reconstructed. Every Study 0 fit is uncertified. The historical hyperparameters and output files were not repaired.

## 9. Commands and tests

From this repository, with the stage 2 dependencies installed:

```bash
python3 -m pytest src/tests/test_stage2.py -q
python3 -m experiments.study3_regression.stage2.run_exact
```

`pytest` reports 10 passed. The tests cover the SST penalty, the epsilon 0 committee and nesting, the four-leaf tree entering between epsilon 0.2 and 0.5, the depth-1 optimum, the multinomial bootstrap masses, the persistent permutation, the historical reseeded `DataFrame.sample`, the float-versus-int parsing of `max_features`, and the oracle ranking on counts `(3,0,1,0)`. `run_exact` rewrites `output/exact_summary.json`, `output/risk_vs_epsilon.png`, and `output/oracle_match_vs_epsilon.png`.

The solver comparison has to run where PySORTD `d987ddfa` is installed. On the cluster virtualenv that is:

```bash
export LD_LIBRARY_PATH=/sw/ebpkgs/software/Python/3.10.8-GCCcore-12.2.0/lib
export PYTHONPATH=/tmp/stage2src
/homes/simondn/RAL-regression/.RAL_CL/bin/python \
  experiments/study3_regression/stage2/pysortd_audit.py /tmp/pysortd_audit.json
```

The copy committed here is `experiments/study3_regression/stage2/output/pysortd_audit.json`. It reports 0 signature mismatches. sklearn 1.6+ removed `BaseEstimator._validate_data`; the audit applies the same patch Study 0 already uses in `src/utils/models.py`, and it does not edit that file.

The Study 0 reanalysis also runs on the cluster, because the pickles are there. `PYTHONPATH` must contain the repository so `SimulationResult` unpickles:

```bash
export LD_LIBRARY_PATH=/sw/ebpkgs/software/Python/3.10.8-GCCcore-12.2.0/lib
export PYTHONPATH=/homes/simondn/RAL-regression
cd /homes/simondn/RAL-regression
.RAL_CL/bin/python /tmp/reanalyze_study0.py \
  --results results/study3_regression/regression_predictor \
  --data src/data \
  --output /tmp/study0_reanalysis.json
```

The committed copy is `output/study0_reanalysis.json`. An earlier run without `PYTHONPATH` marked every curve unreadable. That file was replaced after the import fix. The script reads pickles and writes a new JSON. It does not write into `results/`.

## 10. Proposed next scientific steps

The 25-dataset grid should stay as Study 0. This exact problem is a counterexample to the hope that a larger Rashomon set improves one-step squared-error risk, and a counterexample to uniform structural variance beating bootstrap ERM or passive sampling. The usual committee here is a singleton. When two optimal trees do disagree, they often disagree symmetrically on a useful atom and a duplicate label, and the index tie-break keeps the duplicate.

A next exact experiment should be a problem in which several near-optimal trees disagree on different unseen atoms at a small epsilon, with unequal variance. Additive noise, or one more binary feature, can do that while the structure set is still enumerable. The same three rules, the same penalized ERM predictor, and the same oracle diagnostic should be kept. Gibbs weighting stays deferred until that uniform comparison is no longer dominated by empty committees and tie-breaks.

Future solver fits should store `is_optimal`, `is_exhausted`, the returned size, the cap, and the time limit beside the predictions. `is_complete_enumaration` can be stored as the raw flag and should not be read as a certificate. The classification adder conversion is now a verified solver fact; any decision to rerun or relabel those studies belongs to the supervisor, and this stage did not change them.
