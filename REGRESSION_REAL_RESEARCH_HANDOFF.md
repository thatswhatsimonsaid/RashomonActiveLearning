# REGRESSION_REAL_RESEARCH_HANDOFF.md

Audit date: Tuesday, December 1, 2026, 1:10 PM Pacific. No experimental code was changed. No jobs were cancelled. The queue was already empty.

This document reconstructs the algorithm from the code that produced the regression runs. That code is on the statistics cluster at `/homes/simondn/RAL-regression`, branch `cursor/regression-epsilon-study1-1542`, commit `db11bf6` (`Rerun every regression dataset with Study 1's epsilon.`). The workspace this file is saved in is an older checkout, `cursor/regression-ral-1542` at `978c43a`. It does not contain the Study 1 epsilon conversion. Line numbers below refer to `db11bf6`.

---

## 1. Executive Summary

The project asks whether a Rashomon committee of sparse regression trees, queried by predictive variance, learns a squared-error predictor with fewer labels than random sampling and than bootstrap random-forest query-by-committee. Two committee weights are implemented. UNREAL uses uniform weights. BREAL uses Gibbs weights whose temperature is chosen once, on the initial 20 labels.

The implemented solver bound is `best_obj * (1 + rashomon_multiplier)`. The installed PySORTD binary states that explicitly. The finished study did not sweep that multiplier. It copied Study 1's classification setting: the configured adder is `0`, the loss proxy is positive, and the number passed to PySORTD is `1.0`. That is a twice-optimal committee, one value of epsilon, on every dataset.

The final predictor is not the committee. After every label, a separate PySORTD regression tree is refit with `rashomon_multiplier = 0` and its prediction is scored on a held-out 20% test set. The committee is used only to choose the next `x`.

The full rerun is finished. As of December 1, 2026, 1:09 PM Pacific, this user had 0 running jobs and 0 queued jobs. Of 25 datasets × 25 seeds × 13 methods, a seed is called shared only when all 13 methods completed the pool. There are **374 shared seeds**. Concrete has **0**. Many Rashomon jobs hit the 7-day limit or 30 GB and left partial curves. Those partial curves are excluded from the shared-seed plots.

The results do not establish that regression REAL beats bootstrap QBC or random sampling. On the shared seeds, the area under the mean RMSE curve is often a few percent below random, and UNREAL, BREAL, and random-forest QBC are close to each other. Uncertainty sampling is worse. The comparison is conditioned on the seeds the slow methods managed to finish, epsilon was not varied, and the enumerated sets are capped and often uncertified. Those are the outstanding problems.

`src/tests/test_regression.py` on the cluster: **10 passed** in 22.6 seconds.

---

## 2. Repository and Environment Inventory

### What the study is

Classification REAL (Study 1) queries the point of highest disagreement inside a Rashomon set of sparse classifiers. This repository adds a regression path: same outer loop, squared error instead of 0–1 loss, `SORTDRegressor` instead of the classification solver, and a variance acquisition instead of vote entropy.

### Where the code came from

Adapted from classification, then specialized:

- Outer loop, SLURM launcher, seed layout `M{k}_S{seed}.pkl`, calibration skeleton, and the Study 1 epsilon conversion `(L + ε) / L`.
- New for regression: `PySORTDRegressorWrapper`, `RandomForestRegressorWrapper`, `GreedyRegressionTreeWrapper`, `RegressionQBCSelector`, `RegressionUncertaintySelector`, `GSxSelector`, `GSySelector`, `ImprovedGreedySelector`, synthetic regression generator, ALR dataset loaders, RMSE/MSE/R² evaluation, and the regression branch of calibration.

### Layout and entry points

| Path | Role |
|---|---|
| `experiments/study3_regression/master_config.py` | Datasets, epsilon adder, methods M1–M13, SLURM limits |
| `experiments/study3_regression/generate_sbatch_arrays.py` | Writes the array jobs and the launcher |
| `src/utils/run_experiment.py` | One seed: split, calibrate, fit, loop, pickle |
| `src/utils/learning_procedure.py` | Refit predictor and selector, score, query, append the label |
| `src/utils/calibration.py` | Depth, λ, epsilon conversion, β |
| `src/utils/models.py` | PySORTD, forest, and CART wrappers; test metrics |
| `src/utils/query_strategies.py` | Acquisition functions |
| `src/utils/data_handler.py` | Load pickle, 20% test split, initial sample |
| `src/utils/preprocess_data.py` | Synthetic DGP and real-data frames |
| `src/utils/tree_utils.py` | Regression "oracle agreement" (correlation) and tree-edit distance |
| `src/tests/test_regression.py` | Unit tests for the regression path |
| Cluster results | `/homes/simondn/RAL-regression/results/study3_regression/regression_predictor/` |
| Final figures | `.../COLLECTED_PLOTS/final/` |
| Archived earlier 0.10-adder run | `/homes/simondn/RAL-regression/results_archive/study3_regression_eps010/` |

### Git and environment

| Item | Value |
|---|---|
| Authoritative branch | `cursor/regression-epsilon-study1-1542` |
| Authoritative commit | `db11bf6` |
| Cluster working tree | Matches that commit. Untracked: `.RAL_CL`, job scripts, figure logs, `COLLECTED_PLOTS/`, `results_archive/` |
| This workspace | `cursor/regression-ral-1542` at `978c43a`. Clean. Does not contain `db11bf6` |
| Cluster Python | EasyBuild 3.10.8, venv `.RAL_CL` |
| This machine | Python 3.12.3. Not the execution environment |
| numpy / pandas / scikit-learn / scipy | 2.2.6 / 2.3.3 / 1.7.2 / 1.15.3 |
| matplotlib / seaborn | 3.10.8 / 0.13.2 |
| PySORTD | `git+https://github.com/ConSol-Lab/pysortd.git@d987ddfa9b0e019a7995d1b1613c22da32410d75`. No `__version__` |

---

## 3. Current Implementation and Mathematical Definitions

### A. What is optimized

`PySORTDRegressorWrapper` constructs `SORTDRegressor` with `optimization_task="cost-complex-regression"` (`models.py`, `PySORTDRegressorWrapper.__init__`).

The installed solver binary contains the string:

> Upper bound of the rashomon set trees calculated by best_obj * (1 + rashomon-multiplier).

So the multiplier passed to PySORTD is ε in `(1 + ε) · best_obj`. It is not a percentage and it is not `(L + ε) / L` inside the solver. The `(L + ε) / L` expression is only the Study 1 conversion that decides which number to pass.

Study 1 sets the adder to 0. `rashomon_multiplier_from_adder` in `calibration.py` returns

```text
(L + adder) / max(L, 1e-6)
```

With adder `0` and `L > 0` this is `1.0`. The regression rerun uses that value. The committee bound is twice the solver's best objective. `L` is the stage-1 leave-one-out MSE of the optimal tree, not the solver's penalized objective. Because the adder is zero, the value of `L` does not change the multiplier. It would matter for any nonzero adder.

`epsilon` stored on the wrapper, and written to `epsilon_history`, is this multiplier. On the inspected airquality seed it is `1.0` at every iteration.

### B. Loss, penalty, and leaf predictions

Confirmed against the solver on one 40-row, 3-feature draw:

- `fit_result.score()` equals the training mean squared error of the lowest-MSE tree in the set, to numerical noise (`0.13970907385443193` versus `SSE / n`).
- That score does **not** include the complexity penalty.
- The Python Gibbs loss in `get_ensemble_losses` is different. It computes `(SSE + λ · SST · n_leaves) / n`, with `SST` the total sum of squares about the mean label. On that draw this quantity was about `0.167` at the best tree, not `0.140`. Tree 0 was best under both formulas, and every tree's penalized value was within a factor `1.17` of the best. That does not identify the solver's internal objective.

The PySORTD docstring says `cost_complexity` is "the cost of adding a branch node, expressed as a percentage" and gives a classification accuracy example. That sentence is not a regression formula. The exact penalty inside `cost_complex_regression.cpp` was **not** read. **UNKNOWN:** whether `λ = 0.01` means `0.01 · SST` per leaf, per split, or another scaling. Required to resolve: the `CostComplexRegression` objective in the PySORTD sources at commit `d987ddfa`.

Leaf values are whatever `SORTDRegressor.predict` returns. **UNKNOWN** whether each leaf is the sample mean. Required: the same C++ leaf solver.

### C. How a point is chosen

`RegressionQBCSelector.select` (`query_strategies.py`):

1. Predict every committee tree at every candidate `x`.
2. If at least two trees exist, form Gibbs weights from `get_ensemble_losses` on the **labeled** rows:

```text
w_f ∝ exp(−β (ℓ_f − min_g ℓ_g))
```

`β = 0` gives uniform weights. That is UNREAL.

3. The score is the weighted predictive variance

```text
A(x) = Σ_f w_f (f(x) − Σ_g w_g f(x))²
```

4. The query is `argmax_x A(x)`. `np.argmax` returns the first maximum, so ties go to the earliest row in the current candidate frame. All-zero scores therefore select the first row, not a random row.
5. If fewer than two trees are returned, the selector draws one uniform candidate and sets the effective committee size to 1.

Effective committee size, stored for methods that set it, is `exp(−Σ w log w)`. It is the size of a uniform committee with the same entropy. It is not `|R̂|`.

On airquality seed 0, BREAL's `β` is `10` and the first effective sizes are about `24, 12, 2, 3, 4`, while the enumerated set has about `10,000` trees. The Gibbs weights are peaked. UNREAL on that dataset keeps `β = 0`. On synthetic baseline seed 0, BREAL's calibrated `β` is `0`, so UNREAL and BREAL are the same rule.

`β` is chosen once, by `calibrate_hyperparameters`, on the initial labeled sample. It is not updated as `n` grows. The search maximizes Spearman correlation between in-sample squared error of the optimal tree and the committee's predictive variance. The grid is `1e-4, 1e-3, 1e-2, 0.1`, then `1, 10, 50, 100, 250, 500`. If the pilot has fewer than two trees, or the pointwise errors have standard deviation below `1e-12`, `β` is set to `0`.

The loss plugged into the exponential is the Python reconstruction above, divided by `n`. Dividing by `n` does not change ranks at a fixed `n`. It does change the numerical gaps as `n` grows, and `β` stays fixed. Later iterations are not using the temperature that was calibrated.

### D. What happens after the label

`run_learning_procedure` refits both models from scratch on the enlarged labeled set. Nothing is warm-started.

- **Selector.** Chooses `x`. For M5 and M8 this is a PySORTD Rashomon set with multiplier `1.0`, depth and `λ` from calibration, `max_num_trees=10000`, `time_limit=30` seconds, `n_thresholds=5`, quantile binarization, `ignore_trivial_extensions=True`.
- **Predictor.** The scored model. Always `PySORTDRegressor` with the same depth and `λ`, and `rashomon_multiplier=0`. The reported prediction is that single optimum, not a committee average.
- **Oracle.** Same predictor class, fit once on the entire working pool, before querying starts. Test metrics compare the current predictor to this fixed full-pool tree. The oracle sees pool labels that the learner is not allowed to use. It does not see the test labels.

Depth and `λ` are chosen by leave-one-out MSE on the initial 20 labeled rows only. The grid is depth `{3, 5}` and `λ ∈ {0.01, 0.001}`. Stage 1 fits with multiplier `0`. They are then frozen for the whole curve. On the inspected seeds the choice was depth 3 and `λ = 0.01`.

---

## 4. PySORTD Integration and Rashomon Enumeration Audit

Call, as built in `PySORTDRegressorWrapper`:

```text
SORTDRegressor(
    optimization_task="cost-complex-regression",
    cost_complexity=λ,                  # 0.01 or 0.001
    use_rashomon_multiplier=True,
    rashomon_multiplier=ε,              # 1.0 in the finished study; 0.0 for the predictor
    max_num_trees=10000,                # selector; wrapper default 100 if omitted
    max_depth=d,                        # 3 or 5
    time_limit=30,
    n_thresholds=5,
    continuous_binarize_strategy="quantile",
    ignore_trivial_extensions=True,
    verbose=False,
)
```

`regression_lower_bound` stays at the library default `"kmeans"`. The wrapper never sets it.

Parameter meanings, from the installed package rather than from the project comments:

| Parameter | Meaning in the installed library |
|---|---|
| `rashomon_multiplier` | ε in `best_obj * (1 + ε)`. Confirmed by a string in the `.so`. The Python docstring's phrase "this factor above the optimal solution" is vaguer than the binary. |
| `cost_complexity` | Passed through as the cost-complexity parameter. The precise regression formula is **UNKNOWN** (see Section 3). |
| `max_num_trees` | Documented as an upper bound on the set. Observed set sizes both sit on 10,000 and exceed it (synthetic baseline seed 0 reached 18,948). The cap is not a reliable hard stop. |
| `time_limit` | Seconds. On timeout the solver keeps the best solution found. |
| `ignore_trivial_extensions` | Docstring: drop depth-1 trees whose left and right leaves assign the same label. Deeper predictive duplicates are not removed by this flag. |
| `n_thresholds` | Quantile cuts per continuous column, refit inside each `fit` on the current labeled matrix. |

`BaseSORTDSolver.fit` computes `fit_result.is_optimal()` and `fit_result.is_complete_enumaration()`, but it prints them only when `verbose=True`. The wrapper sets `verbose=False` and does not store either flag. A timed-out or truncated set is then used as if it were the Rashomon set. Do not describe these sets as complete.

On airquality seed 0, M5 and M8 record set sizes from 10,000 to 10,052 at every iteration. The cap is binding. On synthetic baseline seed 0 the size ranges from 200 to 18,948. On yacht seed 0 it stays at or above 10,000. On concrete-slump seed 0, BREAL ranges from 438 to 11,831.

A 40-row probe with `max_num_trees=30` returned `is_optimal()=True`, `is_complete_enumaration()=True`, and size 30. The flag can read true when the set size equals the cap. **UNKNOWN** whether that flag is false when the cap truncates a larger set. Required: one fit that is known to have more than `max_num_trees` optimal-bound trees, with both flags recorded.

Duplicate predictive trees beyond the depth-1 flag are not deduplicated in project code. If the solver emits them, uniform UNREAL counts them more than once. **UNKNOWN** whether the solver already unique-ifies them.

---

## 5. Simulation Design and Data-Generating Processes

### Splits, common to every dataset

`run_experiment.py`:

- Drop missing rows at load.
- `train_test_split`, `test_size=0.2`, `random_state=seed`. No stratification. The 20% is the test set used at every iteration. The 80% is the working pool.
- Initial labeled set: 20 rows, or half the pool if the pool is smaller than 20. Regression uses `stratify=False` (`numpy` Generator choice). Classification still stratifies.
- The candidate pool is the working pool minus those 20 rows.
- The curve length is `len(pool) − n_initial + 1`, including the model fit before any query.
- Seeds `0..24`. The same seed produces the same split and the same initial indices for every method.
- There is no separate validation stream. Depth and `λ` use leave-one-out on the 20 labeled rows. `β` uses those same 20 rows. The test set is not used for tuning.

`P_X`, `Q_X`, and the candidate distribution are not distinct populations. Test, initial labeled set, and candidate pool are a random partition of one empirical sample. For the synthetic design they are i.i.d. draws from the same `X` law. There is no covariate shift.

### Synthetic process

`generate_synthetic_regression` (`preprocess_data.py`):

```text
n = 400, d = 8
X_j ~ N(0, 1), independent
y_tree = +1 if X_0 > 0 and X_1 > 0, else −1
y_linear = 0.5 X_0 + 0.5 X_1
y = (1 − α) y_tree + α y_linear + φ Z,   Z ~ N(0, 1)
```

`φ = 0` adds no noise term. Features are continuous. PySORTD replaces each with 5 quantile indicators estimated on the current labeled sample, so the hypothesis class is not the class of trees on the raw coordinates.

| File | α | φ | What it stresses |
|---|---:|---:|---|
| `Synthetic_Regression_Baseline` | 0 | 0 | Tree signal, no added noise. Approximately realizable only if a quantile cut falls on 0. |
| `Synthetic_Regression_Alpha_{25,50,75,100}` | 0.25 … 1 | 0 | Linear contamination. `α = 1` is purely linear, not a depth-3 tree. |
| `Synthetic_Regression_Phi_{05,10,25,45}` | 0 | 0.05 … 0.45 | Homoskedastic Gaussian noise on the tree signal. |

Noise is not heteroskedastic. The true regression function is known, but the stored results are test MSE against noisy or transformed `Y`, not integrated squared error against `E[Y|X]`. Excess risk over the noise floor was not computed. For `φ = 0` the noise floor is 0, so test MSE is excess risk up to the train/test split.

### Real and ALR frames

PySORTD's own regression CSVs, downloaded by `process_regression_dataset` from `ConSol-Lab/pysortd` `data/regression`: airfoil (present on disk, **not submitted**), airquality, enb-cool, enb-heat, optical, real-estate, servo, sync, yacht. seoul-bike was excluded because a full pool is about 7,000 refits.

ALR / Wu–Lin–Huang style frames, built in `preprocess_data.py`. Continuous columns stay numeric and are cut inside PySORTD. Categorical columns are one-hot encoded before the solver so they are not cut again.

| Dataset | n | d | y sample sd | Source and notes |
|---|---:|---:|---:|---|
| airquality | 111 | 16 | 33.3 | PySORTD regression bundle |
| yacht | 308 | 35 | 15.2 | same |
| sync | 557 | 12 | 0.181 | same |
| enb-cool | 768 | 27 | 9.51 | same |
| enb-heat | 768 | 27 | 10.1 | same |
| servo | 167 | 15 | 1.56 | same |
| optical | 640 | 29 | 224 | same. One shared seed |
| real-estate | 414 | 18 | 13.6 | same |
| concrete-slump | 103 | 7 | 8.75 | UCI slump test, response column 7 |
| concrete-flow | 103 | 7 | 17.6 | same table, column 8 |
| concrete-cs | 103 | 7 | 7.84 | same table, 28-day strength, not the 1,030-row table |
| autompg | 392 | 9 | 7.81 | UCI. Name dropped. Missing horsepower dropped. Origin one-hot |
| no2 | 500 | 7 | 0.751 | StatLib. Column 0 is log concentration |
| pm10 | 500 | 7 | 0.887 | StatLib, same layout |
| cps | 534 | 16 | 5.14 | StatLib CPS 1985 wages. Race omitted. Occupation and sector one-hot |
| concrete | 1030 | 8 | 16.7 | UCI compressive strength. **0 shared seeds** |

The true regression function on these tables is unknown. The simulations mix approximation error, observation noise, and discretization error. They are not realizable-regression experiments.

One-hot levels are taken from the full column before the split (`one_hot` uses every observed level). That uses no `Y`, but a level that appears only in the test set still gets a column of zeros in train. It does not leak labels. Quantile cuts are refit on the labeled `X` only.

Response scales differ by orders of magnitude (sync sd `0.18`, optical sd `224`). A single multiplier of `1.0` is a relative bound, so it is scale-free if the solver objective scales with `Y`. The Python Gibbs temperature does **not** automatically inherit that invariance, because `β` is chosen on the initial sample's loss gaps.

---

## 6. Baselines and Comparison Fairness

All 13 methods share the split, the initial 20 rows, the test set, the query budget (the whole pool), and the **predictor**: a PySORTD regression tree with multiplier 0, refit from scratch after every label. Acquisition is the only intended difference. Optimization power is not equal.

| ID | Name in the figures | Selector model | Acquisition |
|---|---|---|---|
| M1 | Random | `RandomForestRegressor` is constructed and refit, then ignored | `PassiveSelector`: one row via `DataFrame.sample` with the seed fixed at every call |
| M2 | not plotted (paper omits it) | Random forest, 100 trees, `max_features=3`, bootstrap | Uniform variance of the forest. `β = 0` |
| M3 | QBC-RF (p=sqrt) | same, `max_features="sqrt"` | same |
| M4 | QBC-RF (p=d) | same, `max_features=1` | same |
| M5 | UNREAL | PySORTD Rashomon set, multiplier 1.0 | Uniform predictive variance. `β = 0` |
| M6 | Uncertainty | sklearn `DecisionTreeRegressor`, depth from calibration | Leaf training MSE (`tree_.impurity`) |
| M7 | Coreset | same CART tree, ignored by the score | Maximin Hamming distance |
| M8 | BREAL | same Rashomon set as M5 | Gibbs-weighted variance. `β` calibrated |
| M9 | QBC-RF weighted, p=sqrt | Forest as M3 | Gibbs weights on each tree's training MSE, using the `β` from the SORTD pilot |
| M10 | QBC-RF weighted, p=d | Forest as M4 | same |
| M11 | GSx | CART tree is fit and ignored | Furthest Euclidean neighbor in `x` (Wu, Lin, Huang 2019) |
| M12 | GSy | same | Ridge (`α = 0.01`) prediction farthest from every labeled `y` |
| M13 | iGS | same | Maximin of Euclidean-`x` times absolute ridge-`y` gap |

The forest is `sklearn.ensemble.RandomForestRegressor`: bootstrap samples, CART splits, default squared-error criterion. It is not a committee of globally optimal penalized trees. `max_depth` is overwritten by the calibrated tree depth, so the forest is depth 3 or 5, not unlimited.

M9 and M10 do not tune `β` on the forest they query. Calibration always uses the predictor class, which is PySORTD. Extra selector arguments are forwarded into that pilot. M5/M8 forward `max_num_trees=10000`. M9/M10 do not, so the pilot uses the wrapper default of 100 trees. On airquality seed 0 the leave-one-out loss proxy matches (`1164.39`) but `β` does not: BREAL gets `10`, weighted QBC gets `0.01`. The temperature is not the temperature of the committee that queries.

M7's Hamming distance is applied to the raw feature matrix. On continuous columns, exact equality is rare, so the score is close to "number of columns that are not bitwise-equal." GSx, which uses Euclidean distance, is the continuous analogue. Hamming and GSx are not the same method once features are continuous.

M5 and M8 spend up to 30 seconds in a C++ enumeration at every label, and they store up to tens of thousands of trees. M1–M4 and M6–M7 and M11–M13 are CART or forest fits. The Rashomon methods are the ones that hit the 7-day wall and the 30 GB limit. A comparison that keeps only seeds where M5 and M8 finished is a comparison on the instances enumeration could afford.

The final predictor's optimization budget is the same across methods (multiplier 0, 30 second limit). A multiplier of 0 still has to solve the optimal tree. If that solve times out, the "optimum" is the incumbent. That failure is not recorded.

---

## 7. Current Simulation Jobs and Existing Results

### Jobs

Checked Tuesday, December 1, 2026, 1:09 PM Pacific on the cluster account `simondn`: **0 running, 0 queued.**

The Study 1 epsilon rerun (`RASHOMON_THRESHOLD = 0.0`, which becomes multiplier `1.0`) started November 6, 2026. `airfoil` and `seoul-bike` were not submitted. Each array task had 7 days and 30 GB on the `medium` partition. The last regression tasks still in the queue on November 16 were cps and concrete. They ended November 20 by the time limit or by running out of memory. No new result pickle appeared after November 16. The regression study is idle, not in progress.

Earlier curves that used adder `0.10` directly as the multiplier were moved to `results_archive/study3_regression_eps010/` before this rerun. They are not the numbers below.

### Shared seeds

A shared seed has an `rmse_history` of the full curve length for every method M1–M13. Census written November 20 from the pickles on disk. Replications requested: 25. Epsilon: multiplier `1.0` only. Acquisition variants: the 13 methods above. Test metric in the curves: RMSE, MSE, and R² of the optimal tree.

| Dataset | Shared seeds | Full curve length | Completion |
|---|---:|---:|---|
| airquality | 25 | 69 | complete |
| yacht | 24 | 227 | 1 seed short |
| sync | 24 | 426 | 1 short |
| enb-cool | 22 | 595 | partial |
| concrete-slump | 18 | 63 | partial |
| enb-heat | 16 | 595 | partial |
| servo | 22 | 114 | partial |
| optical | 1 | 493 | almost empty |
| real-estate | 17 | 312 | partial |
| autompg | 14 | 294 | partial |
| concrete | 0 | 805 | no shared seed |
| concrete-flow | 12 | 63 | partial |
| cps | 8 | 408 | partial |
| no2 | 8 | 381 | partial |
| concrete-cs | 9 | 63 | partial |
| pm10 | 3 | 381 | almost empty |
| Synthetic baseline | 25 | 301 | complete |
| Synthetic φ = 0.05 | 24 | 301 | 1 short |
| Synthetic φ = 0.10 | 20 | 301 | partial |
| Synthetic α = 0.25 | 18 | 301 | partial |
| Synthetic α = 0.50 | 18 | 301 | partial |
| Synthetic φ = 0.25 | 18 | 301 | partial |
| Synthetic φ = 0.45 | 9 | 301 | partial |
| Synthetic α = 1.00 | 10 | 301 | partial |
| Synthetic α = 0.75 | 9 | 301 | partial |
| **Total** | **374** | | |

From November 6 through November 20 the account recorded on the order of 639 time-limit exits and 235 out-of-memory exits. Those counts include array tasks, not unique seeds, and the account also ran unrelated jobs in that window. The regression-specific ending on November 16–20 was: 23 cps tasks timed out, 19 concrete tasks timed out, 1 concrete task ran out of memory. They did not add a shared seed.

### What the finished curves say

The plotted summary is the area under the **mean** RMSE curve on the shared seeds, divided by the same area for random. Lower than 1 means less cumulative test RMSE than random on those seeds. This is not a paired test and it has no confidence interval. Concrete is absent. Optical's single seed moves the minimum a lot.

Full-curve AUC ratio to random, across the 24 datasets that have at least one shared seed:

| Method | Median ratio | Minimum | Maximum | Fraction of datasets below 1 |
|---|---:|---:|---:|---:|
| BREAL | 0.962 | 0.639 | 1.105 | 0.79 |
| UNREAL | 0.949 | 0.390 | 1.116 | 0.88 |
| QBC-RF (p=sqrt) | 0.955 | 0.851 | 1.017 | 0.88 |
| QBC-RF (p=d) | 0.933 | 0.782 | 1.041 | 0.88 |
| QBC-RF weighted, p=sqrt | 0.955 | 0.815 | 1.019 | 0.88 |
| QBC-RF weighted, p=d | 0.963 | 0.887 | 1.069 | 0.88 |
| Uncertainty | 1.052 | 0.859 | 1.345 | 0.12 |
| Coreset | 0.995 | 0.758 | 1.037 | 0.50 |
| GSx | 0.979 | 0.758 | 1.065 | 0.71 |
| GSy | 0.999 | 0.688 | 1.055 | 0.58 |
| iGS | 0.988 | 0.931 | 1.035 | 0.58 |
| Random | 1.000 | 1.000 | 1.000 | 0 |

Reading this conservatively: on the seeds that finished, tree-committee and forest-committee methods have median cumulative RMSE a few percent below random, and they are not separated from each other by a margin that this summary can certify. Uncertainty sampling is the clear negative result. UNREAL's minimum of `0.39` is not a stable win. It is influenced by optical, which has one shared seed. Heatmaps at 50, 60, 70, 80, 90, and 100 percent of the curve, versus BREAL and versus UNREAL, are in `COLLECTED_PLOTS/final/auc/`. Green on those figures means the baseline method has the better area.

Label efficiency (`N_rel` versus random, at 70/80/90 percent of the RMSE drop random itself achieves) was computed on the same shared seeds. Optical was dropped there because random's RMSE rose. Median `N_rel` values from that pass were about `0.54 / 0.54 / 0.91` for BREAL and `0.48 / 0.43 / 0.59` for UNREAL at 70/80/90 percent. The axis is clipped at 2.5. These medians are descriptive. They are not a test.

The hypothesis that regression REAL improves accuracy over bootstrap QBC is **not supported** by a separation larger than the Monte Carlo and selection noise. The hypothesis that it improves on passive learning is **suggestive on the finished seeds and not identified**, because the unfinished seeds are disproportionately the REAL jobs. The hypothesis that REAL wins on the synthetic designs the author built is **visually consistent** with the heatmaps against BREAL (other methods are red there, meaning higher RMSE area) and was not pre-registered as a formal test.

Epsilon dependence was **not estimated**. Every finished curve uses multiplier `1.0`.

---

## 8. Verified Bugs and Methodological Risks

Severity is for scientific interpretation, not for software crashes.

### Confirmed

1. **Incomplete sets are treated as complete.** `models.py` `PySORTDRegressorWrapper.fit` stores `rashomon_set_size` and nothing else. `verbose=False`, so the library's "No proof of optimality" and "Rashomon enumeration not finished" lines are suppressed. Airquality sizes sit on the 10,000 cap. **Severity: high.** Correction: persist `is_optimal()` and `is_complete_enumaration()`, and drop or flag any fit that is false.

2. **`max_num_trees=10000` does not hard-cap the recorded size.** Synthetic baseline seed 0 reached 18,948. **Severity: high.** Correction: read the solver's cap implementation before publishing set sizes. Until then, report sizes as "trees returned," not as `|R̂_ε|`.

3. **Gibbs weights do not use the solver score.** Solver `score()` is training MSE. `get_ensemble_losses` adds `λ · SST · n_leaves`. **Severity: high for BREAL, none for UNREAL (`β = 0`).** Correction: weight by the solver objective, or stop claiming the weights are Rashomon posterior weights.

4. **Epsilon was not varied.** One multiplier, `1.0`, everywhere. **Severity: high relative to the stated scientific question.** Correction: a sweep on one synthetic design before any new full-grid launch.

5. **`β` for weighted forest QBC is tuned on a different committee than the one that queries.** Airquality seed 0: same LOO proxy, BREAL `β = 10`, M9 `β = 0.01`. **Severity: medium.** Correction: tune `β` on the forest that will be used, or do not share the SORTD temperature.

6. **`β` is frozen while `n` changes.** **Severity: medium.** Correction: refit `β` on a schedule, or define a scale-free weight.

7. **Hamming coreset on continuous `x`.** **Severity: medium.** Correction: use Euclidean distance, or Hamming on the binarized matrix the solver actually splits on.

8. **Shared-seed summaries drop the runs that failed.** Failures are mostly M5/M8 timeouts and out-of-memory exits. **Severity: medium.** Correction: publish completion rates next to every curve, and a second analysis that does not require M5 and M8 to have finished.

9. **Regression oracle agreement is a correlation of predictions**, implemented in `tree_utils.calculate_oracle_agreement`. The name says agreement. A constant predictor returns 0. **Severity: low, labeling.** The dead helper in `models.py` still uses `==` on floats. It is not the function `evaluate_models` calls.

10. **Tests do not cover the solver objective, the cap, or a timeout.** `test_regression.py`: 10 passed, 22.6 s, on `db11bf6`. They check the Study 1 conversion, variance selection, the initial-sample flag, and that a small fit returns a committee. The other test modules were not rerun.

### Not bugs

- Initial regression sample is not stratified by `Y`. Tested.
- Test labels are not used to choose depth, `λ`, `β`, or the query.
- The scored predictor is the multiplier-0 tree for every method.
- UNREAL at `β = 0` is uniform variance of the returned trees. That matches the displayed formula, with the caveat that the set may be truncated and duplicates may be weighted more than once.

### Unverified

- Leaf prediction equals the in-leaf mean.
- The C++ penalty equals `λ · SST · n_leaves`.
- `is_complete_enumaration()` is false when the cap binds.
- Tree-edit distance is meaningful for `SORTDRegressor` objects. The function returns `−1` when it cannot extract a root. Heatmaps exist, so some numeric values were produced. Their interpretation is open.

---

## 9. Regression-Specific Theory Questions

Classification theory for uniform Rashomon QBC does not transfer. The following are conjectures, not findings.

- The natural substitute for 0–1 disagreement is a dispersion of real predictions. The code uses weighted variance. Variance is not expected risk reduction after the new label is refit. A point can have large committee spread and still not move the optimal tree.
- Squared-error population risk adds an irreducible noise term. With `φ > 0`, test MSE cannot fall below the noise floor. Methods can look tied near the floor even when their excess risk differs. For the synthetic process, excess risk is estimable because `E[Y|X]` is known. The current pickles do not store it.
- Heteroskedasticity is absent from the synthetic design and unknown on the real tables. A variance acquisition does not model input-dependent noise.
- Epsilon changes which trees are legal. At small ε the set can be a single tree, variance is zero, and the rule falls back to a random row (the code does this when fewer than two trees exist). At large ε the set admits poor trees. With a cap of 10,000, a larger ε may change **which** 10,000 trees are returned rather than reveal the full set. The airquality runs are already in that regime at ε = 1.
- A fair bootstrap comparator is a committee of global penalized empirical-risk minimizers on bootstrap samples, retrained with the same predictor. The implemented forest is greedy CART on bootstrap samples. A negative result against that forest is not a negative result against bootstrap ERM.
- On synthetic baseline, calibrated `β` was 0, so the Gibbs and uniform rules coincided. Any theorem that separates BREAL from UNREAL needs a design where the calibrated temperature stays away from 0 and the set is complete. Airquality has the opposite pathology: `β = 10` collapses the effective size to a handful of trees while 10,000 trees are stored.

A useful toy, not a result: two standard normal features, `y = 1{X_0 > 0}`, no noise, and the binarizer forced to include the cut at 0. Sweep ε in `{0, 0.05, 0.25, 1}` with no tree cap and a 60-second limit. Record set size, whether enumeration finished, the query index, and excess risk of the refit optimum. Add a second arm with `y = X_0` so the tree class is wrong. That pair tells the supervisor whether REAL is exploiting a realizable partition or only spreading predictions.

---

## 10. Recommended Next Experiments

These replace another full 25-dataset launch.

### 1. Certify one fit

- Purpose: know whether a published set is the Rashomon set.
- Code: in `PySORTDRegressorWrapper.fit`, store `is_optimal`, `is_complete_enumaration`, set size, and elapsed solve time. Turn `verbose` on for this probe only.
- Output: a table for one synthetic sample across ε and two time limits.
- Cost: minutes.
- Failure: the complete-enumeration flag stays true whenever the cap binds. Then the flag cannot be used and the cap must be read in the C++.

### 2. Identify the objective

- Purpose: make BREAL's weights refer to the thing the solver optimizes.
- Code: read `CostComplexRegression` at PySORTD `d987ddfa`. Add a test that the Python loss matches the solver objective on a toy sample, not merely the unpenalized MSE.
- Output: a one-line formula for `ℓ_λ(f)` and a passing test.
- Cost: a few hours of reading, one small test.
- Failure: the objective is only available inside the solver. Then Gibbs weights should be disabled until a score API is found.

### 3. Epsilon sweep on the toy in Section 9

- Purpose: the actual scientific question. Does the query, the set size, and the excess risk move with ε?
- Code: a script, not a SLURM grid. No 7-day jobs.
- Output: for each ε, set size, complete flag, first query index, and test excess risk versus labels, against random and against the forest QBC, 20 paired seeds.
- Cost: the toy is small. Tens of minutes if the cap is off and depth is 2.
- Failure: every ε hits the tree cap and the curves lie on top of each other. That is a finding about truncation, not about epsilon.

### 4. Repair the weighted-forest temperature

- Purpose: M9 and M10 should not inherit a temperature tuned on a different model.
- Code: calibrate `β` on the fitted forest, using that forest's training MSE, or drop M9 and M10 until that exists.
- Output: a unit test that two selector configs do not silently change the pilot `max_num_trees`.
- Cost: small.
- Failure: Spearman search returns an endpoint on every dataset. Then the grid, not the data, is choosing `β`.

### 5. Reanalyze the finished pickles without shared-seed conditioning

- Purpose: see whether the suggestive edge over random survives the seeds REAL did not finish.
- Code: no new jobs. For each method, average the prefixes that exist, and report the fraction of seeds that reached 25%, 50%, and 100% of the pool.
- Output: a completion table and a curve that does not require the other twelve methods.
- Cost: a read of the pickles. An hour or two.
- Failure: partial curves stop at very different lengths, so a naive mean is dominated by early iterations. Report length-specific means instead.

---

## 11. Exact Reproduction Commands

On the cluster, from `/homes/simondn/RAL-regression`, with the EasyBuild library path set:

```bash
export LD_LIBRARY_PATH=/sw/ebpkgs/software/Python/3.10.8-GCCcore-12.2.0/lib
export PYTHONPATH=/homes/simondn/RAL-regression
cd /homes/simondn/RAL-regression
git checkout cursor/regression-epsilon-study1-1542
git rev-parse HEAD    # expect db11bf6

.RAL_CL/bin/python -m pytest src/tests/test_regression.py -q --tb=line
```

One seed, the way the arrays called it (dataset, method, and seed filled by the sbatch generator):

```bash
.RAL_CL/bin/python src/utils/run_experiment.py \
  --dataset airquality \
  --selector_model PySORTDRegressor \
  --predictor_model PySORTDRegressor \
  --selector RegressionQBC \
  --seed 0 \
  --method_number 5 \
  --rashomon_threshold 0.0 \
  --task_type regression \
  --study_dir study3_regression/regression_predictor \
  --max_depth 3 --regularization 0.01 --time_limit 30 \
  --max_num_trees 10000 --beta 0.0
```

`--rashomon_threshold 0.0` is the adder. The process converts it to multiplier `1.0` when the leave-one-out MSE is positive. Do not pass `0.0` and expect an optimal-only committee.

The finished figures and the shared-seed census are:

```text
results/study3_regression/regression_predictor/COLLECTED_PLOTS/final/
```

Queue inspection, read only:

```bash
squeue -u simondn -t R -h | wc -l
squeue -u simondn -t PD -h | wc -l
```

---

## 12. Open Questions for the Research Supervisor

1. Is the scientific target uniform REAL (`β = 0`), Gibbs REAL, or both? On at least one synthetic seed they are the same algorithm.
2. Should the scored predictor stay the single optimal tree, or should reported risk be the risk of a committee predictor?
3. Is ε = 1 (twice-optimal) the right anchor, or is it only the classification default?
4. Is a truncated 10,000-tree set an acceptable approximation to `R̂_ε`, or must enumeration be complete before a curve is interpretable?
5. Is bootstrap CART an acceptable QBC baseline, or is the comparator bootstrap penalized ERM?
6. Should real-data tables remain in the paper, or should the first identified claim be the synthetic design where `E[Y|X]` is known?
7. Is correlation-to-oracle a metric worth keeping, or is test excess risk the only regression metric?
8. What should happen to seeds that hit the 7-day limit: discard, analyze the prefix, or rerun with a smaller pool?

---

## What ChatGPT Needs to Decide Next

1. Confirm or replace the claim that Gibbs weights should track `SSE + λ · SST · n_leaves`. The solver score that was checked is unpenalized MSE.
2. Decide whether a set that hits `max_num_trees` or the time limit may be called a Rashomon set in the paper.
3. Choose the epsilon grid for the first legal sweep. The finished study has exactly one point, ε = 1.
4. Decide whether BREAL is allowed to use a temperature that was fit on a different committee and then frozen.
5. Decide the predictor: optimal tree, or uniform average of the set.
6. Decide whether M7 (Hamming on continuous features) and M9–M10 (transferred `β`) stay in the comparison.
7. Decide how unfinished REAL seeds enter the estimator. Shared-seed means are conditioned on REAL having finished.
8. Decide whether excess risk against the known synthetic regression function replaces test MSE as the primary metric.
9. Decide whether the next compute is the toy epsilon sweep or a reanalysis of the 374 finished seeds. Both are cheap. Another 25-dataset launch is not the next step.
10. Decide the status of this workspace checkout. It is not commit `db11bf6`. Any edit made here will not match the code that generated the pickles.
