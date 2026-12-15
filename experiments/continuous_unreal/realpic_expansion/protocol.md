# REALPIC expansion protocol

Locked on December 15, 2026 (Pacific Time), before any expanded test accuracy was computed. The sample size, the new acquisition rules, their hyperparameters, the confirmatory tests, and the output directories below are fixed. They are not revised after the expanded learning curves exist.

The design is ten independently trained ProtoPNet representations on each of the nine existing datasets, ten active-learning seeds on each representation, both the masked and the dense quadratic head, and a label path from 40 to 500. All nine original acquisition rules are retained. Five rules are added, for fourteen in total: covariance-matched Gaussian query-by-committee, Gaussian-head BALD, Rashomon-BALD, continuous BREAL, and core-set. Rashomon-BALD was added to the launched grid on December 15, 2026, before any expanded test accuracy existed, so that the grid contains both sampling laws and both scores. The confirmatory estimand is the normalized accuracy area from 40 to 500 labels, on the same four contrasts as the locked study. The published 40-to-200 analysis on the original four representations and five seeds stays the locked result.

## What stays where it is

The locked trajectories, checkpoints, bundles, and `summary.json` under `quadratic_replication` are read-only. The 40-epoch and checkpoint-selection results stay exploratory and stay out of the Holm family. Predictive clustering is not expanded. The 210-epoch and 310-epoch schedules are not run. `PLAN_ID` remains `vreal-replication-v1`. Changing it would move the streams that the continuation check just reproduced.

New ProtoPNet weights for replicates 4 through 9 go to `models/realpic_expansion/{dataset}/replicate{r}/`. New trajectories go to `results/study_vision_continuous/realpic_expansion/{dataset}/replicate{r}/`. The writer refuses any path whose parts include `quadratic_replication`, `replication`, or `replication_schedule_sensitivity`. Replicates 0 through 3 keep using the locked bundles. Those files are opened for reading.

## Factorial design

| Factor | Value |
| --- | --- |
| Datasets | CIFAR-10, STL-10, SVHN, Fashion-MNIST, Imagenette, MNIST, KMNIST, USPS, Imagewoof |
| Representations | 10. Replicates 0–3 are the locked models. Replicates 4–9 are trained with the same `verify=True` four-epoch schedule, the same architecture, and the same checkpoint rule. |
| Seeds | 10, indexed 0–9. One initial labeled set per dataset, replicate, and seed, shared by every method and both heads. The initial set is `nested_label_positions` at `initial_seed`. |
| Heads | Masked (`d = 160`) and dense (`d = 1,600`). |
| Labels | 40 through 500. That is 460 queries. The pool remains 1,000 images, 100 per class. |
| Original rules | random, ordinary bootstrap, anchored bootstrap, margin, ridge leverage, quadratic ε in {0.05, 0.10, 0.20, 0.50} |
| Added rules | `gaussian_qbc`, `gaussian_head_bald`, `rashomon_bald`, `breal`, `coreset` |
| Threads | 4, the same count as the locked jobs, so a tie at the scale of 1e-12 is not moved by a different BLAS width. |

Seeds 5–9 and replicates 4–9 are already determined by `stream_seed` under the existing plan id. No new random source is introduced.

## Why ten seeds, not twenty-five

The estimator averages seeds inside a representation and then takes a dataset t interval on the representation means. Extra seeds shrink the seed term. They do not add dataset degrees of freedom. With ten representations the dataset interval has 9 degrees of freedom. With four it has 3.

The variance components are the locked method-of-moments split of the 40-to-200 accuracy area, stored in `summary.json`. They are planning numbers for an outcome that already exists. The 40-to-500 variance does not exist yet, and it will not be used to add seeds, drop seeds, or drop a dataset.

The model standard error below is the equal-weight mean of the nine dataset variances, in percentage points. At the locked 4×5 design it is close to the published Welch standard errors (0.128, 0.077, 0.073, and 0.068 percentage points on the four contrasts) and slightly conservative.

| Design | Masked vs random | Dense vs random | Masked vs bootstrap | Dense vs bootstrap |
| --- | ---: | ---: | ---: | ---: |
| 4×5, locked | 0.137 | 0.095 | 0.080 | 0.071 |
| 10×5 | 0.086 | 0.060 | 0.050 | 0.045 |
| **10×10, chosen** | **0.074** | **0.045** | **0.040** | **0.034** |
| 4×25 | 0.104 | 0.050 | 0.052 | 0.040 |
| 10×25, not used | 0.066 | 0.032 | 0.033 | 0.025 |

Ten and twenty-five seeds differ by 0.008 percentage points on the largest contrast, and the twenty-five-seed grid has 2.5 times as many pairs. Four representations and twenty-five seeds are less precise than ten and ten on the masked-versus-random contrast, and they cost more. The chosen design is 10×10. Figure `images/fig_sample_size.pdf` shows the same comparison. The seed-share table in `data/variance_components.csv` is why the extra representations are the useful half of the increase: at five seeds, Fashion-MNIST, Imagenette, and USPS put most of the masked-versus-random replicate variance in the representation term (seed shares 0.17, 0.28, and 0.12).

A nonsignificant expanded contrast is reported. It is not a reason to run seeds 10 through 24.

## Acquisition rules

Every rule is scored, after the query is chosen, by the same quadratic head that the locked study uses. Acquisition may use a committee, a margin, a leverage, or a distance. The recorded accuracy and squared-score error always come from the ridge minimizer on the labels that rule has acquired. λ remains 1e-4. The primary tolerance remains ε = 0.10. The other three tolerances stay in the grid and do not replace it.

Committee sizes stay at 1,024 for the masked head and 8,192 for the dense head, including Gaussian QBC, both BALD definitions, and BREAL. Bootstrap stays at 1,024. The committee-size diagnostic below does not change these sizes.

### Covariance-matched Gaussian QBC

On the whitened ellipsoid coordinates `z = S^{1/2} δ`, the uniform law has mean zero and covariance `2/(d+2) I`. Gaussian QBC draws that Gaussian and does not reject draws that fall outside the ellipsoid. The covariance is the same identity already used for the predictive-score variance, `ε f* / (d+2) · xᵀ (G+λI)^{-1} x`. Hard-label vote entropy is the acquisition score, in nats, with the same tie break as the locked runner: `choose_maximum` calls the generator even when a single row is tied.

### Gaussian-head BALD and Rashomon-BALD

Gaussian-head BALD is Houlsby's mutual information, `H[y|x] − E_w[H[y|x,w]]`, applied to the quadratic head. The conditional distribution is a softmax of the quadratic class scores at temperature 1. The expectation is the covariance-matched Gaussian above, the same draws as Gaussian QBC and a different score. The name records what the distribution is: a Gaussian matched to the Rashomon set's mean and covariance, passed through a softmax. It is not a posterior from a Bayesian neural network, and the temperature is not a calibrated likelihood scale. Temperature is not searched.

Rashomon-BALD uses the same softmax and the same mutual-information score, with the expectation taken under the uniform law on the ellipsoid. The Rashomon set is a constrained near-optimal set. The two scores are separate launched methods. Sharing a draw across them would not make one trajectory, because the labeled sets diverge at the first disagreement. Together with Gaussian QBC and Quadratic-UNREAL, the four committee rules are the two-by-two of uniform Rashomon versus covariance-matched Gaussian sampling, and vote entropy versus BALD.

Every Gaussian draw records the fraction of committee members with `δᵀ S δ > 2`. Those members are outside the Rashomon ellipsoid. They are kept. The fraction is a recorded property of the Gaussian law, not a quantity used to reject draws or to retune the committee.

### Continuous BREAL

The continuous analogue of the REALITrees Gibbs weight is the density proportional to `exp(−β (f(w)−f*))` times Lebesgue measure on the ellipsoid. In whitened coordinates that density is proportional to `exp(−α ‖z‖² / 2)` on `‖z‖² ≤ 2`, with `α = β ε f*`. This is a Gaussian `N(0, α^{-1} I)` truncated to the ball.

The squared radius is drawn by the inverse chi-square CDF. If `α ‖z‖²` is chi-square with `d` degrees of freedom, the ball keeps the values at most `2α`. One uniform per member, scaled by that CDF and passed through `chi2.ppf`, is the truncated law. There is no rejection loop and no Markov chain. The direction is an independent standard Gaussian, normalized. Draws are voted with equal weight. They are already from the Gibbs measure, so a second Gibbs reweighting is not applied.

The primary temperature puts the untruncated radial mode at `‖z‖² = 1`, halfway from the origin to the boundary value 2. That is `α = d − 1`, which depends on the head through `d` and on the current objective through `β = (d−1) / (ε f*)`. The mean squared radius of this nearly untruncated Gaussian is `d/(d−1)`, not 1. The unit tests check that mean at `d = 160` and `d = 1,600`, and a pre-launch check on a real CIFAR-10 fit confirms the quadratic form stays at most 2. An `α` of order 1 does not move the distribution at these dimensions. The uniform law concentrates in a shell of width `O(1/d)` at `‖z‖² = 2`, and a slowly varying exponential is almost constant on that shell. Figure `images/fig_radius_laws.pdf` shows the four laws at `d = 160` and `d = 1,600`: uniform, the covariance-matched Gaussian, BREAL at the locked mode, and Gibbs with `α = 1` sitting on the uniform shell. The mode at 1 was chosen from that geometry. It is not a value to be replaced after seeing accuracy, and there is no β grid in the confirmatory run.

BREAL members lie inside the ellipsoid by construction. Gaussian members are not required to.

### Core-set

Core-set is greedy k-center on the 160 prototype similarities, with Euclidean distance. The initial 40 labeled images are the starting centers. Each query adds an unlabeled image that maximizes the distance to the nearest center. Ties are broken by `choose_maximum`, so the rule is stochastic only when distances tie. There is no other hyperparameter.

The launched implementation keeps a running vector of nearest-center distances and updates it when one center is added (`update_kcenter`). The timing probe measured the equivalent from-scratch minimum, which at 500 labels costs about 0.56 seconds because it repeats the comparison against every center. One incremental update is that cost divided by the number of centers, and a 460-query trajectory is about half a second. The workload uses the incremental cost.

## Metrics

Areas use the existing trapezoid, divided by the width of the window, the same normalization as `normalized_auc`. The windows are 40–100, 40–200, 200–500, and 40–500. The 40–200 window on the original 4×5 grid is the locked analysis and is not recomputed as a new confirmatory test. The same window on the expanded grid is a secondary description. On the overlapping cells it is also a replication check against the locked areas.

The relative area follows REALITrees equation (9), with Quadratic-UNREAL at ε = 0.10 in the denominator. For a method `m` and a window `K`,

`ρ_m,K = AULC_m,K / AULC_{ε=0.10,K}`.

A ratio below 1 means ε = 0.10 has the larger area. The ratio is computed on each seed, averaged inside the representation, and then summarized like any other nested outcome. A seed with a zero denominator is counted as undefined and is not imputed. The confirmatory tests use differences, which is the scale of the locked analysis. Ratios are reported beside them and are not a second Holm family.

Label efficiency follows the REALITrees construction, with the milestone set extended to the four values requested for this expansion. On each seed the random trajectory defines

`target(p) = accuracy(40) + p · (accuracy(500) − accuracy(40))`

for `p` in {0.50, 0.70, 0.80, 0.90}. Absolute efficiency is the random hitting time minus the method's hitting time. Relative efficiency is `N_rel = n_method / n_random`. A curve that never reaches the target by label 500 has attainment 0. The tables report that nonattainment rate explicitly, by dataset, head, method, and milestone. The code stores the sentinel 501 in the hitting-time column so that a miss sorts after every attained label. The value 501 is a restricted-horizon convention. It is not an observation that the method would have needed 501 labels, and it is not a 501st query. Relative efficiency uses the sentinel only in a column that is flagged `censored`, and the reported summary separates attained seeds from nonattained seeds. A seed is excluded from the efficiency summary only when the random trajectory does not rise, and the number of such seeds is reported. Nonattainment is not a dropped method.

Squared-score error keeps the locked area summary. It stays outside the confirmatory family. The four tolerances stay in the grid. Their comparison with random is descriptive and does not replace ε = 0.10.

Runtime is the wall time of the trajectory and the per-query split into fitting, committee construction, acquisition scoring, and evaluation. The summary is the median and the interquartile range by dataset, head, and method. The probe already separates those pieces. Official-test evaluation was about 0.004 seconds in the earlier step probe and is recorded on every step of the expansion. It is not an acquisition input.

The exact log-volume of `{δ : δᵀ S δ ≤ 2}` is

`log V = log V_d + (d/2) log 2 − (1/2) log det S`,

with `S = H / (ε f*)` and `V_d` the volume of the Euclidean unit ball. For the dense head, `log det S` is `C` times the log-determinant of the shared block, because the full matrix is a Kronecker product and is never formed. Each step records `log V` and `log V − log V_0`, where `V_0` is the ellipsoid at the initial 40 labels of that same trajectory. The unit-disk case `d = 2`, `S = I` has volume `2π`, and the implementation matches that value.

Predictive diversity is recorded at labels 40, 100, 200, 350, and 500, for committee rules. Pairwise Hamming disagreement uses 512 evenly spaced members, indices `floor(i · n / 512)`. Unique hard-label signatures and the effective committee size `exp(−Σ p log p)` use the full committee, on the unlabeled pool, with `p` the total weight of each signature. Weight-entropy of an equally weighted committee equals the committee size, so the predictive effective size is the diversity measure. These checkpoints are the record. Computing the Hamming average on every query would dominate the masked trajectories, and the metric does not need a value at every label.

Agreement with the retrospective reference is the fraction of official-test images on which the current head's argmax matches a quadratic head fit once, per representation and head, on all 1,000 pool labels. The reference is computed after the query is chosen. It is never an acquisition score, a tie break, or a checkpoint rule.

## Statistical protocol

Seeds are averaged inside a representation. Dataset intervals are Student-t on the representation means. Datasets are combined by the existing equal-weight Welch–Satterthwaite rule. A replicate is included when it has at least 3 of its 10 seeds. A dataset is included when it has at least 2 replicates. These are the same absolute thresholds as the locked code. A missing seed is rerun. It is not a reason to change the threshold.

Pointwise ribbons, where a learning curve is drawn, are Student-t across representation means at that label. They are not simultaneous over labels.

The confirmatory Holm family has four tests, all on the 40-to-500 accuracy area, all on the 10×10 grid:

1. Masked ε = 0.10 minus random.
2. Dense ε = 0.10 minus random.
3. Masked ε = 0.10 minus ordinary bootstrap.
4. Dense ε = 0.10 minus ordinary bootstrap.

The new-method family has ten tests and is not pooled with those four. The contrast on each test is ε = 0.10 minus the added rule, on one head, for the 40-to-500 accuracy area. A positive estimate means ε = 0.10 has the larger area, the same sign as the primary family. The five added rules are Gaussian QBC, Gaussian-head BALD, Rashomon-BALD, continuous BREAL, and core-set. Rashomon-BALD entered this family before any expanded accuracy was computed. The original secondary baselines keep their own family of six: ε = 0.10 minus anchored bootstrap, minus margin, and minus leverage, on each head. The ε sweep versus random is Holm-adjusted within a head and does not replace 0.10. Squared-error areas are reported without a confirmatory claim.

The seven-dataset sensitivity that drops Imagenette and Imagewoof remains the prespecified exclusion. It is reported beside the nine-dataset result and is not substituted for it when the nine-dataset result is the less convenient one.

The other windows, the ratios, the label-efficiency milestones, the attainment rates, the runtime summaries, the log-volume path, the diversity checkpoints, and the reference agreement are prespecified descriptions. They use the same nested intervals. They are not added to the four-test family.

Nothing in this list is dropped, added, or reordered after a p-value is seen.

## Continuation

Job `6161660` replayed CIFAR-10, replicate 0, seed 0, for 160 queries, through the existing `run_arm` and the existing `acquisition_seed`. The replay writes nothing under the locked tree. Official-test accuracy is recomputed inside that runner because the runner evaluates before it draws, and the evaluation does not touch the generator. The report stores selected pool rows, tie counts, and margins.

All 18 head-by-method replays match the locked file on all 160 selected rows, all tie counts, and all margins. The margin gap is zero on every query. The report is `data/realpic_prefix_check.json`. A later mismatch on any stochastic rule, on another seed, means that rule's expanded trajectories are fresh runs from label 40, written only in `realpic_expansion`, and the first 160 selected rows of each overlapping cell must still match the locked file.

The new rules have no locked prefix. Job `6161659` continued each of them from a saved Generator state and reproduced the fresh suffix, on a short masked trajectory and a short dense trajectory.

Fast-forward of an original rule, once its prefix replay has matched, rebuilds the generator by replaying the saved tie counts and the known call pattern, checks the generator state against a from-scratch replay of one masked file and one dense file, and only then skips the first 160 committee draws. If that state check fails, the fallback is the fresh run described above. The fallback adds about 69 hours, the historical compute of the locked seed-jobs, which is about 0.4 hours of wall clock at the concurrency below. The planning totals use the fast-forward.

## Implementation plan

The geometry and the acquisition step are in the tree now.

- `src/utils/realpic_geometry.py` holds the Gaussian coordinates, the inverse-CDF radius, the log-volume, the softmax, BALD, the incremental k-center, and the signature entropy. Tests in `src/tests/test_realpic_geometry.py` check the uniform mean `2d/(d+2)`, the Gaussian covariance, the truncated chi-square against a rejection sample, the disk volume, and the incremental k-center. They do not read a test label.
- `experiments/continuous_unreal/realpic_expansion_plan.py` holds the constants, including `REPLICATES = 10` and `AL_SEEDS = 10`, and the path guard.
- `experiments/continuous_unreal/realpic_acquire.py` maps those draws through the existing whitener, scores Gaussian-head BALD and Rashomon-BALD, and records the fraction of Gaussian members outside the ellipsoid.
- `experiments/continuous_unreal/run_realpic_expansion.py` loops the 460 queries. It uses `acquisition_seed` for the original nine rules and the stream tag `realpic-expansion-v1` for the five added rules. It writes only under `realpic_expansion`. Each step records `fit_seconds`, `committee_seconds`, `score_seconds`, `evaluate_seconds`, the outside-ellipsoid fraction, and the generator state. Diversity is recorded at the five checkpoints. Log-volume uses the method's own ε for a quadratic rule and ε = 0.10 otherwise. Agreement, accuracy, and squared error are recorded at every label.

Launch order, when the prefix gate has passed:

1. Train replicates 4–9. One GPU, four cores, 32 GB, two-hour limit, array of 54, no node exclusion. Featurization stays in that allocation. The features are the same if it is split out later. Mean historical allocation is 19.7 minutes, so 54 jobs are 17.7 GPU-hours, about five hours on the four Teslas.
2. Start the active-learning arrays for replicates 0–3 immediately. They read the locked bundles.
3. Start replicates 4–9 as each bundle appears. Nine arrays, tasks 0–99, one task per replicate and seed, all 13 launched methods and both heads inside the task. Medium partition, four cores, 16 GB, four-hour limit. A cap of `%20` on each array is 180 concurrent jobs while all nine arrays are open.
4. The analysis script reads only `realpic_expansion`. It does not open the locked `summary.json` for writing. It writes the nested summaries, the Holm families, and the result figures into this directory.

## Computational feasibility

The snapshot for this assessment was taken on December 15, 2026, around 12:40am Pacific, when the probe and the prefix replay were submitted. The medium partition had about 1,976 idle cores on idle nodes and a few hundred more free on mixed nodes. Four Tesla GPUs were idle. The A6000 node was drained and is not counted. QOS limits are unchanged: 2,000 running jobs, 3,000 submitted, array size 1,001, job count 10,000. Nine arrays of 100 tasks plus 54 GPU jobs are 954 submissions.

The step probe is job `6161659`, CIFAR-10 replicate 0, four threads, a fixed prefix of the pool rather than an acquisition path. The first 40 pool rows are nearly class-balanced (class 6 is absent; the other nine classes have two to seven images). The first masked factorization in the process took 2.5 seconds and is warmup. Later factorizations are 4 to 8 milliseconds. The cost is the draw and the score.

Dense Quadratic-UNREAL at 40, 200, and 500 labels costs 2.10, 1.78, and 1.31 seconds on this probe, in line with the earlier probe (2.10, 1.87, 1.42). Dense Gaussian QBC is slightly cheaper (1.88, 1.64, 1.17) because the draw is one vectorized normal rather than a normalized direction and a radius. Dense BREAL matches the quadratic step (1.98, 1.72, 1.24). Dense Gaussian-head BALD costs 3.98, 3.42, and 2.33 seconds, and dense Rashomon-BALD costs 3.89, 3.36, and 2.28. The extra time is the softmax entropy. Both use the launched committee sizes, 1,024 masked and 8,192 dense, at 4 threads. Masked committee steps are 0.11 to 0.56 seconds after warmup. Core-set from scratch grows from 0.04 seconds at 40 labels to 0.56 seconds at 500, which is why the runner keeps the incremental distance. Every trajectory file records the committee size, the thread count, the partition, and the memory request beside its timings.

Those absolute seconds are not the planning totals. The earlier quadratic probe ran slower than the historical quadratic mean, so each new rule is scaled by the ratio of its probe integral to the quadratic probe integral, and that ratio multiplies the historical quadratic total times the fresh-run shape factor. The shape factors, from the published 40/200/500 probe, are 2.55 for a fresh dense quadratic trajectory and 1.55 for a continuation from 200 to 500. Bootstrap's factors are 3.37 and 2.37, because the draw grows with the labeled set. Flat rules scale with the query count, 2.88 and 1.88.

The launched grid is 900 seed-jobs and fourteen methods. Production trajectories are computed from label 40 through 500, including the pairs that already have a locked prefix, so that every query has a measured fit, committee, score, and evaluation time. A validated generator fast-forward would save about 25 minutes of wall clock and would leave the prefix without those per-query times. The prefix replay remains the reproducibility check. Trajectory compute is about 1,825 hours. Startup at the historical minute per process adds 18 hours. Allocation is about 1,843 hours, about 7,370 core-hours at four cores.

| Component | Hours |
| --- | ---: |
| Dense quadratic, four radii | 569.6 |
| Dense Gaussian-head BALD | 290.8 |
| Dense Rashomon-BALD | 284.8 |
| All masked committee rules | 237.2 |
| Dense bootstrap, both rules | 148.9 |
| Dense continuous BREAL | 147.9 |
| Dense Gaussian QBC | 140.3 |
| Core-set and pointwise rules | 5.8 |
| Total trajectory compute | 1,825 |
| Startup | 18 |
| Allocation | 1,843 |
| GPU, 54 new representations | 17.7 |

At 180 concurrent seed-jobs the active-learning wall clock is about 10.2 hours. At 400 concurrent jobs it is about 4.6 hours. Four hundred jobs ask for 1,600 cores, which fit in the idle pool on this snapshot and should be rechecked on the day the jobs are submitted. The default cap is 180. The GPU wall clock of about five hours overlaps the active learning on replicates 0–3. The 540 jobs on the new representations start as the bundles appear, and that wait fits inside the 8.5 hours.

A fresh job is about 105 minutes of compute. The array requests four hours, which covers the historical tail (the slowest locked seed-job was 1.28 times the mean). Dataset identity is not the cost driver. The earlier audit found 7.3 to 8.0 hours per dataset on the locked grid.

### Committee size

Spearman correlation of acquisition scores against the launched committee, on the same fixed prefix, at 200 labels:

| Rule | Masked, 512 vs 1,024 | Dense, 1,024 vs 8,192 | Dense, 4,096 vs 8,192 |
| --- | ---: | ---: | ---: |
| Quadratic-UNREAL | 0.966 | 0.965 | 0.975 |
| Gaussian QBC | 0.965 | 0.945 | 0.952 |
| Gaussian-head BALD | 0.994 | 0.999 | 1.000 |
| Rashomon-BALD | 0.992 | 0.999 | 1.000 |
| BREAL | 0.944 | 0.925 | 0.944 |

The values below 0.95 are a recorded shortfall. They are not a reason to enlarge the committee and not a reason to shrink it. The launched sizes were fixed before this table existed. The same rule was used when the locked smoke fell short of 0.95 on a few datasets. Full rows are in `tables/committee_spearman.tex` and `data/probe_spearman.csv`.

## What is not submitted

No training array and no trajectory array is submitted with this protocol. The two jobs that ran are the step probe and the prefix replay. Both write under `/homes/simondn/VREAL/logs/` and do not write a trajectory.

Result figures for the expanded learning curves are produced by the analysis script after the trajectories exist. They are not drawn from a model and they are not placeholders. The images in this directory are the design figures: the sample-size comparison, the radial laws, and the workload. The result set, when the run is finished, is the accuracy learning curves, the four area windows, the ratio heatmaps, the label-efficiency and attainment table, the runtime medians, the log-volume paths, the diversity checkpoints, the reference-agreement curves, and the squared-error and ε summaries. Those files join `images/`, `tables/`, and `data/` without replacing the design figures.

## Files

| Path | Contents |
| --- | --- |
| `images/fig_sample_size.pdf` | Model standard error of the four contrasts |
| `images/fig_radius_laws.pdf` | Uniform, Gaussian, BREAL, and `α = 1` |
| `images/fig_workload.pdf` | Trajectory hours by component |
| `tables/design.tex` | Locked factors |
| `tables/sample_size_se.tex` | The standard-error table |
| `tables/workload.tex` | The hour table |
| `tables/committee_spearman.tex` | Score correlations at 200 labels |
| `data/variance_components.csv` | Locked σ² by contrast and dataset |
| `data/sample_size_se.csv` | Model standard errors |
| `data/workload.csv` | Planning hours |
| `data/step_times.csv` | Probe step times |
| `data/probe_spearman.csv` | All committee-size correlations |
| `data/probe_resume.csv` | Suffix match for the four new rules |
| `data/realpic_method_probe.json` | Job 6161659, scores removed |
| `data/realpic_prefix_check.json` | Job 6161660, 18 exact prefix matches |
