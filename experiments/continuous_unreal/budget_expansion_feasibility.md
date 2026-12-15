# Feasibility of a larger REALPIC replication

This note is a planning audit. It does not change the locked nine-dataset replication, and it does not start that expansion. REALPIC here means the vision study: Quadratic-UNREAL on a frozen SqueezeNet ProtoPNet, as specified in `replication_plan.py`. The locked grid is 9 datasets, 4 representation replicates, 5 active-learning seeds, labels 40 through 200, both heads, and nine acquisition methods: 3,240 full trajectories.

The three proposed expansions, each holding the other two at the locked values, and the combined grid:

| Design | Representations | Seeds | Final labels | Queries |
| --- | ---: | ---: | ---: | ---: |
| Locked | 4 | 5 | 200 | 160 |
| More representations | 10 | 5 | 200 | 160 |
| More seeds | 4 | 25 | 200 | 160 |
| Longer budget | 4 | 5 | 500 | 460 |
| Combined | 10 | 25 | 500 | 460 |

A query is one newly labeled pool image. The pool has 1,000 images, so 500 labels leaves 500 unlabeled. The 460 figure is 500 minus the initial 40, not 500 minus 200. An extension of a finished trajectory adds the 300 queries from 201 through 500.

## What the cluster can hold right now

Inspected on the cluster at 12:12am Pacific on Tuesday 15 December 2026. The user's queue was empty. Six jobs from other work were running on the whole cluster.

The account association `clusters_sponsor` on QOS `normal` allows 2,000 running jobs and 3,000 submitted jobs. `MaxArraySize` is 1,001, so a design with more than 1,000 tasks needs more than one array. The medium partition allows 7 days. The GPU partition allows 14 days. Scheduling is `select/cons_tres` with `CR_CORE_MEMORY`, so several jobs share a node until cores or memory run out.

Idle capacity at that moment:

- GPU: `cls-cmp-gpu1` and `cls-cmp-gpu2` are idle, 2 Tesla GPUs and 8 cores each. That is 4 GPUs. `cls-cmp-pdlgpu1` (3 A6000 GPUs) is drained. Do not count it.
- Medium CPU: about 2,030 idle cores on 45 idle nodes, plus a few hundred free cores on mixed nodes. Node sizes are 24, 28, 48, and 52 cores, with 192 to 384 GB.
- The historical trajectory jobs asked for 4 cores and 16 GB and used about 0.7 to 1.1 GB (`MaxRSS` on the `.batch` step). Cores bind before memory. Dropping the memory request below 16 GB does not add concurrency while the job still asks for 4 cores.
- Training jobs asked for 1 GPU, 4 cores, and 32 GB. Completed `.batch` steps used about 7 to 10 GB.

The historical trajectory arrays were submitted with `%2`, and nine dataset arrays ran together, so only about 18 seed-jobs ran at once. That is well under what the idle nodes can take. A practical cap that still leaves room for other users is 200 simultaneous 4-core seed-jobs (800 cores). Four hundred is still inside the idle pool. Two hundred is the planning number below.

## Historical runtimes

### Representation training and feature extraction

The successful training array is `vreal_repl_train`. Thirty-six completed tasks, one per dataset and replicate, on 3–6 December 2026. An earlier array on 2 December failed and is not in these times. Four tasks in the successful array were rerun; the times below are the completed allocations. Each allocation trains the locked four-epoch ProtoPNet and then writes the bundle. The feature-extraction figure is the clock time from the last saved checkpoint to the bundle file. The training figure is the allocation minus that gap, so it includes job startup.

| Dataset | Allocation, mean (min) | Training plus startup (min) | Feature extraction (min) | Bundle size |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 23.5 | 16.0 | 7.5 | 15 MB |
| STL-10 | 18.8 | 10.4 | 8.3 | 12 MB |
| SVHN | 29.0 | 18.7 | 10.3 | 36 MB |
| Fashion-MNIST | 21.6 | 14.0 | 7.6 | 15 MB |
| Imagenette | 23.5 | 14.4 | 9.1 | 6.5 MB |
| MNIST | 19.4 | 12.8 | 6.6 | 15 MB |
| KMNIST | 11.4 | 8.3 | 3.1 | 15 MB |
| USPS | 8.0 | 4.6 | 3.4 | 4 MB |
| Imagewoof | 21.9 | 14.7 | 7.2 | 6.5 MB |

Sum of the 36 completed allocations: 11.8 GPU-hours. The slowest single allocation was SVHN replicate 3, 35 minutes. Feature extraction is a large share of the short datasets (USPS, KMNIST) and about a third of CIFAR-10. It runs inside the GPU allocation today, so a GPU sits idle during a CPU forward pass. Splitting that pass onto the medium partition does not change the features and frees the Tesla cards. With only 54 new representations it is a modest saving, on the order of 6 GPU-hours.

These times are the locked four-epoch schedule. They are not the 40-epoch sensitivity.

### Active-learning trajectories

Each locked seed-job (`vreal_repl_traj`, 180 completed tasks, 6–7 December 2026) runs 18 trajectories in one process: 2 heads times 9 methods. Mean allocation 24.2 minutes (minimum 20.3, maximum 30.9). The sum of the `seconds` fields inside the 3,240 trajectory files is 69.0 hours, which is 23.0 minutes of compute per seed-job. The remaining minute is process startup.

Trajectory compute is almost the same on every dataset (7.3 to 8.0 hours for the 360 trajectories of that dataset). The method and the head dominate, not the dataset.

| Head and method | Trajectories | Total hours | Mean per trajectory |
| --- | ---: | ---: | ---: |
| Dense, each quadratic epsilon | 180 | 12.1 | 4.0 min |
| Dense, ordinary or anchored bootstrap | 180 | 4.7 | 1.6 min |
| Masked, bootstrap or quadratic | 180 | 1.7 to 1.9 | 0.6 min |
| Random, margin, leverage, either head | 180 | 0.05 to 0.16 | a few seconds |

Dense Quadratic-UNREAL at the four radii is 48.4 of the 69.0 hours, about 70 percent. Both dense bootstrap rules are another 9.3 hours. Everything masked, plus random, margin, and leverage, is the rest.

The one-step probe (job `6161658`, CIFAR-10 replicate 0, 4 threads, no files written under `results/`) separates a step into the fit, the committee draw, the pool score, and the official-test evaluation. The test evaluation is about 0.004 seconds on 10,000 images. The fit is a few milliseconds. The cost is the draw and the score.

| Step, CIFAR-10 | 40 labels | 200 labels | 500 labels |
| --- | ---: | ---: | ---: |
| Dense quadratic ε = 0.10 | 2.10 s | 1.87 s | 1.42 s |
| Masked quadratic ε = 0.10 | 0.37 s | 0.28 s | 0.22 s |
| Dense ordinary bootstrap | 0.54 s | 0.64 s | 0.85 s |
| Masked ordinary bootstrap | 0.20 s | 0.24 s | 0.40 s |
| Dense margin | 0.003 s | 0.003 s | 0.003 s |

For quadratic committees the draw is essentially constant and the score falls in proportion to the number of unlabeled rows. Extending the budget therefore costs less than `460/160` times the original. For bootstrap the draw grows with the labeled set, because each member resamples that set, and the score still shrinks. Bootstrap steps get more expensive. Margin and random stay negligible. The first random trajectory in a process is sometimes slower; that is warmup, not the acquisition rule.

Applied to the historical totals, a continuation from 200 to 500 labels costs about 1.72 times the original trajectory compute (119 hours on top of 69). A fresh run from 40 to 500 costs about 2.72 times the original (188 hours for the same 3,240 trajectories). A linear scaling in the query count would have said 1.88 and 2.88. The probe is one node and one representation. The bootstrap curve from that probe reproduces the historical CIFAR-10 dense-bootstrap total (94 seconds predicted, 95 observed). The quadratic probe was slower than the historical quadratic mean, so the quadratic factor uses the probe's split between draw and score, scaled onto the historical total, rather than the probe's absolute seconds.

## Whether a finished trajectory can be continued

The labeled set at 200 images can be rebuilt exactly. Each locked file stores `initial_labeled_positions`, every `selected_pool_row`, and the `acquisition_stream` integer from `acquisition_seed(dataset, replicate, al_seed, head, method)`. The bundle that holds the pool order is still on the cluster.

The numpy Generator state at label 200 was not saved. Continuing without recomputing the first 160 queries is exact only if that state can be rebuilt.

The stream is deterministic. `run_arm` in `run_quadratic_replication.py` seeds one Generator and then, at every query:

- random calls `rng.integers` once
- margin and leverage call `choose_maximum`, which always calls `rng.choice` on the tied rows, including a tie of size 1
- bootstrap and quadratic draw a committee and then call `choose_maximum`

The committee draw consumes a data-independent number of Generator calls for quadratic sampling (`volume_points` loops `rng.normal` and `rng.random`; the dense sampler uses one vectorized call of each). Bootstrap consumes `rng.choice` calls whose sizes depend on the labeled count and, for the anchored rule, on which classes are present. Both of those are determined by the saved history. `choose_maximum` advances the Generator by an amount that depends on the tie count, which is also saved.

So a fast-forward is possible on numpy 1.26.4, which is the cluster environment (`torch` 1.13.1+cu117). It is not safe to assume it across a numpy upgrade. It is also not safe to change the call pattern. Vectorizing the masked `volume_points` loop would draw the same distribution and a different sequence, and would not reproduce the locked labels.

The required check, before any production continuation, is small and writes outside the locked tree:

1. Replay one masked and one dense quadratic trajectory from the saved seed for 160 queries.
2. Require every `selected_pool_row` to match the locked file.
3. Fast-forward a second Generator using only the saved tie counts and the known call pattern.
4. Require `bit_generator.state` to match the replayed Generator.

If that passes, the continuation loads the labeled set at 200 and keeps going to 500. The first 160 queries are not recomputed. If it fails, the reproducible fallback is to rerun from label 40 through 500 in a new file and require the prefix through 200 to match. That fallback costs the 2.72 factor instead of the 1.72 factor. Either way the locked JSON is not opened for writing.

`assert_writable` currently allows only paths that contain `quadratic_replication`, `replication`, or `replication_schedule_sensitivity`. A new output directory needs to be added to that allow-list before a continuation job will run. The continuation must not use `trajectory_dir`, which points at the locked files. `run_seed` also skips a file that already exists; that guard is not a license to point the new job at the locked directory.

New seeds 5 through 24 and new replicates 4 through 9 do not need a continuation. Their seeds are already fixed by `stream_seed` under `vreal-replication-v1`: `split`, `train`, `initial`, and `acquire`. No new random source is required. Changing `PLAN_ID` would make those streams disagree with a later continuation of seeds 0 through 4. Keep the plan id.

The accuracy area from 40 to 200 labels stays the confirmatory summary. An area from 40 to 500 is a new estimand. It should not be pooled into the locked Holm family.

## Variance, and where extra seeds actually help

The locked summary at `results/study_vision_continuous/quadratic_replication/summary.json` already stores the method-of-moments split from `variance_components`. Seeds are nested in representations. The tables below are the paired accuracy area of ε = 0.10 minus random, in percentage points of standard deviation (`100 * sqrt(sigma2)`). A zero representation component means the between-replicate sum of squares was no larger than the seed noise, so the moment estimate sits on the boundary.

| Dataset | Masked seed sd | Masked representation sd | Share of today's replicate-mean variance that is still seed noise |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 1.25 | 0 | 1.00 |
| STL-10 | 2.32 | 0.30 | 0.92 |
| SVHN | 0.79 | 0.18 | 0.80 |
| Fashion-MNIST | 1.26 | 1.26 | 0.17 |
| Imagenette | 1.28 | 0.93 | 0.28 |
| MNIST | 0.28 | 0.10 | 0.61 |
| KMNIST | 1.34 | 0 | 1.00 |
| USPS | 0.45 | 0.55 | 0.12 |
| Imagewoof | 1.71 | 0 | 1.00 |

The dataset estimate averages the five seeds first. Its variance is `(sigma2_rep + sigma2_seed / S) / R`. Extra seeds shrink only the second term. Extra representations shrink both terms, and they raise the degrees of freedom of the dataset *t* interval from 3 to 9. The critical value falls from 3.18 to 2.26. Seeds do not raise that degrees of freedom, because they are averaged away before the *t* interval.

Model standard error of the equal-weight mean of the nine masked-minus-random dataset estimates:

| Representations | Seeds | Pairs per dataset | Standard error | Pairs relative to the lock |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 5 | 20 | 0.137 pp | 1 |
| 10 | 5 | 50 | 0.086 pp | 2.5 |
| 4 | 10 | 40 | 0.117 pp | 2 |
| 10 | 10 | 100 | 0.074 pp | 5 |
| 4 | 25 | 100 | 0.104 pp | 5 |
| 10 | 25 | 250 | 0.066 pp | 12.5 |

Ten representations and five seeds cut this standard error further than four representations and 25 seeds, at a quarter of the pair count. The datasets that set the equal-weight error are Fashion-MNIST, STL-10, and Imagenette. Fashion-MNIST and USPS are already representation-dominated at five seeds. Twenty-five seeds barely move them. KMNIST, CIFAR-10, and Imagewoof are seed-dominated, so more seeds do tighten those three dataset estimates. They are not the binding ones for the nine-dataset mean.

The same pattern holds for the dense-minus-random contrast, which is smaller and already representation-noisy on STL-10. The masked comparison with ordinary bootstrap has a Welch degrees of freedom near 5.5 because the dataset estimates disagree. More representations help that. More seeds on the same four representations do not add dataset-level degrees of freedom.

A longer budget does not shrink the standard error of the locked 40-to-200 area. It answers whether the gap is still present after 200 labels. In the locked curves the masked lead over ordinary bootstrap is gone by 150 and 200 labels, while the lead over random is still there at 200. That is the reason to extend the budget, if one is needed.

## Cost of each expansion

A seed-job is one representation, one seed, both heads, and all nine methods. Allocation time uses the historical mean plus the measured startup, scaled by the probe.

| Seed-job | Compute | Allocation |
| --- | ---: | ---: |
| Locked, 160 queries | 23.0 min | 24.2 min |
| Continuation, 300 more queries | 39.6 min | 40.8 min |
| Fresh run, 460 queries | 62.7 min | 63.9 min |

GPU time for a new representation uses the historical mean, 19.7 minutes, so 54 new representations are 17.7 GPU-hours. On 4 Teslas that is about 4.5 hours of wall clock, or about 5 to 6 hours if the SVHN tasks land together and one or two tasks are rerun.

| Expansion | New GPU allocations | GPU-hours | New seed-jobs | AL allocation-hours | Wall clock at 200 concurrent seed-jobs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 new representations, budget unchanged | 54 | 17.7 | 270 at 24 min | 109 | GPU about 5 h; AL about 0.5 h |
| 20 new seeds, representations unchanged | 0 | 0 | 720 at 24 min | 291 | about 1.5 h |
| Extend the locked 180 seeds to 500 | 0 | 0 | 180 at 41 min | 123 | about 0.6 h |
| Same extension if the fast-forward fails and the 160 queries are replayed | 0 | 0 | 180 at 64 min | 192 | about 1.0 h |
| Combined, with a successful fast-forward | 54 | 17.7 | 2,250 | 2,326 | about 12 h, GPU overlapped |

The combined 2,250 seed-jobs are 180 continuations, 720 fresh long runs on the existing representations, and 1,350 fresh long runs on the new representations. At 4 cores that is about 9,300 core-hours. At 200 concurrent jobs the AL wall clock is 2,326 / 200 ≈ 12 hours. At 400 concurrent jobs it is about 6 hours. The 1,350 new-representation jobs cannot start until the bundle exists, and those bundles finish over the GPU window. That delay fits inside the 12-hour figure. It would matter only if the AL concurrency were high enough to finish every available job before the last bundle.

Two thousand running jobs is the association cap. Core count binds first. Array tasks must be split below 1,001. One array per dataset is 10 × 25 = 250 tasks and fits.

Restricting the new work to the primary rules (random, ordinary bootstrap, margin, and ε = 0.10) would keep those comparisons exact and drop about 70 percent of the AL time, because three of the four dense quadratic radii are most of the cost. That is a scope choice, not a computational approximation. The full nine-method grid is what the totals above assume.

## Optimizations that keep the acquisition rule

These do not change who gets labeled, provided the checks below are actually run.

- Continue from the saved labeled set after the Generator-state check. This is the difference between 123 and 192 allocation-hours on the locked seeds.
- Keep 4 threads and the same numpy. A different BLAS thread count can change a float reduction and, on a tie at `1e-12`, the chosen row.
- Do not vectorize the masked sampling loop. It would be faster and it would not be the same sequence.
- The pool score is a deterministic function of the committee weights. A single float64 matrix product can replace the chunk loop of 256 if one step's hard labels match the chunked labels exactly. The score is about half to two-thirds of a dense quadratic step at the start of the budget and about half at 500 labels. That is the largest remaining exact speedup, and it is not yet measured as a wall-clock factor. The fit is already negligible, so a rank-one Gram update is not worth the numerical risk.
- Ask trajectory jobs for 4 GB, not 16 GB, so a memory limit cannot become binding on a crowded node. Keep 4 cores.
- Remove the `%2` throttle. The machines, not the science, were waiting.
- Train on a GPU and featurize on CPU. The bundle is the same function of the checkpoint.
- Write new replicates to `models/replication/{dataset}/replicate{4..9}` and new trajectories to a new directory. `run_seed` refusing an existing file is not sufficient if the path is the locked directory.

## Recommended order

The combined grid fits in one overnight on the capacity that was idle on 15 December. The statistically useful order is not "seeds first."

1. Run the two-trajectory Generator check. It is a few minutes of CPU and it decides whether the locked seeds are continued or replayed.
2. Train replicates 4 through 9 on the four Teslas, four at a time. Featurize off the GPU if that split is ready; otherwise leave featurization in the GPU job. The wall clock is about five hours either way.
3. Spend the CPU pool on the continuation to 500 labels and on the new seeds for the existing four representations. Those jobs do not wait on training.
4. As each new bundle appears, start its seeds.
5. Stop at 10 seeds per representation unless a dataset-level question requires 25. Ten representations and ten seeds reach a model standard error of 0.074 pp on the masked-minus-random mean. Ten and 25 reach 0.066 pp and cost 2.5 times as many pairs. The jump from 5 to 25 seeds on only four representations is the expensive way to buy a smaller reduction.
6. Leave the locked JSON, checkpoints, and bundles where they are. Report the 40-to-500 curves as a separate estimand.

Set the CPU cap from the idle-core count on the day the jobs go in. Two hundred concurrent 4-core jobs is enough for a roughly 12-hour combined run and leaves more than half of the idle medium cores free. If the queue is still empty after the first hour, raising the cap toward 400 cuts the AL wall clock toward 6 hours.
