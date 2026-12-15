# REALPIC expansion: decisions, checks, and deviations

This file records choices made while implementing the approved design. It does not change the design in response to a result.

## December 15, 2026, before any expanded test accuracy

The approved grid is 10 representations, 10 seeds, nine datasets, both heads, and labels 40 through 500. Rashomon-BALD was added to that grid, bringing it to 14 acquisition methods. The new-method Holm family is ten tests, ε = 0.10 minus each added method on each head. A positive estimate means ε = 0.10 has the larger 40-to-500 accuracy area.

Gaussian-head BALD is the softmax of quadratic scores at temperature 1, with the covariance-matched Gaussian as the expectation. The implementation records that this is not a Bayesian neural-network posterior.

Gaussian committee members that fall outside the ellipsoid are kept. Each Gaussian query records the fraction outside.

The hitting-time sentinel 501 means the milestone was not attained by label 500. Summaries report the nonattainment rate. The sentinel is not described as a labeling requirement.

Continuous BREAL uses α = d − 1, so the radial mode is at whitened squared radius 1 and the mean squared radius is d/(d−1). The temperature depends on the dimension of the head.

Production trajectories are computed from label 40 even for pairs that already have a locked prefix. That choice keeps a per-query runtime for every label. It costs about 25 minutes of wall clock relative to a generator fast-forward. Locked files are only read. Each new trajectory stores the generator state after every query so a later continuation can resume.

Runtime records include the committee size, 4 threads, the medium partition, and the 16 GB request. Training uses one Tesla, 4 cores, and 32 GB, with no node exclusion.

Replicates 4 through 9 are written under `models/realpic_expansion` and `realpic_expansion/bundles`. Replicates 0 through 3 reuse the locked bundles.

The cluster jobs that implement this file are recorded below as they are submitted and as they finish.

## Checks and the first training submission

Continuous BREAL on the CIFAR-10 replicate 0 fit, 256 members, stayed inside the ellipsoid. At dimension 160, α = 159, the maximum quadratic form was 1.398 and the mean was 1.000 against d/(d−1) = 1.006. At dimension 1,600, α = 1,599, the maximum was 1.116 and the mean was 0.998 against 1.001. The covariance-matched Gaussian left 46.1% of the masked members and 51.2% of the dense members outside the ellipsoid. Those members are kept and the fraction is recorded.

The prefix replay of the new runner matched the locked selected rows, tie counts, and margins for random, both bootstrap rules, margin, leverage, and Quadratic-UNREAL ε = 0.10, on both heads, CIFAR-10 replicate 0 seed 0, 160 queries, maximum margin gap 0. The uniform random-stream pattern matches `volume_points` and `dense_volume_points`. Resuming from the saved generator state reproduced the fresh selections and the final state for masked ε = 0.10, masked Gaussian QBC, masked Gaussian-head BALD, dense ε = 0.10, and dense Rashomon-BALD. The report is `data/launch_checks.json`. Job 6161661.

Training array 6161662 failed in about five minutes. `write_split` still called the locked `assert_writable`, which correctly refused `models/realpic_expansion`. No checkpoint was written. The writer now uses the expansion path check for that directory and keeps `assert_writable` for every locked path. The replacement array is 6161671.

## Launched grid

The first wave-1 arrays (6161676, 6161678, 6161720, 6161722, 6161724, 6161726, 6161728, 6161730, 6161732) were cancelled after several tasks died in `reference_predictions`. Seed-jobs for the same representation shared one temporary filename, and one `replace` moved the file another process was about to publish. No locked file was touched. The writer now uses a private temporary name that includes the process id. Those arrays were cancelled so the race could not hit the remaining representations. Partial `.jsonl` files stay in place and the replacement jobs resume from them.

Wave 1, replicates 0–3, reads the locked bundles and recomputes from label 40. Nine arrays, tasks 0–39, at most 20 at a time: 6161895, 6161896, 6161897, 6161898, 6161899, 6161900, 6161901, 6161902, 6161903.

Wave 2, replicates 4–9, starts when that dataset's six training tasks succeed. Nine arrays, tasks 40–99, at most 20 at a time: 6161677, 6161679, 6161721, 6161723, 6161725, 6161727, 6161729, 6161731, 6161733. The dependencies are `afterok` on 6161671 tasks `6d` through `6d+5`.

Each acquisition job asks for 4 cores, 16 GB, and 5 hours on the medium partition. Training asks for one GPU, 4 cores, 32 GB, and 2 hours, with no node exclusion.

## Completion, December 15, 2026

Training array 6161671 finished all 54 tasks. The acquisition arrays finished with 25,200 complete trajectory files and no failed task in the replacement waves. The overlap check compared 3,240 locked prefixes, the original nine rules on both heads for replicates 0–3 and seeds 0–4, and every selected-row sequence matched.

The summary is job 6164108. It used the script that was committed before any expanded accuracy was read. No sample size, committee size, temperature, ε, or method list was changed after the estimates were computed. The estimates are in `results.md`. The value 501 remains a restricted-horizon convention. Gaussian committee members outside the ellipsoid were kept; across the finished Gaussian trajectories the mean outside fraction is 0.441 masked and 0.481 dense.
