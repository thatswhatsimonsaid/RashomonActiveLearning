# Checkpoint-selection sensitivity

This is an additional exploratory analysis of the six saved 40-epoch ProtoPNets. It does not retrain a network, and it does not replace the checkpoint rule used in the 40-epoch comparison. Official-test accuracy and active-learning outcomes were not inputs to the choice.

Active learning uses prototype similarities. A last-only epoch updates the original classification head and leaves the backbone, the add-on, and the prototypes where the preceding projection put them. The inherited rule still prefers any last-only file over any projection file. The question is whether selecting the embedded checkpoint with the highest filename validation accuracy changes those similarities, and, where it does, whether the active-learning comparison moves.

## Rule

Among the saved embedded checkpoints, take the highest validation accuracy written in the filename. If two files tie, take the later epoch, then the filename. The phase name does not break a tie. The directory listing was checked against the inventory before any model was scored.

Fifty-four embedded checkpoints were saved. Each run has three representation groups, one per projection. Inside a group, the backbone, the add-on, and the prototype tensors match exactly. The original classification head is the parameter that changes from one last-only file to the next. Files in different groups do not match: the largest absolute difference in a representation parameter is about 0.99.

## What the rule selects

| Dataset | Replicate | PR #41 file | Highest-validation file | Similarities |
| --- | ---: | --- | --- | --- |
| KMNIST | 0 | `12_last_only_0.9800` | `21_project_0.9840` | different |
| KMNIST | 1 | `37_last_only_1.0000` | `37_last_only_1.0000` | identical |
| CIFAR-10 | 0 | `36_last_only_0.8920` | `36_last_only_0.8920` | identical |
| CIFAR-10 | 1 | `37_last_only_0.8640` | `37_last_only_0.8640` | identical |
| Imagewoof | 0 | `11_last_only_0.5340` | `21_project_0.5760` | different |
| Imagewoof | 1 | `11_last_only_0.5460` | `21_project_0.5800` | different |

KMNIST replicate 1 has four last-only files at validation accuracy 1.000. The later epoch is 37, which is the file already used. Those four files share the third projection's prototypes. Both CIFAR-10 replicates already sit on the last-only file with the highest filename accuracy, and that file shares the third projection's prototypes. No bundle was built for these three runs, and active learning was not repeated. Their differences are zero because the similarities are the same.

The three changed runs move from the first projection to the second. On Imagewoof the second projection is the best saved validation accuracy, and the third projection is lower (0.564 and 0.574). On KMNIST replicate 0 the second projection is 0.984 and the third is 0.982. No last-only file after the second projection was saved in these three runs, so the selected file is the projection itself.

## Supervised ProtoPNet accuracy

Recomputed validation accuracy matches the filename on the newly selected files. Official-test accuracy was scored after the file had been chosen.

| Dataset | Replicate | Validation, PR #41 | Test, PR #41 | Validation, new file | Test, new file |
| --- | ---: | ---: | ---: | ---: | ---: |
| KMNIST | 0 | 0.980 | 0.942 | 0.984 | 0.951 |
| Imagewoof | 0 | 0.534 | 0.552 | 0.576 | 0.563 |
| Imagewoof | 1 | 0.546 | 0.550 | 0.580 | 0.570 |

All three newly selected files are higher on the checkpoint metric and on the official test. The other three runs are unchanged, at validation/test 1.000/0.959, 0.892/0.854, and 0.864/0.858.

## Active learning

The rerun uses the same splits, the same initial labeled sets, the same seeds, both heads, and the four methods: random, ordinary bootstrap, margin, and Quadratic-UNREAL at ε = 0.10. Random acquisition does not read the features, so its acquired rows match the PR #41 trajectories. Its accuracy still changes, because the test similarities change. The other three methods leave the PR #41 query at the first or second acquisition.

Accuracy AULC is the normalized area on labels 40–200. Entries are percentage points. "Change" is the new checkpoint minus the PR #41 checkpoint. The gap columns are UNREAL minus the named baseline.

| Cell | Baseline | Gap, PR #41 | Gap, new file | Change | Seed changes |
| --- | --- | ---: | ---: | ---: | --- |
| KMNIST r0 masked | random | +3.42 | +1.62 | −1.80 | −1.92, −1.68 |
| KMNIST r0 dense | random | +0.42 | +0.11 | −0.31 | −0.41, −0.21 |
| Imagewoof r0 masked | random | +1.32 | +1.06 | −0.26 | −2.70, +2.19 |
| Imagewoof r0 dense | random | +0.63 | +0.15 | −0.48 | −0.42, −0.54 |
| Imagewoof r1 masked | random | +0.16 | +1.49 | +1.33 | +1.06, +1.59 |
| Imagewoof r1 dense | random | −0.70 | +0.72 | +1.41 | +0.16, +2.67 |

On masked KMNIST replicate 0, every method's accuracy area rises, and random rises by more than UNREAL. The UNREAL-minus-random gap shrinks on both seeds, from about +3.4 percentage points to about +1.6, and stays positive. The gaps against bootstrap and margin stay within 0.3 percentage points of zero. This is the same shape as the four-epoch versus 40-epoch result on masked KMNIST: a stronger representation, a smaller acquisition gap.

Imagewoof replicate 0 does not have a stable change. Its masked gap against random moves by −2.70 percentage points on one seed and +2.19 on the other. The dense gap against random shrinks on both seeds, by 0.42 and 0.54. Imagewoof replicate 1 moves the other way: the gap against random grows on both seeds for both heads. On the dense head the PR #41 gap is −0.70 and the new gap is +0.72.

The initial quadratic head, at the shared 40 labels, rises on KMNIST replicate 0: masked by 12.2 and 6.6 percentage points, dense by 6.1 and 1.9. It does not rise on Imagewoof. Of the eight Imagewoof head-by-seed values, six fall. The largest drop is 3.9 percentage points and the largest rise is 3.3. A higher ProtoPNet validation accuracy and a higher official-test accuracy did not produce a higher quadratic head at 40 labels on Imagewoof.

## Predictive Hamming distance

At 40 labels the quadratic committee's median pairwise Hamming distance, averaged over the two seeds, moves as follows. The labeled set at 40 labels is the shared initial set, so this comparison is the representation rather than a later acquired set.

| Cell | PR #41 | New file |
| --- | ---: | ---: |
| KMNIST r0 masked | 0.034 | 0.010 |
| KMNIST r0 dense | 0.005 | 0.003 |
| Imagewoof r0 masked | 0.213 | 0.230 |
| Imagewoof r0 dense | 0.082 | 0.082 |
| Imagewoof r1 masked | 0.194 | 0.216 |
| Imagewoof r1 dense | 0.083 | 0.080 |

The KMNIST committee gets tighter. The Imagewoof masked committee gets slightly wider. The dense committee stays the less diverse of the two in every cell. At 100 and 200 labels the KMNIST masked quadratic distances stay lower under the new file (0.021 to 0.007 at 100 labels; 0.020 to 0.005 at 200). Imagewoof at those budgets changes sign across replicates.

## Cost

No ProtoPNet was trained. Scoring and featurizing the three changed checkpoints took 9, 13, and 16 minutes on one GPU each. Each active-learning task, including the diversity snapshots, took about 13 minutes. Six tasks ran at once.

## What this adds

Choosing the best saved validation checkpoint changes the prototype similarities in three of the six runs, and it leaves them unchanged in the other three. Where the similarities change, supervised ProtoPNet accuracy rises on both the validation split and the official test. The active-learning gap does not follow that rise. Masked KMNIST's advantage over random shrinks on both seeds. Imagewoof's two replicates move in opposite directions, and one of them changes sign across its two seeds. The higher-validation representation is not, by itself, a reason to expect a larger UNREAL advantage.

Figures and the seed-level tables are in `experiments/continuous_unreal/checkpoint_selection_output/`.
