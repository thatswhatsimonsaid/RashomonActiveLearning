# REALPIC publication figures

These figures are drawn from the finished 25,200 trajectories. The trajectories, the prespecified contrast tables, and the Holm families were not edited. Rebuilding the figures checks those stored contrasts and stops if a recomputed mean differs by more than 1e-8. The check on this build differed by at most 3.5e-18. Twenty-four of 1,800 seed-by-head pairs had a random curve that did not rise, the same count as the prespecified efficiency table.

Quadratic-UNREAL at ε = 0.10 is the reference inside each head. Two signs are in use, and they are named on every figure.

- Confirmatory forests and the stored tables use ε = 0.10 minus the named rule. A positive value means ε = 0.10 has the larger accuracy area.
- Heatmaps and relative traces use the competitor minus ε = 0.10. Red means the competitor is worse than ε = 0.10. Green means it is better. A ratio below 1 has the same reading.

Pointwise bands are Student-t intervals across the ten representation means at that label. They are not simultaneous over labels. A missing seed does not arise in this grid: every cell has ten seeds.

## What is prespecified, and what was asked for afterward

Prespecified, and drawn from the stored analysis or from the same estimator:

- Absolute accuracy, squared-score error, and full-pool reference agreement.
- The 40-to-500 accuracy area, including the four confirmatory contrasts, the ten added-method contrasts, the six secondary contrasts, the ε-versus-random sweep, and the seven-dataset sensitivity that drops Imagenette and Imagewoof.
- The ratio of accuracy areas, competitor over ε = 0.10.
- Label efficiency against the paired random curve, with nonattainment separate from the attained ratios. A miss by label 500 is the sentinel 501. That value is a restricted-horizon convention, not a labeling requirement, and it is not plotted as a hitting time.
- Trajectory runtime, the per-step split into fit, committee, score, and evaluation, and the committee size. Every acquisition job used 4 cores, 16 GB, and the medium partition.
- Log volume minus its value at 40 labels.
- Diversity at labels 40, 100, 200, 350, and 500.
- The windows 40–100, 40–200, and 200–500 for ε = 0.10 minus random and minus ordinary bootstrap. Early in the prose below is 40–200. Late is 200–500.

Exploratory, computed after the grid existed, and not added to a Holm family:

- The per-dataset heatmaps. The confirmatory tests are equal-weight across datasets. A cell is a dataset mean, not a new test.
- ε minus 0.10, as opposed to the prespecified ε-minus-random family.
- The uniform-versus-Gaussian by vote-entropy-versus-BALD interaction contrast.
- All-method heatmaps on the early and late windows.
- Hitting-time ratios with ε = 0.10 in the denominator. The milestone is still the one defined by the paired random curve.
- Dividing the log-volume change by the head dimension, 160 masked and 1,600 dense. The recorded series is the undivided change.

## Early and late windows

These numbers are the stored window table, in percentage points. They are not in the confirmatory family.

| Window | Head | Contrast | Estimate | 95% interval |
| --- | --- | --- | ---: | --- |
| 40–200 | Masked | ε = 0.10 minus random | +1.41 | [1.21, 1.60] |
| 40–200 | Masked | ε = 0.10 minus ordinary bootstrap | +0.22 | [0.16, 0.27] |
| 40–200 | Dense | ε = 0.10 minus random | +0.23 | [0.15, 0.31] |
| 40–200 | Dense | ε = 0.10 minus ordinary bootstrap | +0.18 | [0.12, 0.24] |
| 200–500 | Masked | ε = 0.10 minus random | +1.42 | [1.24, 1.60] |
| 200–500 | Masked | ε = 0.10 minus ordinary bootstrap | +0.03 | [−0.00, +0.06] |
| 200–500 | Dense | ε = 0.10 minus random | +0.19 | [0.13, 0.25] |
| 200–500 | Dense | ε = 0.10 minus ordinary bootstrap | +0.03 | [−0.01, +0.06] |

The random contrasts stay positive in both windows. The ordinary-bootstrap intervals in the late window include zero. The 40–100 rows are in the same figure and the same CSV.

## What the records do not support

No further active-learning simulation was run.

- Gaussian-head BALD and Rashomon-BALD do not store a pairwise-disagreement value on each query. That field is written only for vote-entropy scores. Both BALD rules do have pairwise Hamming, unique signatures, and effective committee size at the five diversity checkpoints.
- Random, margin, leverage, and core-set draw no committee, so they have none of those three diversity fields.
- The checkpoint at 500 labels is not the same measurement as the checkpoints at 40, 100, 200, and 350. The earlier four use the acquisition committee on the unlabeled pool. The final record does not draw a query, so label 500 uses an independent side-stream committee on all 1,000 pool images. The diversity figures mark that point separately.
- Vote-entropy disagreement stops at 499 labels, because the evaluation at 500 labels does not score a query.
- A disagreement or diversity value at every label, on one measurement, would require redrawing the committees. That pass was not run.

## Layout

`manuscript/figures` holds the main PDF and PNG pairs, with captions in `manuscript/captions.tex`. `supplementary/figures` holds the remaining pairs, with captions in `supplementary/captions.tex`. `data` holds the CSV behind every drawn number. The curve files store the representation-level mean and the pointwise interval at every label from 40 through 500.

To rebuild, extract arrays on the machine that holds the trajectories, then plot:

```bash
python experiments/continuous_unreal/extract_realpic_figure_data.py --root /homes/simondn/VREAL --workers 8
python experiments/continuous_unreal/plot_realpic_publication.py \
  --cache results/study_vision_continuous/realpic_expansion/publication_cache/figure_cache.npz \
  --locked-data experiments/continuous_unreal/realpic_expansion/data \
  --output experiments/continuous_unreal/realpic_expansion/publication
```

The cache is a derived file. It is not part of the prespecified analysis.
