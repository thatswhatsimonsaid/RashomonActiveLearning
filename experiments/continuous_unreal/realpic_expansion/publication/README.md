# REALPIC figures

Every PDF and PNG under `manuscript/`, `presentation/figures/`, and `supplementary/` is written by `experiments/continuous_unreal/build_realpic_figures.py`. The three slides in `presentation/primary/` are written by `experiments/continuous_unreal/plot_primary_presentation.py` from the committed curve and area tables. Nothing in the image files is edited by hand. The 25,200 trajectories, the locked initial study, and the prespecified contrast tables are not modified. The script reads those tables, recomputes each stored mean, both ends of the 95% interval, and the raw p-value from the trajectory cache, and stops if any of them differs by more than 1e-8. Holm values are read from the stored family and are not recomputed. On this build the largest absolute gap was 9.3e-12. `experiments/continuous_unreal/test_realpic_figure_lock.py` hashes the prespecified tables and checks the four confirmatory primary rows, including their Holm values.

Twenty-four of 1,800 seed-by-head pairs had a random curve that did not rise. Those pairs are excluded from the hitting-time summaries, as in the prespecified efficiency table.

## Regenerate

From a checkout that can see the finished trajectory JSON files, build the cache, then draw the figures. The cache is derived. It is not part of the prespecified analysis, and building it does not fit a model or choose a query.

```bash
PYTHONPATH=. python experiments/continuous_unreal/extract_realpic_figure_data.py \
  --root /homes/simondn/VREAL \
  --workers 8
PYTHONPATH=. python experiments/continuous_unreal/build_realpic_figures.py \
  --cache results/study_vision_continuous/realpic_expansion/publication_cache/figure_cache.npz \
  --locked-data experiments/continuous_unreal/realpic_expansion/data \
  --output experiments/continuous_unreal/realpic_expansion/publication
```

The first command writes `results/study_vision_continuous/realpic_expansion/publication_cache/figure_cache.npz` under `--root`. `plot_realpic_publication.py` calls the same drawing entry point.

The masked accuracy slide, the dense accuracy slide, and the side-by-side primary heatmap do not need that cache. They read `publication/data/accuracy_absolute.csv` and `publication/data/aulc_difference_by_dataset.csv`.

```bash
PYTHONPATH=. python experiments/continuous_unreal/plot_primary_presentation.py
```

Those three slides show only VREAL at ε = 0.10, random, and ordinary bootstrap. The heatmap displays VREAL minus the baseline, in percentage points of normalized 40–500 area, with green when VREAL is larger. It does not change the stored contrasts.

## How to read the figures

REALPIC at ε = 0.10 is the thick solid orange line inside each head. Colors follow one palette, and line style is a second channel so rules whose curves lie on top of each other stay separable. Legends sit outside the panels. Manuscript pages use a tight bounding box. Presentation files are 13.333 by 7.5 inches, exported as PDF and as PNG at 300 DPI, and the legend is inside that canvas.

Accuracy is shown as a percentage. Each dataset has its own y-axis, taken from the displayed curves and their pointwise bands, and the figure says that the scales differ. The matched pair uses, for each dataset, the same limits on the masked and dense heads. Those limits still differ across datasets.

Pointwise bands are Student-t intervals across the ten representation means. Seeds are averaged inside the representation first. The bands are not simultaneous over labels.

Two signs are in use, and each figure names the one it uses.

- Confirmatory forests and the stored tables use REALPIC minus the named rule. A positive value means REALPIC has the larger 40-to-500 accuracy area.
- Heatmaps and relative traces use the competitor minus REALPIC. On the diverging scale, green means the competitor is above REALPIC and red means it is below. A ratio is centered at 1, and a ratio below 1 means REALPIC has the larger area.

## What is prespecified

The normalized 40-to-500 accuracy-area analysis is unchanged. The figures that report it read the stored estimates:

- The primary family, the new-method family, and the secondary family, each with its own Holm adjustment.
- The ε-versus-random sweep, Holm-adjusted within the head.
- The seven-dataset sensitivity that drops Imagenette and Imagewoof.
- The windows 40–100, 40–200, and 200–500. These rows are stored and are not in the confirmatory family. The 40–500 contrast is the primary family. In the late window, both ordinary-bootstrap intervals include zero.

The ratio of accuracy areas, competitor over REALPIC, is the prespecified ratio drawn per dataset. It does not add a test.

## What is exploratory

These displays were asked for after the grid was complete. They are labeled as such and are not in a Holm family.

- Accuracy at 100, 200, and 500 labels, as a level and as a paired difference from REALPIC. `supplementary/final_accuracy_contrasts.tex` is the equal-weight difference at 500 labels. It does not replace the area analysis.
- Another radius minus REALPIC. The prespecified ε family compares each radius with random.
- The uniform-versus-Gaussian by vote-entropy-versus-BALD interaction.
- Label-efficiency boxes with REALPIC in the denominator. The target is still the one defined by the paired random curve. The boxes use seeds on which both the method and REALPIC reached that target, so they are a selected subset. The nonattainment bars are the unrestricted rate. `label_efficiency_restricted_horizon_vs_realpic.csv` reports the same comparison with the sentinel 501 left in the ratio. 501 means the target was not reached by 500 labels. It is not an observed labeling requirement and it is not plotted as a hitting time.
- Dividing the recorded log-volume change by the head dimension, 160 or 1,600.

## What the records do not contain

No further active-learning simulation was run, and no missing series was interpolated.

- Gaussian-head BALD and Rashomon-BALD do not store pairwise disagreement on each query. That field is written only for vote-entropy scores. Both BALD rules do have pairwise Hamming, unique signatures, and effective committee size at the five diversity checkpoints.
- Random, margin, leverage, and core-set draw no committee, so they have none of those diversity fields.
- The diversity checkpoint at 500 labels is a different measurement. Labels 40, 100, 200, and 350 use the acquisition committee on the unlabeled pool. Label 500 uses a side-stream committee on all 1,000 pool images, because the final evaluation does not score a query. The figures mark that point with a diamond and do not connect it to the earlier series.
- Vote-entropy disagreement stops at 499 labels for the same reason.
- Dense bootstrap uses 1,024 members. The other dense committee rules use 8,192, so raw unique-signature and effective-size counts are not comparable across that gap. Every acquisition job used 4 cores, 16 GB, and the medium partition. The runtime figure prints the committee size.

## Layout

`manuscript/figures` and `presentation/figures` hold the main PDF and PNG pairs. `supplementary/figures` holds the comprehensive traces, the endpoint heatmaps, the representation-level efficiency distributions, and the remaining diagnostics. Captions are in the `captions.tex` next to each folder. `inventory.md` says what each stem shows. `data` holds the CSV tables written with the figures, including the per-dataset area ratios and differences, the exploratory endpoint contrasts, and both efficiency summaries.
