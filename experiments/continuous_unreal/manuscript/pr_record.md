# Research record

No earlier pull request, commit, or result directory was rewritten for this package. The manuscript branch starts at the checkpoint-selection tip and only adds `experiments/continuous_unreal/manuscript/`.

## Pull requests that hold the vision study

The vision stack is linear. Each pull request is based on the previous branch.

| PR | Branch | Base | Tip | What it holds |
| --- | --- | --- | --- | --- |
| 16 | `cursor/vision-protopnet-bdc0` | `main` | | Reference cosine ProtoPNet |
| 22 | `cursor/open-vision-datasets-bdc0` | the branch of 16 | | Ten-class dataset loaders |
| 24 | `cursor/continuous-unreal-pilot-bdc0` | the branch of 22 | `b97321e` | Disjoint two-dataset pilot, then the locked nine-dataset replication, its analysis, and the Overleaf export. The GitHub title still names the two-dataset pilot |
| 37 | `cursor/clustered-unreal-diagnostics-bdc0` | the branch of 24 | `3b9e377` | Predictive-equivalence diagnostics. No new trajectories |
| 38 | `cursor/clustered-unreal-pilot-bdc0` | the branch of 37 | `ee9131e` | Masked clustered pilot, 48 trajectories, and the ProtoPNet provenance audit |
| 40 | `cursor/representation-schedule-sensitivity-bdc0` | the branch of 38 | `13cdd9e` | The 40-epoch design, written before the accuracies |
| 41 | `cursor/forty-epoch-sensitivity-bdc0` | the branch of 40 | `d0f10c0` | The 40-epoch results, 96 new trajectories |
| 42 | `cursor/checkpoint-selection-sensitivity-bdc0` | the branch of 41 | `953a484` | Highest-validation checkpoint check, 48 new trajectories, and the first integrated findings note |

There is no pull request 39 in the vision stack. Pull requests 15–20 and 26–36 on this repository are the regression Rashomon line. They are not part of this vision record and their results are not in these tables.

GitHub does not rebase a stacked pull request when its parent moves. The commits above are the branch tips at the time this package was assembled.

## Trajectory accounting

A full trajectory labels the pool from 40 images through 200 and records 160 queries.

| Set | Full trajectories | Where they live | Counted in the confirmatory 3,240 |
| --- | --- | --- | --- |
| Locked replication | 3,240 | cluster `quadratic_replication/{dataset}` | yes |
| Smoke, three queries, seed 0 | 162, plus 9 `stability.json` | cluster smoke directory | no |
| Clustered pilot, new paths only | 48 | `clustered_pilot_output/` | no |
| Forty-epoch acquisition | 96 | cluster `schedule_sensitivity/` | no |
| Checkpoint selection, changed cells | 48 | cluster `checkpoint_selection/` | no |

The locked product is \(9 \times 4 \times 5 \times 2 \times 9 = 3{,}240\). The cluster count is 360 full files per dataset.

The 4-epoch controls used in the schedule contrast are the matching locked files: three datasets, two replicates, two seeds, two heads, and four methods. They are a subset of the 3,240 and are not added again. The three checkpoint cells whose similarities did not change were not rerun and have no second trajectory file.

New full trajectories after the lock: \(48 + 96 + 48 = 192\).

All full trajectories in the vision program: \(3{,}240 + 192 = 3{,}432\).

Diagnostics are not trajectories. That includes the 72 replayed committees, the provenance audit of 36 models, diversity JSON, geometry JSON, and `stability.json`. An earlier glob of `seed*.json` returned 3,402 because it included the 162 smoke files. Method names contain underscores, so an underscore count does not separate smoke from full runs. The separator is `query_count`.

## Slurm jobs already finished

These jobs are part of the record. They were not rerun for this package.

- Forty-epoch training array 6146308 saved the 40 epochs and failed in scoring because `prototype_tensors` is a parameter. The score was corrected and rerun as 6147360 and 6147384. Training was not repeated.
- Forty-epoch acquisition 6147386 completed. The earlier dependent job 6146309 was cancelled with the failed training array.
- Checkpoint bundles 6148000 tasks 0, 1, and 2 completed.
- Checkpoint acquisition 6148005 tasks 0 through 5 completed.

## Known inconsistencies

- Pull request 24’s title names the two-dataset pilot. The branch also contains the nine-dataset replication. The title was left unchanged.
- The Proto-RSet README uses “Prototypical-Part Models.” The CVPR paper, and this package, use “Prototypical-Part Networks.”
- The NeurIPS HTML abstract for ProtoPNet has listed “Daniel Tao” and a different author order. The arXiv record and the paper PDF list Chaofan Tao, and the bibliography follows that record.
- A settings note says the separation cost is skipped. This trainer includes it, with coefficient 0.08.
- `fig_aulc_heatmap` in the locked export is absolute accuracy area, on a sequential color scale. Relative comparisons use `fig_aulc_gap` and the exploratory heatmaps, with a diverging scale centered at zero.
- The local Python used to assemble the package cannot import PyTorch, so the training tests were not collected here.
