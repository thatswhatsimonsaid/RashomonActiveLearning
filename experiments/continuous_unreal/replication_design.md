# Quadratic-UNREAL replication design

Status: design for review. No representation training and no trajectory array are submitted with this document. The cross-entropy Continuous-UNREAL pilot stays paused (`continuous_pilot_allowed` remains false).

The two-dataset study is frozen. Its trajectories, comparison, pilot, mechanism study, dense-head study, validation, and checkpoints stay where they are. This design does not reread them to choose a dataset, a backbone, or an epsilon.

## Frozen study

Exact uniform Quadratic-UNREAL at the prespecified ε = 0.10 has a paired fresh-test accuracy advantage over random on CIFAR-10 for both heads, after Holm adjustment across the four dataset-by-head tests. The masked CIFAR-10 normalized accuracy AULC difference is +1.12 percentage points, [+0.34, +1.90], Holm p = 0.021. The dense CIFAR-10 difference is +0.46, [+0.15, +0.77], Holm p = 0.021. STL-10 masked is +0.08, [−0.57, +0.73], and STL-10 dense is −0.05, [−0.84, +0.74]; both Holm p-values are 1. Margin sampling beats ε = 0.10 on masked CIFAR-10 (−0.93, Holm p = 0.011 in the 16-test competitor family). Squared-error AULC is higher than random in every cell. Those intervals are the 25 active-learning seeds 25–49 on one representation and one pool per dataset. Analysis code is commit `864255d`. Result JSON remains on the cluster under `results/study_vision_continuous/quadratic_trajectories/`.

## What the replication keeps

- Exact uniform sampling of the quadratic Rashomon set, masked and dense, with λ = 1e-4 on the squared Euclidean norm.
- The same predictor in every arm: the exact ridge minimizer, refit after each acquired image.
- The nine acquisition settings: random, ordinary bootstrap, anchored bootstrap, margin on the fitted scores, ridge leverage, and Quadratic-UNREAL at 0.05, 0.10, 0.20, and 0.50.
- ε = 0.10 versus random as the primary contrast. The sweep is reported in full and does not replace 0.10.
- The labeling path from 40 to 200, one image per query.
- Committee sizes from the finished study: 1,024 for the masked head and both bootstraps, 8,192 for dense Quadratic-UNREAL. A Spearman diagnostic is recorded for every new representation and does not change these sizes. The CIFAR-10 dense shortfall at 8,192 (minimum replicate Spearman 0.9495) stays on the record.
- SqueezeNet 1.0, ImageNet initialization, the verify schedule, 16 prototypes per class, 56-pixel images, and `class_specific=False`, which is the configuration of the frozen CIFAR-10 and STL-10 checkpoints.
- Normalized accuracy AULC on the integer label axis from 40 to 200 as the primary metric. Squared-error AULC and threshold attainment are secondary.

## Datasets and the split rule

A dataset is included when every class has at least 150 official training images, so the existing split can place 100 images in the pool and 50 in checkpoint validation and still leave a representation-training remainder. Counts below were read from the cluster archives on December 2, 2026. All nine original vision datasets pass. The rule is structural. Accuracy, overlap, and architecture do not add or remove a dataset.

| Dataset | Train | Min class (train) | Representation labels | Min remainder | Official test | Min class (test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 50,000 | 5,000 | 48,500 | 4,850 | 10,000 | 1,000 |
| STL-10 | 5,000 | 500 | 3,500 | 350 | 8,000 | 800 |
| SVHN | 73,257 | 4,659 | 71,757 | 4,509 | 26,032 | 1,595 |
| Fashion-MNIST | 60,000 | 6,000 | 58,500 | 5,850 | 10,000 | 1,000 |
| Imagenette | 9,469 | 858 | 7,969 | 708 | 3,925 | 357 |
| MNIST | 60,000 | 5,421 | 58,500 | 5,271 | 10,000 | 892 |
| KMNIST | 60,000 | 6,000 | 58,500 | 5,850 | 10,000 | 1,000 |
| USPS | 7,291 | 542 (digit 8) | 5,791 | 392 | 2,007 | 147 (digit 7) |
| Imagewoof | 9,025 | 580 (English foxhound) | 7,525 | 430 | 3,929 | 224 |

Within one replicate the three official-train roles are disjoint: representation training, checkpoint validation, and the acquisition pool. Projection uses representation-training images only. Pool labels are spent by active learning, from the initial 40 through the cap of 200. Validation labels select the checkpoint and are not an evaluation set. The evaluation population is the entire official test split on every dataset, so the test is not a further 50-per-class sample.

The CIFAR-10 and STL-10 official test images were scored under the frozen checkpoints. The new checkpoints still train only on their own representation-training indices. Those two datasets therefore have prior evaluation exposure; the other seven do not.

## Representation labels and pretrained overlap

The representation-label budget is the official training split minus 1,500 images. It is a different budget from the 40–200 active-learning axis, and it differs by dataset: 3,500 labels on STL-10, 5,791 on USPS, 48,500 on CIFAR-10, 71,757 on SVHN.

`construct_backbone` defaults to `pretrained=True`. The frozen trainer calls it that way for SqueezeNet 1.0. Imagenette and Imagewoof are FastAI 160px releases of ImageNet synsets, so their training-folder photographs are ImageNet training images. Under this backbone, images that the split assigns to representation training, validation, or the pool have already entered the trunk's pretraining. Their official validation images are the ImageNet validation split.

CIFAR-10, STL-10, and Fashion-MNIST use photographs or drawings that are not ImageNet images. Their class names overlap ImageNet categories. SVHN, MNIST, KMNIST, and USPS do not share ImageNet image identity.

The primary analysis keeps all nine datasets and records this overlap as a covariate. A sensitivity recomputes the two co-primary means after removing Imagenette and Imagewoof. That sensitivity is declared here, before any run. It does not extend to any other dataset.

## Independent replicates, and how independent the images are

Proposed size: R = 4 representation replicates and S = 5 active-learning seeds nested in each replicate. Split seeds are 11, 12, 13, and 14, distinct from the frozen study's split seed 0. Each seed redraws the pool, the validation slice, and the representation-training remainder, then trains a new ProtoPNet. The five active-learning seeds are 0–4 inside that fixed pool. All nine acquisition settings and both heads share the initial 40, the pool, the test images, and the objective. Ties stay uniform among exact maxima.

R = 4 is the proposed outer sample because the independent unit of the new claim is the representation-and-pool replicate, and because the GPU cap below is the planning constraint. It is not chosen from an accuracy target. S = 5 estimates the within-replicate seed dispersion. The frozen 25-seed intervals stay the record of seed noise on one pool; they are not reused as replicates.

`train_vanilla_cosine.run` currently fixes `SEED = 1234` inside the function. Before any launch, an optional seed argument has to be threaded through, defaulting to 1234 so the frozen call is unchanged. The replication will set that seed equal to the split seed. One training is run per split. The replicate variance therefore mixes three sources: which images sit in the pool, which images sit in representation training, and the optimization draw. A crossed design with two trainings on each split would separate the optimization draw, at twice the GPU cost. That crossed design is not part of this proposal.

Independent splits still share images. For a class of size N and a pool of 100, two independent pools have expected intersection 10,000 / N. Expected pairwise pool overlap:

| Dataset | Shared pool images | Share of the 1,000-image pool | Smallest-class training-set overlap |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 20.0 | 2.0% | 97% |
| SVHN | 15.3 | 1.5% | 97% |
| Fashion-MNIST | 16.7 | 1.7% | 97% |
| MNIST | 16.7 | 1.7% | 97% |
| KMNIST | 16.7 | 1.7% | 97% |
| Imagenette | 105.7 | 10.6% | 83% |
| Imagewoof | 113.2 | 11.3% | 74% |
| USPS | 145.1 | 14.5% | 72% |
| STL-10 | 200.0 | 20.0% | 70% |

On CIFAR-10 the pools are nearly distinct, while two representation-training sets still share about 97% of their images, because the pool and validation slice remove only 150 images from a class of 5,000. On STL-10 the pools share about 200 images and the training sets share about 70%. Forcing the four pools, and their training sets, to be image-disjoint would shrink the representation budget below the frozen 100/50/remainder split on STL-10, USPS, Imagewoof, and Imagenette. This design keeps that budget fixed and reports the overlap.

## Estimands

Let δ_{d,h,r,s} be the paired difference, in percentage points, of normalized accuracy AULC on labels 40 through 200 between ε = 0.10 and random, for dataset d, head h, replicate r, and active-learning seed s.

The replicate summary is the mean over the S seeds. The dataset estimate Δ_{d,h} is the mean of the R replicate summaries. The co-primary estimands are the equal-weight means across the nine datasets,

μ_h = (1/9) Σ_d Δ_{d,h},

one for the masked head and one for the dense head. Datasets are a fixed closed set. μ_h is the average on these nine, with each dataset weighted equally, under new draws of the representation, the pool, and the nested seeds. It is not an average over a future population of vision tasks.

Dataset-level intervals use a one-sample t on the R replicate means, degrees of freedom R − 1 = 3. The critical value is 3.182. This interval follows the representation and the pool. The active-learning seeds enter through the replicate mean.

The co-primary test treats the nine dataset estimates as independent. The variance of μ_h is the average of the nine dataset variances of Δ_{d,h}. Degrees of freedom use the Satterthwaite approximation from those nine variance estimates. Holm adjustment is applied across the two heads. A nested bootstrap percentile interval, 10,000 draws, resampling replicates and then seeds inside the drawn replicate, is reported beside the t interval. The prespecified decision follows the Satterthwaite t test. When the bootstrap interval and the t interval disagree about zero, both are written down.

The same estimator is used for the secondary families below. Squared-error differences and threshold differences do not enter the accuracy families.

### Families, in order

1. Co-primary, Holm across 2. Equal-weight μ_h for ε = 0.10 minus random, separately by head.
2. Dataset report, Holm across 18. The nine-by-two values of Δ_{d,h} for the same contrast. Every dataset and both signs are reported.
3. Competitors, Holm across 8. Equal-weight mean of ε = 0.10 minus ordinary bootstrap, anchored bootstrap, margin, and ridge leverage, separately by head.
4. Epsilon sweep, Holm across 4 within each head. Equal-weight mean of each of 0.05, 0.10, 0.20, and 0.50 minus random. The sweep does not change the primary setting.
5. Sensitivity. Families 1–4 recomputed on the seven datasets other than Imagenette and Imagewoof. This is a separate report, not a replacement of the nine-dataset primary.

### Secondary outcomes

Squared-error AULC uses the same paired differences, replicate means, and equal-weight dataset mean. It is reported with its sign. In the frozen study the squared-error difference and the accuracy difference moved in opposite directions.

Threshold attainment uses a target computed from the random arm of the same seed:

T_{d,r,s} = A_random(40) + 0.5 (A_random(200) − A_random(40)).

When the random arm ends at or below its value at 40 labels, the target is the random accuracy at 200. The hitting time is the first label count at which the curve reaches the target. A curve that never reaches it scores 201. The estimand is the paired difference of these horizon scores. Reach counts (both, only ε = 0.10, only the comparison arm, neither) are reported with the mean. The absolute thresholds from the frozen study, 0.65 / 0.70 / 0.72 on CIFAR-10 and 0.50 / 0.55 / 0.56 on STL-10, are a continuity check on those two datasets only.

### Variance components

For each dataset and head, method of moments on the paired accuracy differences:

σ²_seed = mean within-replicate variance,

σ²_rep = max(0, variance of replicate means − σ²_seed / S).

These components are descriptive. They explain how much of a seed-only interval was carrying representation and pool variation. They do not decide which dataset is kept.

### Scale inherited from the frozen masked CIFAR-10 contrast

The published interval [+0.34, +1.90] around +1.12 has half-width 0.78 on 25 seeds. With t_{24, 0.975} = 2.064, the seed standard deviation is about 1.89 percentage points. A mean of S = 5 seeds then has standard error about 0.85 if that cell's seed dispersion carries over. Four such replicate means have a standard error of about 0.42 when the between-replicate variance is zero, and the t_3 multiplier 3.18 makes a half-width of about 1.3 percentage points. The nine-dataset mean is smaller by about a factor of three when the dataset variances match. Between-replicate variance widens every one of these figures. This arithmetic plans the resolution of the design. It is not a criterion for dropping a dataset or an epsilon.

## Computational estimate

Measured costs, from the frozen study, used as the planning rates:

- One trajectory task is one seed, one dataset, both heads, nine methods, and 160 queries. On CIFAR-10 with the dense committee at 8,192, job 6111174 took about 22–27 minutes. The planning rate is 30 minutes.
- Bundle preparation, geometry, and the stability diagnostic for one CIFAR-10 representation took about 18 minutes in job 6106935, including a forward pass over 9,500 test images. SVHN's official test has 26,032 images, so the planning rate is 40 minutes per representation.
- The verify-schedule trainer is allocated 2 hours and one GPU by `train_disjoint.sbatch`. A measured elapsed time for that allocation is not in the frozen logs used here, so the plan uses the cap.

| Stage | Units | Rate | Total |
| --- | ---: | ---: | ---: |
| ProtoPNet training | 9 × 4 = 36 | 2 h GPU cap | 72 GPU-hours at the cap |
| Bundle, geometry, stability | 36 | 40 min CPU | 24 CPU-hours |
| Trajectory tasks | 9 × 4 × 5 = 180 | 30 min CPU | 90 CPU-hours |
| Trajectory wall clock at 10-way concurrency | 18 waves | 30 min | about 9 hours |

The committee cost depends on the pool size (1,000), the 160-dimensional representation, and the committee size. Those are the same on every dataset, so the 30-minute rate is the planning figure for all nine. Featurizing the official test is extra and is covered by the 40-minute bundle allowance.

## Before a launch, and only after this plan is accepted

- Add the optional trainer seed, default 1234.
- Extend the disjoint trainer and the bundle builder from CIFAR-10 and STL-10 to the other seven datasets, writing a new output directory and refusing the frozen directories.
- Keep `continuous_pilot_allowed` false.
- Submit nothing from this document.
