# Pre-registration: DIMPSAR leaf recognition, leakage-aware evaluation

Status: DRAFT for approval. Before running `python freeze.py`, the authors must approve this document. The checks
in section 9 are algorithmic and run as part of the study; no manual inspection of images is planned. After freezing,
any change needs an entry in DEVIATIONS.md, as in section 10.

## 1. Questions and contribution

The contribution is a measurement on one published dataset, not a new network. DIMPSAR (Pushpa B R and
Shobha Rani, Data in Brief, 2023) has been used for deep-learning classification before, and random-split
inflation has been reported for other leaf and plant datasets. This study asks the following questions on DIMPSAR.

Q1 (primary). How well do five ImageNet-pretrained models (four CNNs, one of them lightweight, and one transformer) classify the
78 classes, on a split that keeps near-duplicate images together, and do the architecture rankings hold on a second random assignment of the
same groups?

Q2 (leakage, paired). When the same test images are scored by a model trained on a random split and by a model
trained on the grouped split, how much more accurate is the random-split model on images whose near-duplicate
was in its training set, compared with images that had none?

Q3 (sensitivity). Does the leakage measure depend on the near-duplicate thresholds?

Q4 (baseline). Do the deep models outperform a classical hand-crafted feature baseline on the same test images?

Q5 (calibration). Are the models calibrated on held-out data, and does one temperature fitted on validation
images correct any miscalibration?

## 2. Data and cleaning (prepare_data.py)

The dataset is read-only. Cleaning, in order: unreadable files; byte-identical copies (MD5), with conflicting
copies removed entirely; near-duplicates, found by a 64-bit difference hash (dHash) within 4 bits and confirmed by a
64-bit DCT perceptual hash (pHash) within 8 bits, grouped by complete linkage; groups that span classes
(removed and listed); classes with fewer than 10 images (excluded and listed). Every exclusion is counted
in `dataset_audit.json`.

The thresholds (dHash 4, pHash 8) are carried over from the pilot analysis and are not tuned on test results.
Section 8 (A5) reports how the candidate groups and the leakage effect change across a grid of thresholds.

## 3. Splits

- GROUPED (primary): whole near-duplicate groups go to one split. Targets 70 / 15 / 15 per class. Assignment
  is greedy, largest groups first, each group to the split furthest below its target, with a seeded tie-break
  (seed 42).
- GROUPED_R2 (replicate): the same groups, assigned again with seed 7. Used only for Q1's robustness check.
- NAIVE (control): stratified random split of individual images (seed 42), groups ignored.

Every split must contain every class, or the study stops.

## 4. Models

Torchvision architectures with ImageNet weights: EfficientNet-B0 (IMAGENET1K_V1), ResNet-50 (IMAGENET1K_V2),
ConvNeXt-Tiny (IMAGENET1K_V1), Swin-T (Swin_T_Weights.IMAGENET1K_V1, a transformer comparator) and MobileNetV3-Large
(MobileNet_V3_Large_Weights.IMAGENET1K_V1, a lightweight model relevant to field deployment). The architectures are
compared on equal terms: same seeds, same protocol, same hyper-parameters. The two additions were made after the
internal review and before the freeze, so they are part of this pre-registered design and need no DEVIATIONS.md
entry. No architecture is designed or modified by this study.

A classical baseline (hand-crafted colour, texture and shape features with multinomial logistic regression) is
included for Q4. Its regularisation strength is chosen on validation macro-F1 from {0.01, 0.1, 1, 10}.

## 5. Training protocol (identical for every deep model)

AdamW, peak learning rate 3e-4, weight decay 1e-4, batch 32, 2-epoch linear warm-up then cosine decay, at most 30
epochs, early stopping after 8 epochs without improvement in validation macro-F1, label smoothing 0.1, inverse-
frequency class weights, mixed precision. Augmentation for training images only: random resized crop (scale 0.6–1.0),
horizontal and vertical flips, colour jitter. Evaluation: resize to 256, centre crop 224. Training is configured
for determinism (cuDNN deterministic, fixed data-loader generator); bit-identical reruns are expected on the same
hardware and software, but are not guaranteed elsewhere.

No hyper-parameter was tuned on the test split. The protocol is the same for all five architectures; a reviewer
may ask whether a different learning rate would favour one architecture, and the paper should say so.

## 6. Seeds

Every deep run uses seeds 0, 1, 2, 3 and 4. This applies to the five architectures on the grouped split, to the
replicate split, to every ablation, to the naive-split control, and to the cross-scoring of naive models.

## 7. Model selection and test-set use

Validation macro-F1 selects the epoch. The best-validation checkpoint is restored, and validation and test
probabilities are written once. The test split is not used for any decision, including the choice of the
architecture to report as primary. The ablations use EfficientNet-B0 because it is the smallest of the three
full-size CNNs, which keeps the compute budget feasible; this was fixed in advance, not chosen by results.

## 8. Endpoints and analyses

Primary endpoint: macro-F1 on the grouped test split, mean and SD over five seeds, for each architecture.

- A1 (Q1, architectures). For each of the ten architecture pairs and each seed: McNemar test on the same test images, and a paired
  bootstrap 95% CI (2,000 resamples of test images) of the macro-F1 difference. A difference is reported as
  supported only if its CI excludes zero AND its Holm-adjusted McNemar p-value is below 0.05. The architecture
  ranking is reported as robust if the same pair is supported for a majority of seeds.
- A2 (Q1, replicate). The same comparisons on the replicate split. The ranking of architectures by mean macro-F1
  is compared between the primary and replicate splits. Agreement is reported; disagreement is reported as a
  finding about split-dependence.
- A3 (Q2, paired leakage, primary). On the grouped test images, for each seed: the naive-split EfficientNet-B0 model
  and the grouped-split EfficientNet-B0 model are both scored. Effect = mean over twin images of (naive correct minus
  grouped correct), minus the same quantity over non-twin images. "Twin" means the image's near-duplicate group has
  a member in naive training. The non-twin subgroup is a control for training-set composition. Bootstrap 95% CI over
  images. Direction pre-registered: a positive effect means the random-split model benefits from near-duplicates in
  training. Summary across seeds: mean, SD, and how many seeds have a CI excluding zero.
- A4 (Q2, observational). Within the naive test set only: accuracy on twin images minus accuracy on non-twin images.
  This is reported as an association, not an effect, because twin and non-twin images may differ in other ways.
- A5 (Q3, thresholds). Near-duplicate groups recomputed for each setting in the grid {(2,4), (4,8), (6,10)}
  (dHash, pHash). For each setting we report the groups, cross-class groups, the naive-test twin fraction (`threshold_sensitivity.csv`), and the paired leakage effect of A3 with its per-seed CIs (`leakage_threshold_sensitivity.csv`).
  No model is retrained: the twin definition changes, and the same predictions are used. The primary row uses the frozen
  groups in splits.csv, which reproduce the audit. Regrouping the cleaned images does not reproduce those groups
  (see DEVIATIONS.md, 2026-12-16), so the regrouped primary setting is reported as a diagnostic only. Rule: the leakage direction is reported as robust to
  thresholds if the mean effect has the same sign at all three settings.
- A6 (Q4, baseline). The classical baseline against every deep run on the same test images: McNemar and a paired
  bootstrap CI of the macro-F1 difference (baseline minus model), Holm-adjusted across all comparisons.

- A7 (Q5, calibration). Temperature fitted on validation images only, applied to test images. Expected calibration
  error (15 bins) and NLL before and after, mean and SD over seeds.
- A8 (ablations). Each ablation against the full EfficientNet-B0 model on the same seeds: McNemar, Holm-adjusted.
  The ablation differences are descriptive. The no_pretrain ablation uses the same 30-epoch budget as the others,
  so it may not converge; its result is an upper bound on the cost of removing pretraining, and the paper must say so.

Secondary metrics: top-5 accuracy, macro precision and recall, balanced accuracy, Cohen's kappa, Matthews
correlation coefficient, NLL, ECE. Mean and SD over seeds; no CIs; descriptive. Per-class F1 and the most frequent
confusions are descriptive.

## 9. Checks before submission

- Threshold robustness (algorithmic, part of the study): A5 above. This replaces any visual review of near-duplicate
  groups. The threshold grid is fixed in advance; the primary setting is not chosen by results.
- Data consistency (algorithmic): the audit counts and the twin set at the primary setting must reproduce, and the
  stages stop otherwise.
- Novelty: the authors confirm, with a literature search, which parts of the design are new. The random-split
  inflation has been reported for other leaf and plant datasets. The paper's claim is limited to DIMPSAR and to the
  paired measurement in A3.
- Generative-AI use: the manuscript must state how any AI tool was used, as MDPI requires.

## 10. Deviations policy

Any change to this document, config.py or the code after freezing must be recorded in DEVIATIONS.md, with the date,
the item changed, the reason, whether any result already exists, and who approved it. The study is then re-frozen
with `python freeze.py --refreeze`. A change made after training has started is reported in the paper.

## 11. Out of scope for this freeze

- Grad-CAM or other explainability methods: not included. Adding them needs a pre-registered stage and a check of
  the attention maps against leaf regions.
- Background or segmentation analysis: not included.
- External validation on MediLeaf-23: not included. The class mapping needs botanical checks that this study does
  not carry out. A future study can add it with its own pre-registration.
- Figures: produced after the results are final.

## 12. Expected compute

Deep-learning runs: 25 main (5 architectures x 5 seeds), 25 replicate, 25 ablation (5 ablations x 5 seeds of
EfficientNet-B0), 5 naive (EfficientNet-B0). That is 80 training runs. Cross-scoring (predict_cross.py) and the
threshold grid need inference or hashing only. On an RTX 3060, one run of about 30 epochs
took roughly 25–30 minutes in the earlier pilot, so the whole study is on the order of 35–45 hours (an estimate, not measured on this hardware), with
deterministic cuDNN settings possibly adding time. The classical baseline and the threshold grid run on the CPU.
