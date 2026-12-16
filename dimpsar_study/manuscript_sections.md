# DIMPSAR transfer-learning study: Methods, Results, Limitations and Code and Data Availability

Draft sections for the manuscript. Every number below was read from the study's result files. Table and figure numbers refer to the files in `results/`.

## 2. Materials and Methods

### 2.1 Dataset and cleaning

We used the DIMPSAR dataset of Indian medicinal-plant leaf images (6,900 image files, 80 classes). All files were readable. We removed 41 byte-identical duplicate images. We then grouped near-duplicate images with a difference hash (dHash, Hamming distance at most 4) and confirmed each candidate pair with a perceptual hash (pHash, distance at most 8). Groups were formed by complete linkage. Two groups spanning two classes were removed, which removed 4 images. Two classes with fewer than 10 images (Lemongrass and Pepper, 8 images each) were excluded. The final dataset contains 6,839 images in 78 classes, with between 39 and 177 images per class (median 79).

### 2.2 Data splits

We compared two splitting strategies. A grouped split assigns whole near-duplicate groups to one partition only, giving 4,788 training, 1,038 validation and 1,013 test images (0.700, 0.152 and 0.148). A naive stratified random split, which ignores groups, gives 4,787, 1,026 and 1,026 images. In the naive split, 54 of 1,026 test images have a near-duplicate in the training partition. Splits were fixed with seed 42. A replicate grouped split with seed 7 was used as a robustness check.

### 2.3 Models and training

Five ImageNet-pretrained convolutional and transformer architectures were fine-tuned: EfficientNet-B0, ResNet-50, ConvNeXt-Tiny, Swin-T and MobileNetV3-Large. The classifier head was replaced for the 78 classes. All models used AdamW (learning rate 3e-4, weight decay 1e-4), batch size 32, a two-epoch linear warm-up followed by cosine decay, at most 30 epochs, and early stopping with patience of 8 epochs on validation macro-F1. We used label smoothing of 0.1, inverse-frequency class weights, and mixed precision. Training images were augmented with random resized crops (scale 0.6 to 1.0), horizontal and vertical flips and colour jitter. Evaluation images were resized to 256 pixels and centre-cropped to 224. Each model was trained with five seeds (0 to 4). cuDNN was set to deterministic mode, and cuBLAS workspace determinism was set through the `CUBLAS_WORKSPACE_CONFIG` environment variable (recorded as a deviation in `DEVIATIONS.md`).

### 2.4 Baseline and ablations

A classical baseline used handcrafted colour, shape and texture features (computed on images resized to 256 × 256, with leaf pixels found by an Otsu threshold on saturation), standardised and fed to multinomial logistic regression whose regularisation strength was tuned on the validation split. EfficientNet-B0 was used for ablations: no pretraining, frozen backbone, no augmentation, no class weights, and 128-pixel input. Each setting used five seeds.

### 2.5 Evaluation

Primary metric: macro-F1 on the grouped test split. We also report top-1 accuracy, macro precision and recall, balanced accuracy, Cohen's kappa, the Matthews correlation coefficient, negative log-likelihood and expected calibration error (ECE, 15 bins). Confidence intervals were computed by bootstrap over test images (2,000 resamples). Pairwise architecture comparisons used paired McNemar tests on the same test images (chi-square with continuity correction, or an exact binomial test when discordant pairs number fewer than 25) and a paired bootstrap of the macro-F1 difference. Each architecture pair was tested on each of the five seeds, giving 50 tests in one family, adjusted with the Holm step-down procedure. A pair was counted as supported only if its bootstrap interval excluded zero and its Holm-adjusted p-value was below 0.05. Ablations formed a second family of 20 tests (five settings × five seeds). The baseline comparison formed a third family of 25 tests (five models × five seeds), also Holm-adjusted. Temperature scaling was fitted on validation images only.

### 2.6 Leakage analysis

We quantified the effect of near-duplicates on the test score in three ways. (a) The accuracy difference between the naive-split and grouped-split models on the same grouped test images, per seed. (b) A paired difference-in-differences: for each seed, the naive-minus-grouped accuracy difference on images whose near-duplicate lies in naive training, minus the same difference on the remaining images. This analysis was pre-registered. (c) The twin-minus-non-twin contrast on the naive test set, reported as an observational comparison. The paired analysis was repeated at three near-duplicate threshold settings: (2, 4), (4, 8) and (6, 10). The primary setting (4, 8) uses the frozen groups from the study's split file.

## 3. Results

### 3.1 Dataset and split leakage

Of 6,900 files, 41 were exact duplicates and 240 groups contained more than one image (514 images in total, largest group 5 images). The grouped split keeps near-duplicates out of the test set's training overlap and gives the lower estimate. Under the naive split, the same EfficientNet-B0 models reached a higher mean test accuracy: 0.9913 against 0.9799 for the grouped split, a mean difference of 1.15 percentage points (SD 0.4 points across five seeds). The bootstrap interval excluded zero for four of five seeds; for seed 3 it crossed zero (difference 0.5 points, interval −0.3 to 1.3 points).

The pre-registered paired analysis gave a mean twin contrast of 1.75 points (SD 0.83 points across seeds). The interval excluded zero for two of five seeds. The observational contrast on the naive test set, comparing twin images with non-twin images, was 0.7 points on average, and its interval excluded zero for one of five seeds (seed 1). The twin contrast had the same sign at all three threshold settings: 1.75 points at (2, 4) and (4, 8), and 1.72 points at (6, 10).

### 3.2 Model performance

Table 1 reports macro-F1 and top-1 accuracy on the grouped test split (mean and SD over five seeds).

| Model | Macro-F1 | Top-1 accuracy |
|---|---|---|
| ResNet-50 | 0.9849 (0.0030) | 0.9860 (0.0030) |
| ConvNeXt-Tiny | 0.9796 (0.0033) | 0.9820 (0.0024) |
| Swin-T | 0.9787 (0.0039) | 0.9818 (0.0028) |
| EfficientNet-B0 | 0.9775 (0.0040) | 0.9799 (0.0035) |
| MobileNetV3-Large | 0.9755 (0.0026) | 0.9783 (0.0022) |

All five architectures reached macro-F1 above 0.975. The classical baseline reached 0.474, and every deep model exceeded it by 0.50 to 0.52 on every seed.

Architecture differences were small. The mean macro-F1 differences between pairs were at most 0.009 (MobileNetV3-Large against ResNet-50). None of the ten pairwise comparisons was supported on a majority of seeds, so we do not claim a ranking. The primary-split ranking from worst to best was MobileNetV3-Large, EfficientNet-B0, Swin-T, ConvNeXt-Tiny, ResNet-50. On the replicate split the ranking changed, with Swin-T placed highest, so the ordering of the middle-ranked models is not stable across splits.

### 3.3 Ablations

Table 2 reports EfficientNet-B0 macro-F1 with one component changed (mean and SD over five seeds).

| Setting | Macro-F1 | Change from full model |
|---|---|---|
| Full model | 0.9775 (0.0040) | — |
| No pretraining | 0.6409 (0.0105) | −0.3366 |
| Frozen backbone | 0.8880 (0.0018) | −0.0895 |
| No augmentation | 0.9801 (0.0025) | +0.0026 |
| No class weights | 0.9776 (0.0049) | +0.0001 |
| 128-pixel input | 0.9552 (0.0056) | −0.0223 |

Pretraining and backbone adaptation matter most. Removing augmentation or class weights did not reduce performance. The no-pretraining run used the same 30-epoch budget as the other models, so its drop is an upper bound on the cost of removing pretraining.

### 3.4 Calibration

Before scaling, the models were poorly calibrated (mean ECE across seeds between 0.108 and 0.163 by model). Temperature scaling reduced mean ECE to between 0.008 and 0.014 for every model. Fitted temperatures ranged from 0.44 (MobileNetV3-Large) to 0.62 (ConvNeXt-Tiny). Negative log-likelihood also fell for every model (for example, ResNet-50 from 0.175 to 0.055).

## 4. Discussion and limitations

The main finding is that a naive random split inflates the test accuracy of these models by about one percentage point, and that the inflation is detectable as a paired effect on images with near-duplicates in training. The effect is small relative to the score, but it is positive for all five seeds and at all three thresholds, and it could alter the ranking of methods evaluated on a naive split.

The architecture comparison does not identify a best model. The study does not support a claim that one of these five architectures is superior on this dataset.

Limitations:
- Near-duplicates beyond the detection thresholds, such as other viewpoints or crops of the same plant, cannot be identified without plant-identity metadata. The leakage estimates are therefore lower bounds.
- The primary threshold analysis uses the frozen groups from the split file. Regrouping at the primary thresholds gives 57 twin images in 242 groups, against 54 images in 240 groups in the frozen version. The regrouped analysis is reported as a diagnostic.
- Two classes with fewer than 10 images were excluded, so results apply to 78 classes.
- The no-pretraining ablation used the same 30-epoch budget as the other models.
- There is no external test set and no explainability analysis.
- The no-pretraining and frozen-backbone results are specific to EfficientNet-B0.

## 5. Code and Data Availability

The code used to prepare the data, train and evaluate the models, and draw the figures is available at https://github.com/Drsjayanthi/agri, in the folder `dimpsar_study`. The repository also contains the pre-registered analysis protocol, the frozen configuration, a log of the documented deviations from the protocol, and the result tables from which every figure was drawn. The DIMPSAR dataset is publicly available from Mendeley Data (DOI 10.17632/748f8jkphb.2) and is described in Data in Brief (DOI 10.1016/j.dib.2023.109388). It is not redistributed in the repository. Trained model weights are not included because of their size and are available from the corresponding author on request.
