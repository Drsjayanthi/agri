"""Single source of truth for the study. Read by every script.

Frozen by freeze.py before any training. After freezing, a change needs a logged deviation
(see PREREGISTRATION.md, section 10) and a new freeze.

Locations are set with environment variables, so no path in this folder refers to an earlier study:
  DIMPSAR_ROOT  where all outputs are written (must be new or empty)
  DIMPSAR_DATA  the read-only dataset, one folder per class
"""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DIMPSAR_ROOT", r"D:\DIMPSAR_study_2026"))
DATA_ROOT = Path(os.environ.get("DIMPSAR_DATA", r"D:\Datasets\PLANTDATASET\dimpsar_leaf"))
OUT = ROOT / "outputs"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ---- Data cleaning and splits ----------------------------------------------------------
SEED = 42                        # seeds the split, the bootstrap and the temperature search
SPLIT = (0.70, 0.15, 0.15)       # target fractions: train / validation / test
MIN_IMAGES_PER_CLASS = 10        # smaller classes are excluded and listed in the audit
DHASH_MAX = 4                    # candidate near-duplicates: 64-bit difference hash, Hamming <= 4
PHASH_MAX = 8                    # confirmed only if the 64-bit DCT perceptual hash also agrees, Hamming <= 8

GROUPED = "split_grouped"        # primary split: near-duplicate groups kept in one split
NAIVE = "split_naive"            # control split: random, stratified by class, groups ignored
GROUPED_R2 = "split_grouped_r2"  # replicate: same groups, a second random assignment (different split seed)
REPLICATE_SEED = 7               # seed for the replicate split only; the primary split keeps SEED

# Threshold sensitivity (no training): (dHash max, pHash max) pairs. The primary setting is (DHASH_MAX, PHASH_MAX).
THRESHOLD_GRID = [(2, 4), (4, 8), (6, 10)]


# Classical baseline: hand-crafted features + logistic regression, one deterministic run.
BASELINE_EXP = "baseline"

# ---- Models and seeds ----------------------------------------------------------------------
MODELS = ["efficientnet_b0", "resnet50", "convnext_tiny", "swin_t", "mobilenet_v3_large"]   # torchvision, ImageNet-pretrained
ABLATION_MODEL = "efficientnet_b0"   # fixed in advance for cost (smallest model), not chosen by results
SEEDS = [0, 1, 2, 3, 4]              # every deep-learning run: main, ablations and naive split

# Each ablation changes one setting of ABLATION_MODEL. Keys are read by train.py.
ABLATIONS = {
    "no_pretrain": dict(pretrained=False),
    "frozen_backbone": dict(freeze_backbone=True),
    "no_augment": dict(augment=False),
    "no_class_weights": dict(class_weights=False),
    "img128": dict(img_size=128, resize=146),
}

# ---- Training ----------------------------------------------------------------------------------
IMG_SIZE = 224
RESIZE = 256                     # evaluation: resize, then centre-crop to IMG_SIZE
EPOCHS = 30
BATCH_SIZE = 32
LR = 3e-4                        # AdamW peak learning rate
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 2
LABEL_SMOOTHING = 0.1
PATIENCE = 8                     # early stopping on validation macro-F1
NUM_WORKERS = 4                  # set 0 if DataLoader workers fail on your system

# ---- Evaluation --------------------------------------------------------------------------------
N_BOOTSTRAP = 2000               # bootstrap resamples for 95% confidence intervals
ECE_BINS = 15
