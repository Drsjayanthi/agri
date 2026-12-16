"""Tests for the extensions: replicate split, paired leakage, baseline features, overlap check
threshold sensitivity. None of these needs torch. Run: pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
import prepare_data as P  # noqa: E402
import stats as S  # noqa: E402


# ---- macro-F1 fast path -------------------------------------------------------------------------
def test_macro_f1_fast_matches_sklearn():
    rng = np.random.default_rng(0)
    K = 8
    y = rng.integers(0, K, 500)
    y[:K] = np.arange(K)
    pred = np.where(rng.random(500) < 0.7, y, rng.integers(0, K, 500))
    assert S.macro_f1_fast(y, pred, K) == pytest.approx(
        f1_score(y, pred, average="macro", labels=np.arange(K), zero_division=0), abs=1e-12)


def test_macro_f1_fast_perfect_and_zero():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert S.macro_f1_fast(y, y, 3) == pytest.approx(1.0)
    assert S.macro_f1_fast(y, (y + 1) % 3, 3) == pytest.approx(0.0)


# ---- paired twin effect (difference in differences) ----------------------------------------------
def test_paired_effect_recovers_planted_effect():
    rng = np.random.default_rng(1)
    n = 4000
    twin = rng.random(n) < 0.3
    # naive-model correct on twins 95% of the time; grouped-model correct 70% of the time on twins.
    # On non-twins both models are correct 85% of the time: no effect on controls.
    cn = np.where(twin, rng.random(n) < 0.95, rng.random(n) < 0.85)
    cg = np.where(twin, rng.random(n) < 0.70, rng.random(n) < 0.85)
    res = S.paired_twin_effect(cn, cg, twin, np.random.default_rng(2), 500)
    assert res["effect"] == pytest.approx(0.25, abs=0.04)
    assert res["ci_low"] < res["effect"] < res["ci_high"]
    assert res["ci_low"] > 0                       # the planted effect is detectable


def test_paired_effect_null_has_ci_covering_zero():
    rng = np.random.default_rng(3)
    n = 3000
    twin = rng.random(n) < 0.3
    cn = rng.random(n) < 0.8
    cg = rng.random(n) < 0.8
    res = S.paired_twin_effect(cn, cg, twin, np.random.default_rng(4), 500)
    assert res["ci_low"] < 0 < res["ci_high"]


def test_paired_effect_refuses_empty_subgroup_quietly_as_nan():
    twin = np.zeros(10, dtype=bool)               # no twins at all
    res = S.paired_twin_effect(np.ones(10, bool), np.zeros(10, bool), twin, np.random.default_rng(0), 50)
    assert np.isnan(res["diff_twin"])


# ---- hand-crafted features ----------------------------------------------------------------------
def test_glcm_constant_image_is_perfectly_homogeneous():
    from baseline_handcrafted import glcm_props
    q = np.full((20, 20), 5, dtype=int)
    props = glcm_props(q)                         # [contrast, homogeneity, energy, correlation] means, then SDs
    contrast, homogeneity, energy = props[0], props[1], props[2]
    assert contrast == pytest.approx(0.0)
    assert homogeneity == pytest.approx(1.0)
    assert energy == pytest.approx(1.0)


def test_glcm_alternating_image_has_contrast():
    from baseline_handcrafted import glcm_props
    q = np.indices((20, 20)).sum(0) % 2 * 10      # checkerboard of two levels: 0 and 10
    # 0 and 45 degrees see a level change of 10 (squared: 100); the diagonal offsets see none.
    # The mean over the four offsets is therefore 50, which is well above a flat image's 0.
    assert glcm_props(q)[0] == pytest.approx(50.0, abs=1.0)


def test_feature_vector_shape_and_finite(tmp_path):
    from baseline_handcrafted import features
    rng = np.random.default_rng(5)
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    img[20:100, 30:90] = (40, 180, 60)             # a green rectangle standing in for a leaf
    img = np.clip(img.astype(int) + rng.integers(-10, 10, img.shape), 0, 255).astype(np.uint8)
    p = tmp_path / "leaf.png"
    Image.fromarray(img).save(p)
    f = features(p)
    assert f.shape == (128 + 6 + 8 + 12,)
    assert np.all(np.isfinite(f))


# ---- near-duplicate overlap check ---------------------------------------------------------------
def test_near_duplicate_flags_detects_copy_not_unrelated(tmp_path):
    rng = np.random.default_rng(6)
    base = np.clip(rng.normal(120, 40, (64, 64, 3)), 0, 255).astype(np.uint8)
    other = np.clip(rng.normal(60, 40, (64, 64, 3)), 0, 255).astype(np.uint8)
    ref = tmp_path / "ref.png"
    Image.fromarray(base).save(ref)
    copy_bright = tmp_path / "copy.png"
    Image.fromarray(np.clip(base.astype(int) + 2, 0, 255).astype(np.uint8)).save(copy_bright)
    unrelated = tmp_path / "other.png"
    Image.fromarray(other).save(unrelated)
    flags = P.near_duplicate_flags([str(copy_bright), str(unrelated)], [str(ref)])
    assert flags.tolist() == [True, False]


# ---- replicate split ----------------------------------------------------------------------------
def test_replicate_split_keeps_groups_and_covers_classes(tmp_path):
    rng = np.random.default_rng(7)
    root = tmp_path / "data"
    for c in range(4):
        d = root / f"c{c}"
        d.mkdir(parents=True)
        base = rng.integers(40, 215, 3)
        for i in range(24):
            img = np.clip(base + rng.normal(0, 30, (48, 48, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(d / f"{i:02d}.png")
            if i < 6:   # near-duplicate partner in the same class
                Image.fromarray(np.clip(img.astype(int) + 2, 0, 255).astype(np.uint8)).save(d / f"{i:02d}_b.png")
    out = tmp_path / "out"
    audit = P.build(root, out, min_per_class=10)
    s = pd.read_csv(out / "splits.csv")
    assert C.GROUPED_R2 in s.columns
    assert (s.groupby("group")[C.GROUPED_R2].nunique() == 1).all()
    for col in (C.GROUPED, C.NAIVE, C.GROUPED_R2):
        for part in ("train", "val", "test"):
            assert set(s.loc[s[col] == part, "label"]) == set(range(audit["n_classes"]))
    # the replicate is a different assignment, not a copy of the primary one
    assert not (s[C.GROUPED].values == s[C.GROUPED_R2].values).all()



# ---- threshold sensitivity summary --------------------------------------------------------------
def test_threshold_summary_counts_twins_on_a_tiny_example():
    import threshold_sensitivity as T
    df = pd.DataFrame({
        "cls": ["a", "a", "a", "b"],
        C.NAIVE: ["train", "test", "test", "test"],
    })
    groups = [0, 0, 1, 2]                          # image 1 (test) shares group 0 with image 0 (train): a twin
    r = T.summarise(df, groups, 0, 0, 4, 8)
    assert r["naive_test_images"] == 3
    assert r["naive_test_with_twin_in_train"] == 1
    assert r["groups_multi_image"] == 1
    assert r["cross_class_groups"] == 0
