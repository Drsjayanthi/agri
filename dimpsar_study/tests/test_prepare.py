"""End-to-end check of prepare_data.build on a synthetic dataset with planted problems.

Planted cases, each with the expected outcome:
  1. an unreadable file                          -> removed as unreadable
  2. an exact byte copy within a class           -> removed as exact duplicate
  3. a byte copy in a different class            -> all copies removed (conflicting labels)
  4. a brightness-shifted copy in the same class -> grouped with its original (near-duplicate)
  5. a brightness-shifted copy in another class  -> group spans two classes, removed for review
  6. a class with fewer than min images          -> excluded
Then the split invariants: no group crosses the grouped split; every class in every split of both columns.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_data as P  # noqa: E402


def noise_image(rng, base_rgb, size=64):
    img = np.clip(np.array(base_rgb, dtype=float) + rng.normal(0, 25, (size, size, 3)), 0, 255)
    return Image.fromarray(img.astype(np.uint8))


def brighter(path_in, path_out, delta=2):
    with Image.open(path_in) as im:
        arr = np.clip(np.asarray(im.convert("RGB"), dtype=int) + delta, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path_out, format="PNG")


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(7)
    root = tmp_path / "data"
    colours = {"A": (200, 40, 40), "B": (40, 200, 40), "C": (40, 40, 200), "D": (200, 200, 40), "E": (40, 200, 200)}
    for c, rgb in colours.items():
        (root / c).mkdir(parents=True)
        for i in range(14):
            noise_image(rng, rgb).save(root / c / f"{c}{i:02d}.png", format="PNG")
    # 1. unreadable
    (root / "A" / "broken.jpg").write_bytes(b"not an image at all")
    # 2. exact copy within class A
    shutil.copy(root / "A" / "A00.png", root / "A" / "A00_copy.png")
    # 3. exact copy in class B (conflicting labels -> all copies removed)
    shutil.copy(root / "A" / "A01.png", root / "B" / "A01_as_B.png")
    shutil.copy(root / "A" / "A01.png", root / "A" / "A01_again.png")
    # 4. brightness-shifted near-duplicate of C03 in class C
    brighter(root / "C" / "C03.png", root / "C" / "C03_bright.png")
    # 5. brightness-shifted copy of D05 placed in class E (cross-class group)
    brighter(root / "D" / "D05.png", root / "E" / "D05_bright_as_E.png")
    # 6. a class that is too small
    (root / "F").mkdir()
    for i in range(4):
        noise_image(rng, (120, 120, 120)).save(root / "F" / f"F{i}.png", format="PNG")
    return root


def test_build_planted_cases(dataset, tmp_path):
    out = tmp_path / "out"
    audit = P.build(dataset, out, min_per_class=10)

    assert audit["unreadable_removed"] == 1
    assert audit["exact_copies_with_conflicting_labels_removed"] == 3   # A01, A01_again, A01_as_B
    assert audit["exact_duplicates_removed"] == 1                        # A00_copy
    assert audit["cross_class_groups_removed"] >= 1
    assert "F" in audit["classes_excluded_below_min"]

    splits = pd.read_csv(out / "splits.csv")
    names = set(Path(p).name for p in splits.path)
    assert "A01.png" not in names and "A01_again.png" not in names and "A01_as_B.png" not in names
    assert "A00_copy.png" not in names
    assert "broken.jpg" not in names
    assert "D05_bright_as_E.png" not in names          # removed as cross-class group
    assert "D05.png" not in names                       # its partner is removed with it
    assert "F0.png" not in names                        # excluded class

    # near-duplicate: original and brightened copy share a group, and both are kept
    c03 = splits.loc[splits.path.str.endswith("C03.png"), "group"].item()
    c03b = splits.loc[splits.path.str.endswith("C03_bright.png"), "group"].item()
    assert c03 == c03b


def test_split_invariants(dataset, tmp_path):
    out = tmp_path / "out"
    P.build(dataset, out, min_per_class=10)
    splits = pd.read_csv(out / "splits.csv")
    classes = json.loads((out / "classes.json").read_text())
    K = len(classes)

    # no near-duplicate group is split across the grouped sets
    assert (splits.groupby("group")[C_GROUPED()].nunique() == 1).all()

    # every class appears in every split, for both split columns
    for col in (C_GROUPED(), C_NAIVE()):
        for s in ("train", "val", "test"):
            present = set(splits.loc[splits[col] == s, "label"])
            assert present == set(range(K)), (col, s)



def test_split_fractions_roughly_as_targeted(dataset, tmp_path):
    out = tmp_path / "out"
    audit = P.build(dataset, out, min_per_class=10)
    f = audit["naive_fractions"]
    assert abs(f["train"] - 0.70) < 0.15
    assert f["test"] > 0 and f["val"] > 0


def test_complete_linkage_does_not_chain():
    # A~B and B~C confirmed, A~C not: A and B may group, but C must stay apart from A
    groups = P.complete_linkage(3, [(0, 1), (1, 2)])
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


def test_complete_linkage_merges_fully_connected_clique():
    confirmed = [(0, 1), (0, 2), (1, 2)]
    groups = P.complete_linkage(3, confirmed)
    assert groups[0] == groups[1] == groups[2]


def test_grouped_split_hits_targets_on_realistic_group_structure():
    # 300 images in one class: 200 singletons and 50 groups of 2 (a plausible near-duplicate structure)
    sizes = [1] * 200 + [2] * 50
    groups = np.concatenate([np.full(s, g) for g, s in enumerate(sizes)])
    df = pd.DataFrame({"cls": "a", "group": groups, "path": [str(i) for i in range(len(groups))]})
    s = P.grouped_split(df, np.random.default_rng(0), (0.70, 0.15, 0.15))
    frac = s.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.02
    assert abs(frac["val"] - 0.15) < 0.02
    assert abs(frac["test"] - 0.15) < 0.02


def test_grouped_split_keeps_groups_together_by_construction():
    df = pd.DataFrame({"cls": ["a"] * 6, "group": [0, 0, 1, 1, 2, 3], "path": [str(i) for i in range(6)]})
    s = P.grouped_split(df, np.random.default_rng(0), (0.5, 0.25, 0.25))
    df["s"] = s.values
    assert (df.groupby("group").s.nunique() == 1).all()


def C_GROUPED():
    import config as C
    return C.GROUPED


def C_NAIVE():
    import config as C
    return C.NAIVE
