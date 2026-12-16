"""Stage 1: audit, clean and split the dataset, with leakage controls. Deterministic.

Steps, in order:
  1. Unreadable image files are removed.
  2. Byte-identical copies (MD5) are removed. If copies carry different labels, all of them are removed.
  3. Near-duplicates, in two stages:
       a. candidates: 64-bit difference hash (dHash) within DHASH_MAX. dHash only compares coarse brightness,
          so it is a candidate filter, not evidence of duplication.
       b. confirmation: a shape-sensitive 64-bit DCT perceptual hash (pHash) within PHASH_MAX.
     Groups use complete linkage: two groups merge only if EVERY cross pair is confirmed. This stops chaining.
     Groups spanning more than one class are removed and listed for review.
  4. Classes with fewer than MIN_IMAGES_PER_CLASS images are excluded and listed.
  5. Two splits over the same images:
       GROUPED  whole groups go to one split (primary analysis)
       NAIVE    random, stratified by class, groups ignored (leakage control)

Outputs in the output folder: splits.csv, classes.json, dataset_audit.json, removed_cross_class.csv.
Limit: near-duplicates beyond the thresholds (other viewpoints, crops of the same plant) are not detected.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import train_test_split

import config as C


def is_valid_image(path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_bits(path) -> np.ndarray:
    """Each pixel compared with its right-hand neighbour on a 9 x 8 grey grid: 64 bits."""
    with Image.open(path) as im:
        g = im.convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def phash_bits(path) -> np.ndarray:
    """Low-frequency 8 x 8 DCT block of a 32 x 32 grey image, thresholded at its median: 64 bits."""
    with Image.open(path) as im:
        g = im.convert("L").resize((32, 32), Image.LANCZOS)
    coeffs = dctn(np.asarray(g, dtype=np.float64), norm="ortho")[:8, :8].ravel()
    return coeffs > np.median(coeffs)


def candidate_pairs(bits: np.ndarray, max_d: int):
    """All pairs with dHash Hamming distance <= max_d, plus the histogram of all pairwise distances."""
    n = len(bits)
    hist = np.zeros(65, dtype=np.int64)
    pairs = []
    for i in range(n - 1):
        d = (bits[i + 1:] != bits[i]).sum(axis=1)
        hist += np.bincount(d, minlength=65)
        for j in np.nonzero(d <= max_d)[0]:
            pairs.append((i, i + 1 + int(j)))
    return pairs, hist


def confirm_pairs(pairs, pbits: np.ndarray, max_d: int):
    confirmed, dists = [], []
    for i, j in pairs:
        d = int(np.sum(pbits[i] != pbits[j]))
        dists.append(d)
        if d <= max_d:
            confirmed.append((i, j))
    return confirmed, np.bincount(np.array(dists, dtype=np.int64), minlength=65) if dists else np.zeros(65, np.int64)


def complete_linkage(n: int, confirmed) -> list:
    """Edges are processed in the order given. Two groups merge only if every cross pair is confirmed."""
    confirmed_set = set((min(a, b), max(a, b)) for a, b in confirmed)
    parent = list(range(n))
    members = {i: [i] for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in confirmed:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        a_side, b_side = members[ri], members[rj]
        if all((min(a, b), max(a, b)) in confirmed_set for a in a_side for b in b_side):
            parent[rj] = ri
            members[ri] = a_side + b_side
            del members[rj]
    return [find(i) for i in range(n)]


def grouped_split(df: pd.DataFrame, rng, ratios) -> pd.Series:
    """Whole groups are assigned class by class. Largest groups first; each group goes to the split with
    the largest remaining deficit against its target. This keeps all three splits close to their targets,
    which a fill-train-then-validation rule does not (it can leave the test split short).
    Ties are broken by the seeded permutation, so the result is reproducible. Achieved fractions are audited."""
    names = ("train", "val", "test")
    parts = []
    for _, sub in df.groupby("cls"):
        n = len(sub)
        want = {s: f * n for s, f in zip(names, ratios)}
        count = {s: 0 for s in names}
        groups = list(sub.groupby("group").groups.values())
        perm = rng.permutation(len(groups))
        for k in sorted(perm, key=lambda j: -len(groups[j])):   # stable sort keeps the permutation for ties
            idx = groups[k]
            split = max(names, key=lambda s: want[s] - count[s])
            count[split] += len(idx)
            parts.append(pd.Series(split, index=idx))
    return pd.concat(parts).reindex(df.index)


def naive_split(df: pd.DataFrame, ratios, seed: int) -> pd.Series:
    tr, va, te = ratios
    a, rest = train_test_split(df, train_size=tr, stratify=df.cls, random_state=seed)
    b, c = train_test_split(rest, train_size=va / (va + te), stratify=rest.cls, random_state=seed)
    s = pd.concat([a.assign(s="train"), b.assign(s="val"), c.assign(s="test")])["s"]
    return s.reindex(df.index)


def check_split_coverage(df: pd.DataFrame, col: str, classes: list) -> None:
    for split in ("train", "val", "test"):
        present = set(df.loc[df[col] == split, "label"])
        missing = [classes[i] for i in range(len(classes)) if i not in present]
        if missing:
            raise RuntimeError(f"{col}: split '{split}' has no images of {missing}. Refusing to continue.")


def build(data_root, out_dir, *, dhash_max=C.DHASH_MAX, phash_max=C.PHASH_MAX,
          min_per_class=C.MIN_IMAGES_PER_CLASS, ratios=C.SPLIT, seed=C.SEED,
          grouped_col=C.GROUPED, naive_col=C.NAIVE,
          grouped_r2_col=C.GROUPED_R2, replicate_seed=C.REPLICATE_SEED) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(data_root)
    classes_all = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    rows = [(str(f), c) for c in classes_all
            for f in sorted((data_root / c).rglob("*")) if f.is_file() and f.suffix.lower() in C.IMG_EXTS]
    df = pd.DataFrame(rows, columns=["path", "cls"]).sort_values("path").reset_index(drop=True)
    n_found = len(df)

    # 1. unreadable files
    ok = df.path.map(is_valid_image)
    n_corrupt = int((~ok).sum())
    df = df[ok].reset_index(drop=True)

    # 2. byte-identical copies
    df["md5"] = df.path.map(md5)
    cpc = df.groupby("md5").cls.nunique()
    conflict = set(cpc[cpc > 1].index)
    n_conflict = int(df.md5.isin(conflict).sum())
    df = df[~df.md5.isin(conflict)].reset_index(drop=True)
    n_before = len(df)
    df = df.drop_duplicates("md5", keep="first").reset_index(drop=True)
    n_exact = n_before - len(df)

    # 3. near-duplicates
    dbits = np.stack([dhash_bits(p) for p in df.path])
    pbits = np.stack([phash_bits(p) for p in df.path])
    cands, dhist = candidate_pairs(dbits, dhash_max)
    confirmed, phist = confirm_pairs(cands, pbits, phash_max)
    df["group"] = complete_linkage(len(df), confirmed)
    gcls = df.groupby("group").cls.nunique()
    cross = set(gcls[gcls > 1].index)
    df[df.group.isin(cross)][["path", "cls", "group"]].to_csv(out_dir / "removed_cross_class.csv", index=False)
    n_cross_images = int(df.group.isin(cross).sum())
    df = df[~df.group.isin(cross)].reset_index(drop=True)

    # 4. classes too small for a stratified split
    counts = df.cls.value_counts().reindex(classes_all, fill_value=0)
    small = [c for c in classes_all if counts[c] < min_per_class]
    excluded = {c: int(counts[c]) for c in small}
    classes = [c for c in classes_all if c not in small]
    label_of = {c: i for i, c in enumerate(classes)}
    df = df[df.cls.isin(classes)].reset_index(drop=True)
    df["label"] = df.cls.map(label_of)

    # 5. splits
    rng = np.random.default_rng(seed)
    df[grouped_col] = grouped_split(df, rng, ratios)
    if (df.groupby("group")[grouped_col].nunique() > 1).any():
        raise RuntimeError("A near-duplicate group was split across sets. This must not happen.")
    df[naive_col] = naive_split(df, ratios, seed)
    check_split_coverage(df, grouped_col, classes)
    check_split_coverage(df, naive_col, classes)

    # Replicate: the same groups, assigned again with a different seed. Tests whether results depend on one split.
    df[grouped_r2_col] = grouped_split(df, np.random.default_rng(replicate_seed), ratios)
    if (df.groupby("group")[grouped_r2_col].nunique() > 1).any():
        raise RuntimeError("Replicate split put a near-duplicate group across sets. This must not happen.")
    check_split_coverage(df, grouped_r2_col, classes)

    naive_train_groups = set(df.loc[df[naive_col] == "train", "group"])
    naive_test = df[naive_col] == "test"
    n_twin_test = int((naive_test & df.group.isin(naive_train_groups)).sum())
    n_naive_groups_across = int((df.groupby("group")[naive_col].nunique() > 1).sum())

    df = df.sort_values([grouped_col, "label", "path"]).reset_index(drop=True)
    df[["path", "cls", "label", "group", "md5", grouped_col, naive_col, grouped_r2_col]].to_csv(
        out_dir / "splits.csv", index=False)
    (out_dir / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1), encoding="utf-8")

    def frac(col):
        n = len(df)
        return {s: round(int((df[col] == s).sum()) / n, 4) for s in ("train", "val", "test")}

    audit = {
        "files_found": n_found,
        "unreadable_removed": n_corrupt,
        "exact_copies_with_conflicting_labels_removed": n_conflict,
        "exact_duplicates_removed": n_exact,
        "dhash_candidate_threshold": dhash_max,
        "phash_confirmation_threshold": phash_max,
        "dhash_candidate_pairs": len(cands),
        "phash_confirmed_pairs": len(confirmed),
        "dhash_all_pairs_cumulative": {d: int(dhist[:d + 1].sum()) for d in range(9)},
        "phash_candidates_cumulative": {d: int(phist[:d + 1].sum()) for d in range(9)},
        "groups_with_more_than_one_image": int((df.groupby("group").size() > 1).sum()),
        "images_in_multi_image_groups": int((df.groupby("group").group.transform("size") > 1).sum()),
        "largest_group_size": int(df.groupby("group").size().max()),
        "cross_class_groups_removed": len(cross),
        "images_in_cross_class_groups_removed": n_cross_images,
        "classes_excluded_below_min": excluded,
        "n_classes": len(classes),
        "final_images": len(df),
        "grouped_counts": {s: int(v) for s, v in df[grouped_col].value_counts().items()},
        "grouped_fractions": frac(grouped_col),
        "naive_counts": {s: int(v) for s, v in df[naive_col].value_counts().items()},
        "naive_fractions": frac(naive_col),
        "grouped_r2_fractions": frac(grouped_r2_col),
        "replicate_seed": replicate_seed,
        "naive_groups_crossing_splits": n_naive_groups_across,
        "naive_test_images_with_twin_in_naive_train": n_twin_test,
        "naive_test_images_total": int(naive_test.sum()),
        "images_per_class_min": int(df.cls.value_counts().min()),
        "images_per_class_median": float(df.cls.value_counts().median()),
        "images_per_class_max": int(df.cls.value_counts().max()),
        "seed": seed,
        "limitation": "Near-duplicates beyond the thresholds (other viewpoints or crops of the same plant) "
                      "cannot be detected without plant-identity metadata.",
    }
    write_audit = out_dir / "dataset_audit.json"
    write_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def near_duplicate_flags(query_paths, ref_paths, dhash_max=C.DHASH_MAX, phash_max=C.PHASH_MAX, chunk=200):
    """True for each query image that is a near-duplicate of ANY reference image, under the study's rule
    (dHash within dhash_max AND pHash within phash_max). Kept as a utility; not used by the primary analyses."""
    if len(query_paths) == 0:
        return np.zeros(0, dtype=bool)
    qd = np.stack([dhash_bits(p) for p in query_paths])
    qp = np.stack([phash_bits(p) for p in query_paths])
    rd = np.stack([dhash_bits(p) for p in ref_paths])
    rp = np.stack([phash_bits(p) for p in ref_paths])
    flags = np.zeros(len(qd), dtype=bool)
    for s in range(0, len(qd), chunk):
        dd = (qd[s:s + chunk, None, :] != rd[None, :, :]).sum(-1)
        dp = (qp[s:s + chunk, None, :] != rp[None, :, :]).sum(-1)
        flags[s:s + chunk] = ((dd <= dhash_max) & (dp <= phash_max)).any(axis=1)
    return flags


def main() -> None:
    audit = build(C.DATA_ROOT, C.OUT)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
