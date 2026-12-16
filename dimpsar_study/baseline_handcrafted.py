"""Classical baseline (no deep learning): hand-crafted colour, shape and texture features + logistic regression.

Features (computed on each image resized to 256 x 256, leaf = pixels above the Otsu threshold of saturation):
  colour   : 8 x 4 x 4 HSV histogram of leaf pixels (128, normalised) + mean and SD of H, S, V (6)
  texture  : grey-level co-occurrence matrix, 32 levels, offsets 0/45/90/135 deg at distance 1;
             contrast, homogeneity, energy, correlation: mean and SD over the four offsets (8)
  shape    : leaf area fraction, perimeter, circularity 4*pi*A/P^2, solidity, aspect ratio of the
             minimum-area rectangle, and log-scaled Hu moments (7) (12 in total)
Classifier: standardised features, multinomial logistic regression. The regularisation strength is
chosen on VALIDATION macro-F1 from a fixed grid; the test split is scored once.
Output: runs/baseline/handcrafted_lr_s0/ with val_probs.npz, test_probs.npz, run_config.json.
"""
import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

import config as C
from common import check_frozen, config_snapshot, load_classes, load_splits, run_dir, write_json

SIZE = 256
LEVELS = 32
OFFSETS = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]   # (dy, dx) at distance 1: 0, 45, 90, 135 degrees
C_GRID = [0.01, 0.1, 1.0, 10.0]


def _pair_slices(h, w, dy, dx):
    ya = slice(0, h - dy) if dy >= 0 else slice(-dy, h)
    yb = slice(dy, h) if dy >= 0 else slice(0, h + dy)
    xa = slice(0, w - dx) if dx >= 0 else slice(-dx, w)
    xb = slice(dx, w) if dx >= 0 else slice(0, w + dx)
    return (ya, xa), (yb, xb)


def glcm_props(q: np.ndarray) -> np.ndarray:
    """Contrast, homogeneity, energy, correlation: mean and SD over the four offsets. q: levels 0..LEVELS-1."""
    h, w = q.shape
    levels = np.arange(LEVELS)
    ii, jj = np.meshgrid(levels, levels, indexing="ij")
    per_offset = []
    for dy, dx in OFFSETS:
        sa, sb = _pair_slices(h, w, dy, dx)
        m = np.zeros((LEVELS, LEVELS))
        np.add.at(m, (q[sa].ravel(), q[sb].ravel()), 1)
        m = m + m.T                              # symmetric GLCM
        p = m / max(m.sum(), 1.0)
        mu_i, mu_j = (ii * p).sum(), (jj * p).sum()
        sd_i = np.sqrt((((ii - mu_i) ** 2) * p).sum())
        sd_j = np.sqrt((((jj - mu_j) ** 2) * p).sum())
        contrast = ((ii - jj) ** 2 * p).sum()
        homogeneity = (p / (1.0 + (ii - jj) ** 2)).sum()
        energy = (p ** 2).sum()
        corr = (((ii - mu_i) * (jj - mu_j) * p).sum() / (sd_i * sd_j)) if sd_i > 0 and sd_j > 0 else 0.0
        per_offset.append([contrast, homogeneity, energy, corr])
    arr = np.array(per_offset)
    return np.concatenate([arr.mean(0), arr.std(0)])


def features(path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = mask > 0
    if mask.sum() < 50:                           # no usable leaf region: fall back to the full image
        mask = np.ones_like(mask, dtype=bool)

    # colour
    hsv_px = hsv[mask].astype(np.float64)
    hist, _ = np.histogramdd(hsv_px, bins=(8, 4, 4), range=((0, 180), (0, 256), (0, 256)))
    hist = hist.ravel() / max(hist.sum(), 1.0)
    colour_stats = np.concatenate([hsv_px.mean(0), hsv_px.std(0)])

    # texture
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    q = np.minimum((grey.astype(np.float64) * LEVELS / 256).astype(int), LEVELS - 1)
    texture = glcm_props(q)

    # shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perim = max(cv2.arcLength(cnt, True), 1e-6)
    hull_area = max(cv2.contourArea(cv2.convexHull(cnt)), 1e-6)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    aspect = max(rw, rh) / max(min(rw, rh), 1e-6)
    hu = cv2.HuMoments(cv2.moments(cnt)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    shape = np.concatenate([[mask.mean(), perim, 4 * np.pi * area / perim ** 2, area / hull_area, aspect], hu])

    return np.concatenate([hist, colour_stats, texture, shape]).astype(np.float64)


def main():
    check_frozen()
    classes = load_classes()
    K = len(classes)
    splits = load_splits()
    parts = {k: splits[splits[C.GROUPED] == k].reset_index(drop=True) for k in ("train", "val", "test")}

    X = {k: np.stack([features(p) for p in d.path]) for k, d in parts.items()}
    scaler = StandardScaler().fit(X["train"])
    Xs = {k: scaler.transform(v) for k, v in X.items()}
    ytr = parts["train"].label.to_numpy()

    results = {}
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=3000)
        clf.fit(Xs["train"], ytr)
        pv = clf.predict_proba(Xs["val"])
        results[c] = float(f1_score(parts["val"].label, pv.argmax(1), average="macro", zero_division=0))
    best_c = max(results, key=results.get)

    clf = LogisticRegression(C=best_c, max_iter=3000).fit(Xs["train"], ytr)
    val_probs = clf.predict_proba(Xs["val"]).astype(np.float64)
    test_probs = clf.predict_proba(Xs["test"]).astype(np.float64)
    if clf.classes_.tolist() != list(range(K)):
        raise RuntimeError("Classifier did not see all classes in training. Stop.")

    out = run_dir(C.BASELINE_EXP, "handcrafted_lr", 0)
    np.savez_compressed(out / "val_probs.npz", probs=val_probs, y_true=parts["val"].label.to_numpy(),
                        paths=np.array(parts["val"].path.tolist(), dtype=str))
    np.savez_compressed(out / "test_probs.npz", probs=test_probs, y_true=parts["test"].label.to_numpy(),
                        y_pred=test_probs.argmax(1), paths=np.array(parts["test"].path.tolist(), dtype=str))
    write_json(dict(config_snapshot(), exp=C.BASELINE_EXP, arch="handcrafted_lr", seed=0, ablation="none",
                    split_col=C.GROUPED, chosen_C=best_c, val_macro_f1_by_C=results,
                    n_features=int(X["train"].shape[1]), n_train=len(parts["train"]),
                    n_val=len(parts["val"]), n_test=len(parts["test"])),
               out / "run_config.json")
    print("baseline done: chosen C", best_c, "val macro-F1", round(results[best_c], 4), flush=True)


if __name__ == "__main__":
    main()
