"""Statistics used in the analysis. No torch, no file I/O, so every function can be unit-tested.

Formulas (K classes, N images, p_i the predicted probability vector for image i):
  top-1 accuracy    = (1/N) sum_i 1[argmax p_i = y_i]
  macro-F1          = (1/K) sum_k 2TP_k / (2TP_k + FP_k + FN_k)
  NLL               = -(1/N) sum_i log p_{i,y_i}
  ECE (B bins)      = sum_b (|S_b|/N) |acc(S_b) - conf(S_b)|
  temperature T*    = argmin_T NLL(softmax(log p / T)) on validation images only
  McNemar           = (|n10 - n01| - 1)^2 / (n10 + n01), chi-square with 1 d.f.; exact binomial if n10 + n01 < 25
  Holm              = step-down adjustment over one family of tests
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, chi2
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             top_k_accuracy_score)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            total += m.sum() / len(y) * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))


def compute_metrics(y: np.ndarray, probs: np.ndarray, K: int, n_bins: int) -> dict:
    if len(np.unique(y)) != K:
        raise ValueError(f"The evaluated set must contain all {K} classes; it has {len(np.unique(y))}.")
    pred = probs.argmax(1)
    return dict(
        top1_acc=float(np.mean(pred == y)),
        top5_acc=float(top_k_accuracy_score(y, probs, k=5, labels=np.arange(K))),
        macro_precision=float(precision_score(y, pred, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y, pred, average="macro", zero_division=0)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        balanced_acc=float(balanced_accuracy_score(y, pred)),
        cohen_kappa=float(cohen_kappa_score(y, pred)),
        mcc=float(matthews_corrcoef(y, pred)),
        nll=nll(probs, y),
        ece=ece(probs, y, n_bins),
    )


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def fit_temperature(val_probs: np.ndarray, val_y: np.ndarray) -> float:
    """Single temperature that minimises validation NLL. Log-probabilities are used as logits."""
    logits = np.log(np.clip(val_probs, 1e-12, 1.0))

    def val_nll(t):
        return -np.mean(_log_softmax(logits / t)[np.arange(len(val_y)), val_y])

    res = minimize_scalar(val_nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    return np.exp(_log_softmax(logits / t))


def mcnemar(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray):
    """Paired test on the same images. Returns (n10, n01, p) with n10 = a right and b wrong."""
    ca = pred_a == y
    cb = pred_b == y
    n10 = int(np.sum(ca & ~cb))
    n01 = int(np.sum(~ca & cb))
    s = n10 + n01
    if s == 0:
        return n10, n01, 1.0
    if s < 25:
        p = float(binomtest(min(n10, n01), s, 0.5).pvalue)
    else:
        p = float(chi2.sf((abs(n10 - n01) - 1) ** 2 / s, 1))
    return n10, n01, p


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def macro_f1_fast(y: np.ndarray, pred: np.ndarray, K: int) -> float:
    """Macro-F1 from a confusion count. Same value as sklearn with labels=range(K) and zero_division=0,
    but fast enough for bootstrap loops. A class with no true, predicted or correct images scores 0."""
    tp = np.bincount(y[y == pred], minlength=K).astype(float)
    n_true = np.bincount(y, minlength=K).astype(float)
    n_pred = np.bincount(pred, minlength=K).astype(float)
    denom = n_true + n_pred
    f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
    return float(f1.mean())


def paired_twin_effect(correct_a: np.ndarray, correct_b: np.ndarray, twin: np.ndarray,
                       rng: np.random.Generator, n_boot: int) -> dict:
    """Difference-in-differences on the same test images.
    correct_a, correct_b: 0/1 correctness of model A (e.g. trained on the naive split) and model B
    (trained on the grouped split). twin: True where a near-duplicate of the image is in model A's training set.
    Effect = [mean(A - B | twin)] - [mean(A - B | no twin)]. A non-twin subgroup acts as a control:
    a difference there would point to training-set composition rather than to near-duplicates."""
    a = correct_a.astype(float)
    b = correct_b.astype(float)
    d = a - b

    def effect(idx):
        t = idx[twin[idx]]
        nt = idx[~twin[idx]]
        if len(t) == 0 or len(nt) == 0:
            return np.nan
        return d[t].mean() - d[nt].mean()

    all_idx = np.arange(len(a))
    lo, hi = bootstrap_ci(effect, len(a), rng, n_boot)
    return dict(
        n_twin=int(twin.sum()), n_non_twin=int((~twin).sum()),
        diff_twin=float(d[twin].mean()) if twin.any() else np.nan,
        diff_non_twin=float(d[~twin].mean()) if (~twin).any() else np.nan,
        effect=float(effect(all_idx)), ci_low=lo, ci_high=hi,
    )


def bootstrap_ci(stat, n: int, rng: np.random.Generator, n_boot: int, alpha: float = 0.05):
    """Percentile CI. stat(idx) returns the statistic computed on the resampled image indices idx."""
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = stat(rng.integers(0, n, n))
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))
