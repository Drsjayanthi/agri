"""Checks the statistics against known answers and against scikit-learn. Run: pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats as S  # noqa: E402


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    K = 6
    y = rng.integers(0, K, 400)
    y[:K] = np.arange(K)                      # every class present
    pred = np.where(rng.random(400) < 0.8, y, rng.integers(0, K, 400))
    probs = np.eye(K)[pred] * 0.9 + 0.1 / K   # argmax equals pred
    m = S.compute_metrics(y, probs, K, 15)
    assert m["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"), abs=1e-12)
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, pred), abs=1e-12)
    assert m["top1_acc"] == pytest.approx(np.mean(pred == y))


def test_compute_metrics_refuses_missing_classes():
    y = np.array([0, 0, 1, 1])
    probs = np.full((4, 3), 1 / 3)
    with pytest.raises(ValueError):
        S.compute_metrics(y, probs, 3, 15)


def test_ece_zero_for_perfect_confidence_and_accuracy():
    y = np.array([0, 1, 2, 0])
    probs = np.eye(3)[y]
    assert S.ece(probs, y, 15) == pytest.approx(0.0)


def test_ece_known_value():
    # two images, both at confidence 0.8, one correct: |0.5 - 0.8| = 0.3 in one bin with weight 1
    probs = np.array([[0.8, 0.2], [0.8, 0.2]])
    y = np.array([0, 1])
    assert S.ece(probs, y, 10) == pytest.approx(0.3)


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    n, K, t_true = 20000, 5, 2.0
    z = rng.normal(0, 3, (n, K))
    p_true = np.exp(z / t_true) / np.exp(z / t_true).sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=p) for p in p_true])
    # The model's own probabilities are softmax(z), but the labels were drawn from softmax(z / t_true),
    # so the correct temperature for this model is t_true.
    probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    t = S.fit_temperature(probs, y)
    assert t == pytest.approx(t_true, rel=0.08)
    calibrated = S.apply_temperature(probs, t)
    assert S.nll(calibrated, y) < S.nll(probs, y)           # calibration lowers NLL when the model is miscalibrated


def test_mcnemar_exact_small_sample():
    y = np.zeros(10, dtype=int)              # true class 0 for all ten images
    pred_a = np.zeros(10, dtype=int)         # model a: always right
    pred_b = np.ones(10, dtype=int)          # model b: always wrong
    n10, n01, p = S.mcnemar(pred_a, pred_b, y)
    assert (n10, n01) == (10, 0)
    assert p == pytest.approx(2 * 0.5 ** 10, rel=1e-6)


def test_mcnemar_no_discordance():
    y = np.array([0, 1, 2])
    n10, n01, p = S.mcnemar(y, y, y)
    assert (n10, n01, p) == (0, 0, 1.0)


def test_holm_known_values():
    adj = S.holm([0.01, 0.04, 0.03])
    # sorted: 0.01 (×3 = 0.03), 0.03 (×2 = 0.06 -> max 0.06), 0.04 (×1 -> max 0.06)
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_holm_monotone_and_bounded():
    rng = np.random.default_rng(2)
    p = rng.random(20)
    adj = S.holm(p)
    assert np.all(adj >= p - 1e-12) and np.all(adj <= 1.0)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)


def test_bootstrap_ci_contains_point_estimate_for_simple_mean():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 1, 500)
    lo, hi = S.bootstrap_ci(lambda idx: x[idx].mean(), len(x), rng, 2000)
    assert lo < x.mean() < hi
