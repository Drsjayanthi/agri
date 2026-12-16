"""Stage 3: all analyses. Retrains nothing. Stops if any expected run is missing (unless --allow-partial).

Analyses (pre-registered in PREREGISTRATION.md):
  A. Architectures on the grouped split: mean and SD over seeds, bootstrap CIs, paired McNemar per seed (Holm).
  B. Ablations of ABLATION_MODEL against the full model on the same seeds (paired McNemar, Holm).
  C. Calibration: temperature fitted on validation images, applied to test images. ECE and NLL before and after.
  D. Leakage, within the naive test set: accuracy on images whose near-duplicate is in naive training
     versus images without one. The comparison uses the same test images, so it is not confounded by
     test-set composition. The grouped-versus-naive macro-F1 gap is reported as descriptive only.
"""
import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd

import config as C
from common import load_classes, load_splits, write_json
from stats import (apply_temperature, bootstrap_ci, compute_metrics, ece, fit_temperature, holm,
                   macro_f1_fast, mcnemar, nll)


def expected_runs():
    exp = {"main": [(m, s) for m in C.MODELS for s in C.SEEDS],
           "naive": [(C.ABLATION_MODEL, s) for s in C.SEEDS]}
    for name in C.ABLATIONS:
        exp[f"abl_{name}"] = [(C.ABLATION_MODEL, s) for s in C.SEEDS]
    exp["rep_main"] = [(m, s) for m in C.MODELS for s in C.SEEDS]          # replicate split
    exp[C.BASELINE_EXP] = [("handcrafted_lr", 0)]                          # classical baseline, one run
    return exp


def load_exp(exp: str, split_col: str, splits: pd.DataFrame):
    runs = []
    base = C.OUT / "runs" / exp
    expected_test = splits.loc[splits[split_col] == "test", "path"].tolist()
    if not base.exists():
        return runs
    for d in sorted(base.iterdir()):
        needed = ("val_probs.npz", "test_probs.npz", "run_config.json")   # checkpoints are not needed to evaluate
        if not all((d / f).exists() for f in needed):
            continue
        cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
        t = np.load(d / "test_probs.npz")
        v = np.load(d / "val_probs.npz")
        test_paths = t["paths"].astype(str).tolist()
        if test_paths != expected_test:
            raise RuntimeError(f"{d.name}: test images or their order differ from splits.csv. Stop.")
        runs.append(dict(exp=exp, model=cfg["arch"], seed=int(cfg["seed"]), ablation=cfg["ablation"],
                         split_col=split_col, probs=t["probs"].astype(np.float64),
                         y=t["y_true"].astype(int), pred=t["y_pred"].astype(int),
                         val_probs=v["probs"].astype(np.float64), val_y=v["y_true"].astype(int),
                         paths=test_paths))
    return runs


def check_complete(exp: str, split_col: str, runs, allow_partial: bool):
    have = {(r["model"], r["seed"]) for r in runs}
    want = expected_runs().get(exp, [])
    missing = [w for w in want if w not in have]
    if missing and not allow_partial:
        raise SystemExit(f"Experiment '{exp}' is missing runs {missing}. Finish them, or use --allow-partial "
                         f"for an interim look (never for the final report).")
    return missing


def per_run_metrics(runs, K, rng):
    rows, cal_rows = [], []
    for r in runs:
        m = compute_metrics(r["y"], r["probs"], K, C.ECE_BINS)
        pred = r["pred"]
        y = r["y"]
        for name, fn in [("macro_f1", lambda idx: f1_score_fast(y[idx], pred[idx], K)),
                         ("top1_acc", lambda idx: float(np.mean(y[idx] == pred[idx])))]:
            lo, hi = bootstrap_ci(fn, len(y), rng, C.N_BOOTSTRAP)
            m[f"{name}_ci_low"], m[f"{name}_ci_high"] = lo, hi
        rows.append(dict(exp=r["exp"], model=r["model"], seed=r["seed"], split_col=r["split_col"], **m))

        t = fit_temperature(r["val_probs"], r["val_y"])
        cal = apply_temperature(r["probs"], t)
        cal_rows.append(dict(exp=r["exp"], model=r["model"], seed=r["seed"], temperature=t,
                             ece_before=ece(r["probs"], y, C.ECE_BINS), ece_after=ece(cal, y, C.ECE_BINS),
                             nll_before=nll(r["probs"], y), nll_after=nll(cal, y)))
    return pd.DataFrame(rows), pd.DataFrame(cal_rows)


def f1_score_fast(y, pred, K):
    return macro_f1_fast(y, pred, K)


def summarise(df: pd.DataFrame, cols):
    """One row per model, columns <metric>_mean and <metric>_sd (SD over seeds)."""
    g = df.groupby("model")[cols].agg(["mean", "std"])
    g.columns = [f"{metric}_{stat}" for metric, stat in g.columns]
    return g


def analysis_main(main_runs, K, rng, out):
    per_run, cal = per_run_metrics(main_runs, K, rng)
    per_run.to_csv(out / "main_per_run.csv", index=False)
    cal.to_csv(out / "calibration_per_run.csv", index=False)
    cols = ["top1_acc", "top5_acc", "macro_f1", "macro_precision", "macro_recall",
            "balanced_acc", "cohen_kappa", "mcc", "nll", "ece"]
    summarise(per_run, cols).to_csv(out / "main_metrics_mean_sd.csv")
    summarise(cal, ["temperature", "ece_before", "ece_after", "nll_before", "nll_after"]).to_csv(
        out / "calibration_mean_sd.csv")

    by_key = {(r["model"], r["seed"]): r for r in main_runs}
    tests = []
    for a, b in combinations(sorted({r["model"] for r in main_runs}), 2):
        for s in C.SEEDS:
            if (a, s) in by_key and (b, s) in by_key:
                ra, rb = by_key[(a, s)], by_key[(b, s)]
                n10, n01, p = mcnemar(ra["pred"], rb["pred"], ra["y"])

                # Paired bootstrap: the same resampled test images for both models.
                def diff(idx, ra=ra, rb=rb):
                    return (f1_score_fast(ra["y"][idx], ra["pred"][idx], K)
                            - f1_score_fast(rb["y"][idx], rb["pred"][idx], K))

                lo, hi = bootstrap_ci(diff, len(ra["y"]), rng, C.N_BOOTSTRAP)
                tests.append(dict(comparison=f"{a} vs {b}", seed=s, a_right_b_wrong=n10,
                                  a_wrong_b_right=n01, p_raw=p,
                                  macro_f1_diff=diff(np.arange(len(ra["y"]))),
                                  diff_ci_low=lo, diff_ci_high=hi))
    if tests:
        for t, adj in zip(tests, holm([t["p_raw"] for t in tests])):
            t["p_holm"] = adj
            # Pre-registered rule (A1): CI of the difference excludes zero AND Holm-adjusted p < 0.05.
            t["supported"] = bool((t["diff_ci_low"] > 0 or t["diff_ci_high"] < 0) and t["p_holm"] < 0.05)
        table = pd.DataFrame(tests)
        table.to_csv(out / "architecture_tests_per_seed.csv", index=False)
        summary = table.groupby("comparison").agg(
            mean_macro_f1_diff=("macro_f1_diff", "mean"),
            seeds_compared=("seed", "count"),
            seeds_supported=("supported", "sum"))
        summary["majority_of_seeds_supported"] = summary.seeds_supported > summary.seeds_compared / 2
        summary.to_csv(out / "architecture_pairs_summary.csv")


def analysis_ablation(full_runs, abl_runs_by_name, K, out):
    ref = {r["seed"]: r for r in full_runs if r["model"] == C.ABLATION_MODEL}
    summary, tests = [], []
    for name, runs in [("full model", full_runs)] + list(abl_runs_by_name.items()):
        rs = {r["seed"]: r for r in runs if r["model"] == C.ABLATION_MODEL}
        seeds = sorted(set(rs) & set(ref))
        f1 = np.array([f1_score_fast(rs[s]["y"], rs[s]["pred"], K) for s in seeds])
        f1_full = np.array([f1_score_fast(ref[s]["y"], ref[s]["pred"], K) for s in seeds])
        summary.append(dict(setting=name, n_seeds=len(seeds), macro_f1_mean=f1.mean(),
                            macro_f1_sd=f1.std(ddof=1) if len(seeds) > 1 else np.nan,
                            delta_vs_full_mean=(f1 - f1_full).mean(),
                            delta_vs_full_sd=(f1 - f1_full).std(ddof=1) if len(seeds) > 1 else np.nan))
        if name != "full model":
            for s in seeds:
                n10, n01, p = mcnemar(ref[s]["pred"], rs[s]["pred"], ref[s]["y"])
                tests.append(dict(comparison=f"full vs {name}", seed=s, full_right_ablation_wrong=n10,
                                  full_wrong_ablation_right=n01, p_raw=p))
    if tests:
        for t, adj in zip(tests, holm([t["p_raw"] for t in tests])):
            t["p_holm"] = adj
        pd.DataFrame(tests).to_csv(out / "ablation_tests.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "ablation_summary.csv", index=False)


def analysis_leakage(naive_runs, splits, rng, out):
    """Within the naive test set: accuracy on images with a near-duplicate in naive training vs without."""
    naive_col = C.NAIVE
    train_groups = set(splits.loc[splits[naive_col] == "train", "group"])
    group_of = dict(zip(splits.path, splits.group))
    rows = []
    for r in naive_runs:
        if r["model"] != C.ABLATION_MODEL:
            continue
        twin = np.array([group_of[p] in train_groups for p in r["paths"]])
        correct = (r["pred"] == r["y"]).astype(float)
        if twin.sum() == 0 or (~twin).sum() == 0:
            raise RuntimeError("Naive test set has no twin or no non-twin images; the leakage analysis is undefined.")

        def diff(idx):
            t, nt = idx[twin[idx]], idx[~twin[idx]]
            if len(t) == 0 or len(nt) == 0:
                return np.nan
            return correct[t].mean() - correct[nt].mean()

        lo, hi = bootstrap_ci(diff, len(correct), rng, C.N_BOOTSTRAP)
        rows.append(dict(seed=r["seed"], n_twin=int(twin.sum()), n_non_twin=int((~twin).sum()),
                         acc_twin=float(correct[twin].mean()), acc_non_twin=float(correct[~twin].mean()),
                         diff_twin_minus_non=float(correct[twin].mean() - correct[~twin].mean()),
                         diff_ci_low=lo, diff_ci_high=hi))
    df = pd.DataFrame(rows)
    df.to_csv(out / "leakage_stratified_per_seed.csv", index=False)
    if len(df):
        summary = dict(n_seeds=len(df), diff_mean=float(df.diff_twin_minus_non.mean()),
                       diff_sd=float(df.diff_twin_minus_non.std(ddof=1)) if len(df) > 1 else None)
        write_json(summary, out / "leakage_stratified_summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true", help="interim look only; never for the final report")
    args = ap.parse_args()

    K = len(load_classes())
    splits = load_splits()
    out = C.OUT / "results"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    main_runs = load_exp("main", C.GROUPED, splits)
    if not main_runs:
        raise SystemExit("No finished runs in the 'main' experiment. Train first, then evaluate.")
    check_complete("main", C.GROUPED, main_runs, args.allow_partial)
    analysis_main(main_runs, K, rng, out)

    full = [r for r in main_runs if r["model"] == C.ABLATION_MODEL]
    abl = {}
    for name in C.ABLATIONS:
        runs = load_exp(f"abl_{name}", C.GROUPED, splits)
        check_complete(f"abl_{name}", C.GROUPED, runs, args.allow_partial)
        abl[name] = runs
    analysis_ablation(full, abl, K, out)

    naive_runs = load_exp("naive", C.NAIVE, splits)
    check_complete("naive", C.NAIVE, naive_runs, args.allow_partial)
    analysis_leakage(naive_runs, splits, rng, out)

    # Extensions: replicate split, paired leakage on grouped test images, classical baseline.
    import evaluate_extra as X
    X.run(splits=splits, K=K, rng=rng, out=out, main_runs=main_runs, naive_runs=naive_runs,
          allow_partial=args.allow_partial)

    write_json(dict(models=C.MODELS, seeds=C.SEEDS, ablation_model=C.ABLATION_MODEL,
                    n_test_grouped=len(main_runs[0]["y"]) if main_runs else 0,
                    n_test_naive=len(naive_runs[0]["y"]) if naive_runs else 0,
                    partial=bool(args.allow_partial)), out / "results_meta.json")
    print("results written to", out)


if __name__ == "__main__":
    main()
