"""Extended analyses, called from evaluate.py. Retrains nothing.

  R. Replicate split: the same three architectures on a second random assignment of the same groups.
     Reports whether the architecture ranking holds across the two splits.
  L. Paired leakage: the naive-split models and the grouped-split models scored on the SAME grouped-test images.
     Effect = [naive minus grouped | image has a twin in naive training] minus [naive minus grouped | no twin].
     The non-twin subgroup is a control for training-set composition.
  T. Threshold sensitivity of L: the same paired effect at each near-duplicate threshold setting, with the
     twin set recomputed (no retraining). The primary setting must reproduce the splits.csv twin set.
  B. Classical baseline (hand-crafted features + logistic regression) against every deep-learning run,
     paired on the same test images: McNemar, Holm, paired bootstrap of the macro-F1 difference.
"""
import numpy as np
import pandas as pd

import config as C
from common import write_json
from stats import bootstrap_ci, holm, macro_f1_fast, mcnemar, paired_twin_effect


def replicate(splits, K, rng, out, allow_partial):
    import evaluate as E
    rep = E.load_exp("rep_main", C.GROUPED_R2, splits)
    if not rep:
        print("replicate: no runs yet, skipped", flush=True)
        return
    E.check_complete("rep_main", C.GROUPED_R2, rep, allow_partial)
    sub = out / "replicate_split"
    sub.mkdir(parents=True, exist_ok=True)
    E.analysis_main(rep, K, rng, sub)

    prim = E.load_exp("main", C.GROUPED, splits)
    rows = []
    for m in C.MODELS:
        p = [macro_f1_fast(r["y"], r["pred"], K) for r in prim if r["model"] == m]
        q = [macro_f1_fast(r["y"], r["pred"], K) for r in rep if r["model"] == m]
        if p and q:
            rows.append(dict(model=m, primary_macro_f1_mean=float(np.mean(p)),
                             replicate_macro_f1_mean=float(np.mean(q)),
                             difference=float(np.mean(q) - np.mean(p))))
    df = pd.DataFrame(rows)
    df.to_csv(sub / "primary_vs_replicate.csv", index=False)
    if len(df) == len(C.MODELS):
        rank_p = df.sort_values("primary_macro_f1_mean").model.tolist()
        rank_q = df.sort_values("replicate_macro_f1_mean").model.tolist()
        write_json(dict(ranking_primary_worst_to_best=rank_p, ranking_replicate_worst_to_best=rank_q,
                        same_ranking=rank_p == rank_q), sub / "ranking.json")


def _paired_inputs(splits, main_runs, allow_partial):
    """Per seed: correctness of the naive-split and grouped-split models on the grouped test images, in the
    grouped-test row order. Shared by the primary and the threshold analyses, so both use the same predictions."""
    grouped_test = splits[splits[C.GROUPED] == "test"].reset_index(drop=True)
    seeds = []
    for seed in C.SEEDS:
        cross = C.OUT / "runs" / "naive" / f"{C.ABLATION_MODEL}_s{seed}" / "cross_grouped_test.npz"
        g = next((r for r in main_runs if r["model"] == C.ABLATION_MODEL and r["seed"] == seed), None)
        if not cross.exists() or g is None:
            if allow_partial:
                continue
            raise SystemExit(f"Missing {cross} or grouped run seed {seed}. Run predict_cross.py after the naive runs.")
        z = np.load(cross)
        if z["paths"].astype(str).tolist() != grouped_test.path.tolist():
            raise RuntimeError(f"seed {seed}: cross-scored images differ from the grouped test split. Stop.")
        if g["paths"] != grouped_test.path.tolist():
            raise RuntimeError(f"seed {seed}: grouped run images differ from the grouped test split. Stop.")
        y = z["y_true"].astype(int)
        if not np.array_equal(y, g["y"]):
            raise RuntimeError(f"seed {seed}: labels differ. Stop.")
        seeds.append((seed, z["probs"].argmax(1) == y, g["pred"] == y))
    return grouped_test, seeds


def leakage_paired(splits, main_runs, rng, out, allow_partial):
    grouped_test, seeds = _paired_inputs(splits, main_runs, allow_partial)
    naive_train_groups = set(splits.loc[splits[C.NAIVE] == "train", "group"])
    twin = grouped_test.group.isin(naive_train_groups).to_numpy()
    if twin.sum() == 0 or (~twin).sum() == 0:
        raise RuntimeError("Grouped test set has no twin or no non-twin images: the paired analysis is undefined.")
    rows = []
    for seed, cn, cg in seeds:
        res = paired_twin_effect(cn, cg, twin, rng, C.N_BOOTSTRAP)
        rows.append(dict(seed=seed, **res, supported_ci_excludes_zero=bool(res["ci_low"] > 0 or res["ci_high"] < 0)))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "leakage_paired_grouped_test.csv", index=False)
    write_json(dict(n_seeds=len(df), effect_mean=float(df.effect.mean()),
                    effect_sd=float(df.effect.std(ddof=1)) if len(df) > 1 else None,
                    seeds_with_ci_excluding_zero=int(df.supported_ci_excludes_zero.sum()),
                    sign_convention="positive = naive-split model is more accurate than grouped-split model on "
                                    "images whose near-duplicate is in naive training, beyond the same difference on controls"),
               out / "leakage_paired_summary.json")


def leakage_by_threshold(splits, main_runs, rng, out, allow_partial):
    """Threshold sensitivity of the paired leakage effect (A5). No retraining: the models were trained once on the
    primary grouped split; only the twin definition changes, because it depends on the near-duplicate groups.
    Primary setting: the frozen twin set from splits.csv is used (see DEVIATIONS.md, 2026-12-16). Other settings are
    recomputed. The recomputed primary twin set is written for comparison but not used."""
    import threshold_sensitivity as T
    from prepare_data import dhash_bits, phash_bits
    grouped_test, seeds = _paired_inputs(splits, main_runs, allow_partial)
    if not seeds:
        return
    dbits = np.stack([dhash_bits(p) for p in splits.path])
    pbits = np.stack([phash_bits(p) for p in splits.path])
    test_mask = (splits[C.GROUPED] == "test").to_numpy()
    naive_train = (splits[C.NAIVE] == "train").to_numpy()
    primary_twin = grouped_test.group.isin(set(splits.loc[splits[C.NAIVE] == "train", "group"])).to_numpy()
    rows = []
    for dh, ph in C.THRESHOLD_GRID:
        if dh == C.DHASH_MAX and ph == C.PHASH_MAX:
            twin = primary_twin
            source = "frozen (splits.csv)"
        else:
            groups, _, _ = T.groups_at(dbits, pbits, dh, ph)
            groups = np.asarray(groups)
            train_groups = set(groups[naive_train])
            twin = np.isin(groups[test_mask], list(train_groups))
            source = "recomputed"
        if twin.sum() == 0 or (~twin).sum() == 0:
            rows.append(dict(dhash_max=dh, phash_max=ph, twin_images=int(twin.sum()), status="undefined"))
            continue
        effs, excl = [], 0
        for seed, cn, cg in seeds:
            res = paired_twin_effect(cn, cg, twin, rng, C.N_BOOTSTRAP)
            effs.append(res["effect"])
            excl += int(res["ci_low"] > 0 or res["ci_high"] < 0)
        rows.append(dict(dhash_max=dh, phash_max=ph, twin_source=source, twin_images=int(twin.sum()), status="ok",
                         n_seeds=len(effs), effect_mean=float(np.mean(effs)),
                         effect_sd=float(np.std(effs, ddof=1)) if len(effs) > 1 else None,
                         seeds_ci_excluding_zero=excl,
                         sign_consistent_all_seeds=bool(all(e > 0 for e in effs) or all(e < 0 for e in effs))))
    df = pd.DataFrame(rows)
    df.to_csv(out / "leakage_threshold_sensitivity.csv", index=False)
    ok = df[df.status == "ok"]
    write_json(dict(settings=len(df), settings_defined=len(ok),
                    same_sign_all_settings=bool(len(ok) > 0 and ((ok.effect_mean > 0).all() or (ok.effect_mean < 0).all())),
                    seeds_ci_excluding_zero_per_setting=ok.seeds_ci_excluding_zero.tolist()),
               out / "leakage_threshold_summary.json")


def baseline(splits, K, rng, out, main_runs, allow_partial):
    import evaluate as E
    base = E.load_exp(C.BASELINE_EXP, C.GROUPED, splits)
    if not base:
        print("baseline: not run, skipped", flush=True)
        return
    b = base[0]
    tests = []
    for r in main_runs:
        n10, n01, p = mcnemar(b["pred"], r["pred"], b["y"])

        def diff(idx, b=b, r=r):   # baseline minus model; negative means the deep model is better
            return macro_f1_fast(b["y"][idx], b["pred"][idx], K) - macro_f1_fast(r["y"][idx], r["pred"][idx], K)

        lo, hi = bootstrap_ci(diff, len(b["y"]), rng, C.N_BOOTSTRAP)
        tests.append(dict(model=r["model"], seed=r["seed"],
                          baseline_macro_f1=macro_f1_fast(b["y"], b["pred"], K),
                          model_macro_f1=macro_f1_fast(r["y"], r["pred"], K),
                          baseline_minus_model=float(diff(np.arange(len(b["y"])))),
                          ci_low=lo, ci_high=hi, baseline_right_model_wrong=n10,
                          baseline_wrong_model_right=n01, p_raw=p))
    for t, adj in zip(tests, holm([t["p_raw"] for t in tests])):
        t["p_holm"] = float(adj)
        t["deep_model_significantly_better"] = bool(t["ci_high"] < 0 and adj < 0.05)
        t["baseline_significantly_better"] = bool(t["ci_low"] > 0 and adj < 0.05)
    df = pd.DataFrame(tests)
    df.to_csv(out / "baseline_vs_models.csv", index=False)
    df.groupby("model").agg(mean_baseline_minus_model=("baseline_minus_model", "mean"),
                            seeds=("seed", "count"),
                            seeds_deep_better=("deep_model_significantly_better", "sum")
                            ).to_csv(out / "baseline_summary.csv")



def run(*, splits, K, rng, out, main_runs, naive_runs, allow_partial):
    replicate(splits, K, rng, out, allow_partial)
    leakage_paired(splits, main_runs, rng, out, allow_partial)
    leakage_by_threshold(splits, main_runs, rng, out, allow_partial)
    baseline(splits, K, rng, out, main_runs, allow_partial)
