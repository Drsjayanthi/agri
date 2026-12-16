"""Threshold sensitivity (no training). Recomputes the near-duplicate groups for each (dHash, pHash) setting in
config.THRESHOLD_GRID, on the cleaned images in splits.csv, and reports how the leakage measure changes.

The naive split does not depend on the groups, so it is kept fixed. For each setting we report:
  - groups with more than one image, and images in them;
  - groups that span more than one class (these would be removed in the primary pipeline);
  - the fraction of naive-test images whose group has a member in naive training (the twin fraction).

Primary row: the frozen groups in splits.csv are used, because they are the groups the training used and they
reproduce the audit. Regrouping the cleaned images does not give the same groups as the audit (grouping depends on
the order of the images and on the images removed before grouping), so the regrouped primary setting is reported
as a diagnostic row and is not used for the primary analysis (see DEVIATIONS.md, 2026-12-16).
Other settings: groups recomputed on the cleaned images.
Check: the frozen primary groups must reproduce the audit's twin count, or the script stops.
Output: OUT/results/threshold_sensitivity.csv
"""
import json

import numpy as np
import pandas as pd

import config as C
from prepare_data import candidate_pairs, complete_linkage, confirm_pairs, dhash_bits, phash_bits


def groups_at(dbits, pbits, dh, ph):
    cands, _ = candidate_pairs(dbits, dh)
    confirmed, _ = confirm_pairs(cands, pbits, ph)
    return complete_linkage(len(dbits), confirmed), len(cands), len(confirmed)


def summarise(df: pd.DataFrame, groups, n_cand, n_conf, dh, ph) -> dict:
    df = df.assign(new_group=groups)
    sizes = df.groupby("new_group").size()
    cls_per_group = df.groupby("new_group").cls.nunique()
    naive_train_groups = set(df.loc[df[C.NAIVE] == "train", "new_group"])
    naive_test = df[df[C.NAIVE] == "test"]
    twin = naive_test.new_group.isin(naive_train_groups)
    return dict(dhash_max=dh, phash_max=ph, candidate_pairs=n_cand, confirmed_pairs=n_conf,
                groups_multi_image=int((sizes > 1).sum()),
                images_in_multi_image_groups=int(sizes[sizes > 1].sum()),
                cross_class_groups=int((cls_per_group > 1).sum()),
                naive_test_images=int(len(naive_test)),
                naive_test_with_twin_in_train=int(twin.sum()),
                naive_test_twin_fraction=round(float(twin.mean()), 4))


def main():
    splits = pd.read_csv(C.OUT / "splits.csv")
    audit = json.loads((C.OUT / "dataset_audit.json").read_text(encoding="utf-8"))
    dbits = np.stack([dhash_bits(p) for p in splits.path])
    pbits = np.stack([phash_bits(p) for p in splits.path])
    rows = []
    primary_recomputed = None
    for dh, ph in C.THRESHOLD_GRID:
        groups, n_cand, n_conf = groups_at(dbits, pbits, dh, ph)
        if dh == C.DHASH_MAX and ph == C.PHASH_MAX:
            frozen = summarise(splits, splits["group"].to_numpy(), n_cand, n_conf, dh, ph)
            frozen["groups_source"] = "frozen (splits.csv)"
            rows.append(frozen)
            diag = summarise(splits, groups, n_cand, n_conf, dh, ph)
            diag["groups_source"] = "recomputed diagnostic (not used)"
            primary_recomputed = diag
        else:
            row = summarise(splits, groups, n_cand, n_conf, dh, ph)
            row["groups_source"] = "recomputed"
            rows.append(row)
    if primary_recomputed is None:
        raise SystemExit("THRESHOLD_GRID does not contain the primary setting; add it.")
    rows.append(primary_recomputed)
    out = pd.DataFrame(rows)

    frozen = out[out.groups_source == "frozen (splits.csv)"].iloc[0]
    checks = {
        "naive_test_images_with_twin_in_naive_train": int(frozen.naive_test_with_twin_in_train)
        == int(audit["naive_test_images_with_twin_in_naive_train"]),
        "naive_test_images_total": int(frozen.naive_test_images) == int(audit["naive_test_images_total"]),
    }
    out["matches_audit_primary"] = None
    out.loc[out.groups_source == "frozen (splits.csv)", "matches_audit_primary"] = all(checks.values())
    (C.OUT / "results").mkdir(parents=True, exist_ok=True)
    out.to_csv(C.OUT / "results" / "threshold_sensitivity.csv", index=False)
    if not all(checks.values()):
        raise SystemExit(f"Frozen primary groups do not reproduce the audit: {checks}. Investigate before reporting.")
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
