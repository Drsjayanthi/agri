"""Draw the five publication figures of the DIMPSAR transfer-learning study.

Reads only result tables (CSV) and the frozen split table. Writes 600 dpi PNG
files at MDPI column widths (single 3.35 in, double 6.7 in). No figure is
resized after saving.

Usage (Windows, from the study folder, in the leaf environment):
    python make_figures.py
    python make_figures.py --tables results\\tables --splits ..\\DIMPSAR_study_2026\\outputs\\splits.csv --out results\\figures
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREEN, PURPLE, SKY, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#6B6B6B"
MODELS = ["efficientnet_b0", "resnet50", "convnext_tiny", "swin_t", "mobilenet_v3_large"]
NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny",
         "swin_t": "Swin-T", "mobilenet_v3_large": "MobileNetV3-L"}
MCOL = dict(zip(MODELS, [BLUE, ORANGE, GREEN, PURPLE, SKY]))
DPI = 600


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": DPI, "savefig.bbox": "standard", "axes.linewidth": 0.6,
    })


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path)


def fig1(splits_path, out):
    splits = pd.read_csv(splits_path)
    counts = splits.cls.value_counts()
    # Removal counts from the dataset audit (6,900 files -> 6,839 images).
    rem = {"Exact duplicates": 41, "Cross-class groups": 4, "Classes with <10 images": 16}
    assert 6900 - len(splits) == sum(rem.values()), "removal counts do not match splits.csv"
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.7))
    a.hist(counts.values, bins=np.arange(30, 190, 10), color=BLUE, edgecolor="white", linewidth=0.5)
    a.set_xlabel("Images per class")
    a.set_ylabel("Number of classes")
    a.text(-0.2, 1.02, "a", transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
    b.barh(list(rem.keys()), list(rem.values()), color=GREY, height=0.55)
    for i, v in enumerate(rem.values()):
        b.text(v + 0.8, i, str(v), va="center", fontsize=8)
    b.set_xlabel("Images removed (of 6,900)")
    b.set_xlim(0, 52)
    b.text(-0.2, 1.02, "b", transform=b.transAxes, fontsize=9, fontweight="bold", va="bottom")
    fig.tight_layout()
    save(fig, out, "fig1_dataset.png")


def fig2(tables, out):
    mr = pd.read_csv(os.path.join(tables, "main_per_run.csv"))
    mr = mr[mr.exp == "main"]
    bl = pd.read_csv(os.path.join(tables, "baseline_vs_models.csv"))
    base_f1 = float(bl.baseline_macro_f1.iloc[0])
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    for i, m in enumerate(MODELS):
        v = mr.loc[mr.model == m, "macro_f1"].to_numpy()
        xj = i + np.linspace(-0.12, 0.12, len(v))
        ax.scatter(xj, v, s=12, color=MCOL[m], edgecolor="white", linewidth=0.3, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [v.mean(), v.mean()], color="black", lw=1.0, zorder=4)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color="black", capsize=2, lw=0.8, zorder=4)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([NAMES[m] for m in MODELS], rotation=35, ha="right")
    ax.set_ylim(0.96, 1.0)
    ax.set_ylabel("Macro-F1 on test images")
    ax.text(0.02, 0.04, f"Classical baseline {base_f1:.3f} (off scale)", transform=ax.transAxes,
            fontsize=7, color=GREY)
    fig.tight_layout()
    save(fig, out, "fig2_architectures.png")


def fig3(tables, out):
    hd = pd.read_csv(os.path.join(tables, "inflation_headline_per_seed.csv"))
    pr = pd.read_csv(os.path.join(tables, "leakage_paired_grouped_test.csv"))
    st = pd.read_csv(os.path.join(tables, "leakage_stratified_per_seed.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.8), sharey=True)
    panels = [
        (axes[0], hd.seed, 100 * hd.diff_naive_minus_grouped, 100 * hd.ci_low, 100 * hd.ci_high, "All test images", "a"),
        (axes[1], pr.seed, 100 * pr.effect, 100 * pr.ci_low, 100 * pr.ci_high, "Twin contrast (paired)", "b"),
        (axes[2], st.seed, 100 * st.diff_twin_minus_non, 100 * st.diff_ci_low, 100 * st.diff_ci_high,
         "Naive-test twins (observational)", "c"),
    ]
    for ax, seeds, d, lo, hi, title, letter in panels:
        x = np.arange(len(d))
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", ms=3.5, color=BLUE, ecolor=BLUE, capsize=2, lw=0.8)
        ax.axhline(0, color="black", lw=0.6, ls="--")
        ax.axhline(d.mean(), color=BLUE, lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}" for s in seeds])
        ax.set_xlabel("Training seed")
        ax.set_title(title, fontsize=8, loc="left")
        ax.text(-0.25, 1.08, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    axes[0].set_ylabel("Accuracy difference (points)")
    fig.tight_layout()
    save(fig, out, "fig3_leakage.png")


def fig4(tables, out):
    th = pd.read_csv(os.path.join(tables, "leakage_threshold_sensitivity.csv")).reset_index(drop=True)
    cb = pd.read_csv(os.path.join(tables, "calibration_per_run.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1, 1.3]})
    for i, row in th.iterrows():
        frozen = str(row.twin_source).startswith("frozen")
        a.errorbar(i, 100 * row.effect_mean, yerr=100 * row.effect_sd, fmt="o", ms=4.5,
                   mfc=BLUE if frozen else "white", mec=BLUE, ecolor=BLUE, capsize=2, lw=0.8)
    a.axhline(0, color="black", lw=0.6, ls="--")
    a.set_xticks(range(len(th)))
    a.set_xticklabels([f"{r.dhash_max}, {r.phash_max}" for _, r in th.iterrows()])
    a.set_xlabel("dHash, pHash threshold")
    a.set_ylabel("Twin contrast (points)")
    a.set_xlim(-0.5, len(th) - 0.5)
    a.set_ylim(-0.4, 3.6)
    a.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="primary (frozen groups)"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, label="recomputed groups"),
    ], loc="upper center", frameon=False, fontsize=7, ncol=2, handletextpad=0.3, columnspacing=0.8)
    a.text(-0.25, 1.02, "a", transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
    for j, m in enumerate(MODELS):
        e = cb[cb.model == m]
        b.scatter(np.full(len(e), j - 0.12), 100 * e.ece_before, s=12, facecolor="white", edgecolor=GREY, lw=0.7, zorder=3)
        b.scatter(np.full(len(e), j + 0.12), 100 * e.ece_after, s=12, color=BLUE, zorder=3)
    b.scatter([], [], s=12, facecolor="white", edgecolor=GREY, lw=0.7, label="before scaling")
    b.scatter([], [], s=12, color=BLUE, label="after temperature scaling")
    b.set_xticks(range(len(MODELS)))
    b.set_xticklabels([NAMES[m] for m in MODELS], rotation=35, ha="right")
    b.set_ylabel("Expected calibration error (%)")
    b.set_ylim(-0.5, 19)
    b.legend(loc="upper left", frameon=False, fontsize=7)
    b.text(-0.2, 1.02, "b", transform=b.transAxes, fontsize=9, fontweight="bold", va="bottom")
    fig.tight_layout()
    save(fig, out, "fig4_thresholds_calibration.png")


def fig5(tables, out):
    ab = pd.read_csv(os.path.join(tables, "ablation_summary.csv"))
    order = ["full model", "no_pretrain", "frozen_backbone", "no_augment", "no_class_weights", "img128"]
    abn = {"full model": "Full model", "no_pretrain": "No pretraining*", "frozen_backbone": "Frozen backbone",
           "no_augment": "No augmentation", "no_class_weights": "No class weights", "img128": "128 px input"}
    ab = ab.set_index("setting").loc[order].reset_index()
    full = float(ab.loc[ab.setting == "full model", "macro_f1_mean"].iloc[0])
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    y = np.arange(len(ab))[::-1]
    for yi, (_, r) in zip(y, ab.iterrows()):
        col = BLUE if r.setting == "full model" else GREY
        ax.errorbar(r.macro_f1_mean, yi, xerr=r.macro_f1_sd, fmt="o", ms=4, color=col, ecolor=col, capsize=2, lw=0.8)
        ax.text(r.macro_f1_mean + 0.012, yi + 0.12, f"{r.macro_f1_mean:.3f}", fontsize=7, color=col)
    ax.axvline(full, color=BLUE, lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([abn[s] for s in ab.setting])
    ax.set_xlim(0.55, 1.02)
    ax.set_xlabel("Macro-F1 (mean ± SD)")
    fig.tight_layout()
    save(fig, out, "fig5_ablations.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(HERE, "results", "tables"))
    ap.add_argument("--splits", default=r"D:\DIMPSAR_study_2026\outputs\splits.csv")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    fig1(args.splits, args.out)
    fig2(args.tables, args.out)
    fig3(args.tables, args.out)
    fig4(args.tables, args.out)
    fig5(args.tables, args.out)


if __name__ == "__main__":
    main()
