"""Run the whole study in order. Each stage writes a log file to OUT/logs/. Stops at the first failure.

Usage (in an Anaconda prompt, with the CUDA build of torch installed):
    python run_study.py                    # all stages; the output folder must be new and empty
    python run_study.py --resume           # continue an interrupted study in the same output folder
    python run_study.py --only evaluate

Stages, in order:
  check        frozen files unchanged, GPU visible, output folder state
  data         prepare_data.py (builds splits.csv once; never rebuilt if it exists)
  main         three architectures x five seeds, grouped split
  replicate    the same, on the replicate split (second random assignment of the same groups)
  baseline     classical hand-crafted features + logistic regression (CPU, one run)
  ablation     five ablations x five seeds, ABLATION_MODEL, grouped split
  naive        ABLATION_MODEL x five seeds, naive split (leakage control)
  cross        naive-split models scored on the grouped test images (inference only)
  sensitivity  near-duplicate thresholds grid (CPU, no training)
  evaluate     evaluate.py and its extensions (all analyses)

A training run is skipped only if all of its output files exist (run_complete).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import config as C
from common import check_frozen, run_complete

HERE = Path(__file__).resolve().parent
LOGS = C.OUT / "logs"
STAGES = ["check", "data", "main", "replicate", "baseline", "ablation", "naive",
          "cross", "sensitivity", "evaluate"]


def run_script(name: str, args: list, log: Path) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] START {name}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, "-u", *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    minutes = (time.time() - t0) / 60
    status = "OK" if rc == 0 else "FAILED"
    print(f"[{time.strftime('%H:%M:%S')}] {status} {name} ({minutes:.1f} min) log: {log}", flush=True)
    if rc != 0:
        raise SystemExit(f"Stage '{name}' failed (exit {rc}). Fix the cause, then rerun with --resume.")


def train(exp: str, arch: str, seed: int, split_col: str, ablation: str = "none") -> None:
    if run_complete(exp, arch, seed):
        print(f"skip complete run: {exp} {arch} seed {seed}", flush=True)
        return
    run_script(f"{exp}_{arch}_s{seed}",
               ["train.py", "--arch", arch, "--seed", str(seed), "--exp", exp,
                "--split_col", split_col, "--ablation", ablation],
               LOGS / f"{exp}_{arch}_s{seed}.log")


def check_output_folder(resume: bool) -> None:
    if not C.OUT.exists() or not any(C.OUT.iterdir()):
        return
    if not resume:
        raise SystemExit(f"{C.OUT} already has files. Use a new empty DIMPSAR_ROOT, "
                         f"or pass --resume to continue this study.")


def stage_check(resume: bool):
    rec = check_frozen()
    check_output_folder(resume)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a CUDA GPU. Stop and check the environment.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("frozen at:", rec["frozen_at"], flush=True)


def stage_data():
    if (C.OUT / "splits.csv").exists():
        print("data: splits.csv exists, not rebuilt", flush=True)
        return
    run_script("prepare_data", ["prepare_data.py"], LOGS / "prepare_data.log")


def stage_main():
    for arch in C.MODELS:
        for seed in C.SEEDS:
            train("main", arch, seed, C.GROUPED)


def stage_replicate():
    for arch in C.MODELS:
        for seed in C.SEEDS:
            train("rep_main", arch, seed, C.GROUPED_R2)


def stage_baseline():
    if (C.OUT / C.BASELINE_EXP / "handcrafted_lr_s0" / "test_probs.npz").exists():
        print("baseline: already complete", flush=True)
        return
    run_script("baseline_handcrafted", ["baseline_handcrafted.py"], LOGS / "baseline_handcrafted.log")


def stage_ablation():
    for name in C.ABLATIONS:
        for seed in C.SEEDS:
            train(f"abl_{name}", C.ABLATION_MODEL, seed, C.GROUPED, ablation=name)


def stage_naive():
    for seed in C.SEEDS:
        train("naive", C.ABLATION_MODEL, seed, C.NAIVE)


def stage_cross():
    run_script("predict_cross", ["predict_cross.py"], LOGS / "predict_cross.log")


def stage_sensitivity():
    run_script("threshold_sensitivity", ["threshold_sensitivity.py"], LOGS / "threshold_sensitivity.log")


def stage_evaluate():
    run_script("evaluate", ["evaluate.py"], LOGS / "evaluate.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    args = ap.parse_args()

    runners = {"check": lambda: stage_check(args.resume), "data": stage_data, "main": stage_main,
               "replicate": stage_replicate, "baseline": stage_baseline, "ablation": stage_ablation,
               "naive": stage_naive, "cross": stage_cross, "sensitivity": stage_sensitivity,
               "evaluate": stage_evaluate}
    for name in STAGES:   # always in order, whatever the command-line order
        if name in args.only:
            runners[name]()
    print(f"[{time.strftime('%H:%M:%S')}] finished: {', '.join(args.only)}", flush=True)


if __name__ == "__main__":
    main()
