"""Freeze the study: record SHA-256 hashes of the pre-registration and code, plus software versions.

Run once, after PREREGISTRATION.md is approved and the code is final, and before any training:
    python freeze.py

train.py and run_study.py refuse to run if any frozen file has changed since (common.check_frozen).
If a change is genuinely needed after training starts, log it in DEVIATIONS.md, then run:
    python freeze.py --refreeze
"""
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata

import config as C
from common import sha256

FILES = ["PREREGISTRATION.md", "config.py", "common.py", "stats.py", "prepare_data.py",
         "train.py", "predict_cross.py", "baseline_handcrafted.py",
         "threshold_sensitivity.py", "evaluate.py", "evaluate_extra.py", "run_study.py", "freeze.py"]
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "pillow", "torch", "torchvision"]


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true")
    args = ap.parse_args()

    target = C.PROJECT / "FROZEN.json"
    if target.exists() and not args.refreeze:
        raise SystemExit("Already frozen. Use --refreeze only after logging the change in DEVIATIONS.md.")
    missing = [f for f in FILES if not (C.PROJECT / f).exists()]
    if missing:
        raise SystemExit(f"Cannot freeze; missing files: {missing}")

    rec = dict(frozen_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               files={f: sha256(C.PROJECT / f) for f in FILES},
               versions=versions())
    target.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("Frozen:", target)
    for f, h in rec["files"].items():
        print(f"  {h[:16]}…  {f}")


if __name__ == "__main__":
    main()
