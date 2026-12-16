"""Helpers shared by the stages. Does not import torch, so the data and statistics code can be tested without a GPU."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen() -> dict:
    """Refuse to run if any study file changed after freeze.py. Protects against silent edits."""
    f = C.PROJECT / "FROZEN.json"
    if not f.exists():
        raise SystemExit("The study is not frozen. Finish PREREGISTRATION.md, then run: python freeze.py")
    rec = json.loads(f.read_text(encoding="utf-8"))
    changed = [name for name, h in rec["files"].items() if sha256(C.PROJECT / name) != h]
    if changed:
        raise SystemExit(f"Files changed since freeze.py: {changed}. Restore them, or log a deviation "
                         f"in DEVIATIONS.md and run freeze.py again.")
    return rec



def set_seed(seed: int) -> None:
    import torch  # imported here so this module stays importable without torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(exp: str, arch: str, seed: int) -> Path:
    d = C.OUT / "runs" / exp / f"{arch}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_complete(exp: str, arch: str, seed: int) -> bool:
    d = C.OUT / "runs" / exp / f"{arch}_s{seed}"
    return all((d / f).exists() for f in ("best.pt", "val_probs.npz", "test_probs.npz", "run_config.json"))


def load_classes() -> list:
    return json.loads((C.OUT / "classes.json").read_text(encoding="utf-8"))


def load_splits() -> pd.DataFrame:
    return pd.read_csv(C.OUT / "splits.csv")


def config_snapshot() -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(C).items() if k.isupper()}


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
