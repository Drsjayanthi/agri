"""Stage 2: train one model, for one experiment and seed, on one split.

Protocol:
  - model selection uses validation macro-F1 only;
  - the best-validation checkpoint is restored, then validation and test probabilities are written once;
  - the test split is never used for any decision;
  - augmentation is applied to training images only.

Arguments:
  --arch <model>                 efficientnet_b0 | resnet50 | convnext_tiny | swin_t | mobilenet_v3_large
  --seed <int>
  --exp <name>                   main | abl_<ablation> | naive
  --split_col <column>           split_grouped (default) | split_naive
  --ablation <name|none>        one key of config.ABLATIONS, applied to ABLATION_MODEL only
"""
import argparse
import math
import os
import time

# Must be set before torch initialises CUDA: makes cuBLAS deterministic (see DEVIATIONS.md, 2026-12-14).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

import config as C
from common import (check_frozen, config_snapshot, load_classes, load_splits, run_dir, set_seed,
                    sha256, write_json)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LeafDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.labels[i])


def settings(ablation: str) -> dict:
    s = dict(pretrained=True, freeze_backbone=False, augment=True, class_weights=True,
             img_size=C.IMG_SIZE, resize=C.RESIZE)
    if ablation != "none":
        if ablation not in C.ABLATIONS:
            raise SystemExit(f"Unknown ablation '{ablation}'. Choose from {list(C.ABLATIONS)}.")
        s.update(C.ABLATIONS[ablation])
    return s


def make_transforms(s: dict):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = T.Compose([T.Resize(s["resize"]), T.CenterCrop(s["img_size"]), T.ToTensor(), norm])
    if not s["augment"]:
        return eval_tf, eval_tf
    train_tf = T.Compose([
        T.RandomResizedCrop(s["img_size"], scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(), norm,
    ])
    return train_tf, eval_tf


def build_model(arch: str, n_classes: int, pretrained: bool) -> nn.Module:
    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.convnext_tiny(weights=w)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_classes)
    elif arch == "swin_t":
        w = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.swin_t(weights=w)
        m.head = nn.Linear(m.head.in_features, n_classes)
    elif arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return m


def head_of(model: nn.Module, arch: str) -> nn.Module:
    if arch == "resnet50":
        return model.fc
    if arch == "swin_t":
        return model.head
    return model.classifier


def lr_factor(epoch: int) -> float:
    """Linear warm-up over WARMUP_EPOCHS, then cosine decay to zero. Multiplies the peak learning rate."""
    w = C.WARMUP_EPOCHS
    if epoch < w:
        return (epoch + 1) / w
    progress = (epoch - w) / max(1, C.EPOCHS - w)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs).astype(np.float64), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=C.MODELS)
    ap.add_argument("--seed", type=int, required=True, choices=C.SEEDS)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split_col", default=C.GROUPED, choices=[C.GROUPED, C.NAIVE, C.GROUPED_R2])
    ap.add_argument("--ablation", default="none")
    args = ap.parse_args()

    check_frozen()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a CUDA GPU. Install the CUDA build of torch.")
    device = torch.device("cuda")

    s = settings(args.ablation)
    if args.ablation != "none" and args.arch != C.ABLATION_MODEL:
        raise SystemExit(f"Ablations are run on {C.ABLATION_MODEL} only (fixed in advance).")

    set_seed(args.seed)
    # Deterministic settings: the same seed gives the same run on the same hardware and software.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    classes = load_classes()
    K = len(classes)
    splits = load_splits()
    parts = {k: splits[splits[args.split_col] == k].reset_index(drop=True) for k in ("train", "val", "test")}
    for k, d in parts.items():
        if set(d.label) != set(range(K)):
            raise SystemExit(f"Split '{k}' of {args.split_col} does not contain every class. Stop.")

    train_tf, eval_tf = make_transforms(s)
    loader_kw = dict(num_workers=C.NUM_WORKERS, pin_memory=True, persistent_workers=C.NUM_WORKERS > 0)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(LeafDataset(parts["train"], train_tf), batch_size=C.BATCH_SIZE,
                              shuffle=True, drop_last=True, generator=g, **loader_kw)
    val_loader = DataLoader(LeafDataset(parts["val"], eval_tf), batch_size=64, shuffle=False, **loader_kw)
    test_loader = DataLoader(LeafDataset(parts["test"], eval_tf), batch_size=64, shuffle=False, **loader_kw)

    weight = None
    if s["class_weights"]:
        counts = np.bincount(parts["train"].label.to_numpy(), minlength=K)
        weight = torch.tensor(counts.sum() / (K * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=C.LABEL_SMOOTHING)

    model = build_model(args.arch, K, s["pretrained"]).to(device)
    if s["freeze_backbone"]:
        for p in model.parameters():
            p.requires_grad = False
        for p in head_of(model, args.arch).parameters():
            p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda")

    out = run_dir(args.exp, args.arch, args.seed)
    history, best_f1, best_epoch, bad = [], -1.0, 0, 0
    t0 = time.time()

    for epoch in range(1, C.EPOCHS + 1):
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        if s["freeze_backbone"]:
            for mod in model.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        total, n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()

        val_probs, val_y = predict(model, val_loader, device)
        val_nll = float(-np.log(val_probs[np.arange(len(val_y)), val_y] + 1e-12).mean())
        val_f1 = float(f1_score(val_y, val_probs.argmax(1), average="macro", zero_division=0))
        history.append(dict(epoch=epoch, train_loss=total / n, val_nll=val_nll, val_macro_f1=val_f1, lr=lr_now))
        print(f"[{args.exp} {args.arch} s{args.seed}] ep {epoch:02d} train_loss {total / n:.4f} "
              f"val_nll {val_nll:.4f} val_macroF1 {val_f1:.4f}", flush=True)

        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= C.PATIENCE:
                print("early stopping", flush=True)
                break

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    # Restore the best-validation checkpoint, then score validation and test once each.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    val_probs, val_y = predict(model, val_loader, device)
    test_probs, test_y = predict(model, test_loader, device)
    np.savez_compressed(out / "val_probs.npz", probs=val_probs, y_true=val_y,
                        paths=np.array(parts["val"].path.tolist(), dtype=str))
    np.savez_compressed(out / "test_probs.npz", probs=test_probs, y_true=test_y,
                        y_pred=test_probs.argmax(1),
                        paths=np.array(parts["test"].path.tolist(), dtype=str))

    write_json(dict(config_snapshot(),
                    exp=args.exp, arch=args.arch, seed=args.seed, split_col=args.split_col,
                    ablation=args.ablation, settings=s,
                    splits_sha256=sha256(C.OUT / "splits.csv"),
                    best_epoch=best_epoch, best_val_macro_f1=best_f1,
                    epochs_run=len(history), train_minutes=round((time.time() - t0) / 60, 2),
                    gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                    cudnn_deterministic=True,
                    n_train=len(parts["train"]), n_val=len(parts["val"]), n_test=len(parts["test"])),
               out / "run_config.json")
    print(f"done: best epoch {best_epoch}, val macro-F1 {best_f1:.4f}", flush=True)


if __name__ == "__main__":
    main()
