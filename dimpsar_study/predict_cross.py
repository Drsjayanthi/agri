"""Stage: score the naive-split models on the GROUPED test images (inference only, no training).

Why: the leakage question needs the same test images scored by two models. The grouped-split models already
score the grouped test images. This stage adds the naive-split models' predictions on those same images.
Output per naive run: runs/naive/<arch>_s<seed>/cross_grouped_test.npz (probs, y_true, paths).
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from common import check_frozen, load_classes, load_splits, write_json
from train import LeafDataset, build_model, make_transforms, predict, settings


def main():
    check_frozen()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a CUDA GPU.")
    device = torch.device("cuda")
    K = len(load_classes())
    splits = load_splits()
    grouped_test = splits[splits[C.GROUPED] == "test"].reset_index(drop=True)
    _, eval_tf = make_transforms(settings("none"))
    loader = DataLoader(LeafDataset(grouped_test, eval_tf), batch_size=64, shuffle=False,
                        num_workers=C.NUM_WORKERS, pin_memory=True)

    for seed in C.SEEDS:
        run = C.OUT / "runs" / "naive" / f"{C.ABLATION_MODEL}_s{seed}"
        ckpt = run / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"Missing checkpoint {ckpt}. Train the naive runs first.")
        model = build_model(C.ABLATION_MODEL, K, pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        probs, y = predict(model, loader, device)
        assert np.array_equal(y, grouped_test.label.to_numpy()), "label order mismatch"
        np.savez_compressed(run / "cross_grouped_test.npz", probs=probs, y_true=y,
                            paths=np.array(grouped_test.path.tolist(), dtype=str))
        write_json(dict(seed=seed, arch=C.ABLATION_MODEL, n_images=len(y)),
                   run / "cross_grouped_test.json")
        print(f"naive seed {seed}: scored {len(y)} grouped-test images", flush=True)


if __name__ == "__main__":
    main()
