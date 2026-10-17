"""
Usage: python analysis/select_epoch_val.py [tag=folder ...]
Honest checkpoint selection: choose the SSL epoch by a VALIDATION split carved from the
CUB train set, never by the test set. Reuses the train-feature caches each probe run
already wrote (checkpoints/cub/<folder>/cub_train_feats.pt) — no new feature extraction.

For each checkpoint: stratified 80/20 split of the train features (fixed seed, same split
for every checkpoint), probe trained on the 80%, accuracy reported on the 20%, mean ± std
over 3 probe seeds. The probe is the pipeline's evaluate_frozen_probe (50 epochs).
"""
import os, sys, io, contextlib
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from train_and_evaluate_cub import evaluate_frozen_probe

DEFAULT = ["ep0=v7_epoch0", "ep5=v7_ep5", "ep10=v7_ep10", "ep15=v7_ep15",
           "ep20=v7_ep20", "ep25=v7_ep25", "ep30=v7"]
RUNS = [a.split("=", 1) for a in (sys.argv[1:] or DEFAULT)]
SEEDS = (0, 1, 2)
VAL_FRAC = 0.2


def stratified_split(labels, frac, seed=1234):
    g = torch.Generator().manual_seed(seed)
    val = []
    for c in labels.unique():
        idx = (labels == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        val.append(idx[:max(1, round(len(idx) * frac))])
    val = torch.cat(val)
    mask = torch.ones(len(labels), dtype=torch.bool); mask[val] = False
    return mask.nonzero().flatten(), val


split = None
print(f"{'tag':6s} {'val top-1 (mean ± std over 3 seeds)':>38s}")
for tag, folder in RUNS:
    path = os.path.join("checkpoints", "cub", folder, "cub_train_feats.pt")
    if not os.path.exists(path):
        print(f"{tag:6s} missing {path}"); continue
    c = torch.load(path, map_location="cpu")
    feats, labels = c["features"], c["labels"]
    if split is None:
        split = stratified_split(labels, VAL_FRAC)
        print(f"(split: {len(split[0])} probe-train / {len(split[1])} val images, same for every checkpoint)")
    tr, va = split
    accs = []
    for s in SEEDS:
        torch.manual_seed(s)
        with contextlib.redirect_stdout(io.StringIO()):    # silence per-run banners
            acc, _, _, _ = evaluate_frozen_probe(feats[tr], labels[tr], feats[va], labels[va],
                                                 num_classes=200, epochs=50)
        accs.append(acc * 100)
    a = torch.tensor(accs)
    print(f"{tag:6s} {a.mean():>30.2f} ± {a.std():.2f}", flush=True)
