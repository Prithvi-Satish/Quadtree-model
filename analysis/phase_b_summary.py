"""
Usage: python analysis/phase_b_summary.py
Phase B summary: 3-seed frozen-probe test top-1 (and validation, for choosing) for every
Phase B run, read from the feature caches each `--eval_only` run wrote. No feature extraction.
"""
import os, sys, io, contextlib
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)
import torch
from train_and_evaluate_cub import evaluate_frozen_probe, stratified_val_split

# Usage: python analysis/phase_b_summary.py [label=folder:prefix ...]   (default: the Phase B runs below)
RUNS = [  # (label, run folder, cache prefix)
    ("ViT-B in21k | quadtree (fixed quotas)  ep0", "pb_vitb_quadtree_ep0",    "cub_cls"),
    ("ViT-B in21k | uniform 32px            ep0", "pb_vitb_uniform_ep0",     "cub_cls"),
    ("ViT-B in21k | greedy variance         ep0", "pb_vitb_greedy_variance", "cub_cls"),
    ("ViT-B in21k | greedy pixel-blur       ep0", "pb_vitb_greedy_pixelblur", "cub_cls"),
    ("ViT-B in21k | greedy feature scorer   ep0", "pb_vitb_greedy_feature",  "cub_cls"),
    ("ViT-B in21k | quadtree  SSL ep10 (v7)    ", "v7_ep10_readout",         "cub_cls"),
    ("ViT-B in21k | uniform   SSL ep10 (v7u)   ", "v7u_ep10_readout",        "cub_cls"),
    ("DINOv2-B    | quadtree (fixed quotas)  ep0", "pb_dino_quadtree_ep0",    "cub_cls"),
    ("DINOv2-B    | uniform 32px            ep0", "pb_dino_uniform_ep0",     "cub_cls"),
    ("DINOv2-B    | own model 224px (256 tok)  ", "pb_dino_timm224",         "timm"),
]


if len(sys.argv) > 1:
    RUNS = [(a.split("=", 1)[0], *a.split("=", 1)[1].split(":")) for a in sys.argv[1:]]


def probe(trf, trl, tef, tel, seeds=(0, 1, 2)):
    accs = []
    for s in seeds:
        torch.manual_seed(s)
        with contextlib.redirect_stdout(io.StringIO()):
            acc, *_ = evaluate_frozen_probe(trf, trl, tef, tel, num_classes=200, epochs=50)
        accs.append(acc * 100)
    a = torch.tensor(accs)
    return a.mean().item(), a.std().item()


print(f"{'run':46s} {'validation':>16s} {'test':>16s}")
for label, folder, prefix in RUNS:
    tr_p = os.path.join("checkpoints", "cub", folder, f"{prefix}_train_feats.pt")
    te_p = os.path.join("checkpoints", "cub", folder, f"{prefix}_test_feats.pt")
    if not (os.path.exists(tr_p) and os.path.exists(te_p)):
        print(f"{label:46s} {'missing':>16s}")
        continue
    tr, te = torch.load(tr_p, map_location="cpu"), torch.load(te_p, map_location="cpu")
    f, l = tr["features"], tr["labels"]
    i_tr, i_va = stratified_val_split(l, 0.2)
    vm, vs = probe(f[i_tr], l[i_tr], f[i_va], l[i_va])
    tm, ts = probe(f, l, te["features"], te["labels"])
    print(f"{label:46s} {vm:9.2f} ± {vs:4.2f} {tm:9.2f} ± {ts:4.2f}", flush=True)
