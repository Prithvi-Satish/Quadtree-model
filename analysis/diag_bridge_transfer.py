"""
Usage: python analysis/diag_bridge_transfer.py [variants]     e.g.  random,timm,timm224

Does the QuadTree path waste the ImageNet knowledge in the ViT blocks?
Frozen-probe accuracy on CUB-200 with NO self-supervised training, for:
  random  : ImageNet ViT blocks + V6 random-init bridge         (current starting point)
  timm    : ImageNet ViT blocks + bridge built from timm's TRAINED patch embedding
            (each quadtree patch resized to 16x16 -> timm conv) and timm's position
            embedding sampled at each patch centre
  timm224 : timm's own model on standard 224px centre crops (reference ceiling)
  grid224 : uniform 16px grid at 224px through OUR ViT + OUR readout   (isolates readout)
  grid504 : uniform 16px grid at 504px through OUR ViT + OUR readout   (isolates quadtree)
Same probe (evaluate_frozen_probe, 50 epochs) for every variant.
"""
import os, sys
VARIANTS = (sys.argv[1] if len(sys.argv) > 1 else "random,timm,timm224").split(",")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, REPO); os.chdir(REPO)

import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
from vit_pytorch.vit import ViT, load_pretrained_vit_weights
from quadtree_jepa import QuadtreeJEPA
from train_and_evaluate_cub import (CUB200Dataset, DATA_DIR, extract_cub_features,
                                    extract_timm_features, evaluate_frozen_probe, device)

OUT = os.path.join("checkpoints", "cub", "diag_transfer")
os.makedirs(OUT, exist_ok=True)
MODEL = "vit_base_patch16_224"
IMAGE_SIZE = 504


class TimmTransferBridge(nn.Module):
    """Drop-in for ZAxisFusionBridge.forward(patches_by_level, positions) using timm's trained embeddings."""
    def __init__(self, timm_model, image_size=IMAGE_SIZE):
        super().__init__()
        self.proj = timm_model.patch_embed.proj                       # Conv2d(3, 768, 16, stride 16)
        n = int((timm_model.pos_embed.shape[1] - 1) ** 0.5)           # 14
        grid = timm_model.pos_embed[:, 1:].reshape(1, n, n, -1).permute(0, 3, 1, 2)
        self.register_buffer("pos_grid", grid.detach().clone())       # (1, D, 14, 14)
        self.image_size = image_size
        # pipeline normalises with ImageNet mean/std; this timm model expects mean=std=0.5
        self.register_buffer("in_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, patches_by_level, positions):
        tokens = []
        for z in range(4):
            p = patches_by_level[z]
            s = int(round((p.shape[1] / 3) ** 0.5))
            p = p.reshape(-1, 3, s, s) * self.in_std + self.in_mean         # back to [0, 1]
            p = (p - 0.5) / 0.5                                            # timm normalisation
            if s != 16:
                p = F.interpolate(p, size=(16, 16), mode="bilinear", align_corners=False, antialias=(s > 16))
            tokens.append(self.proj(p).flatten(1))                        # (n, D)
        tokens = torch.cat(tokens, dim=0)
        size = 64.0 / (2.0 ** positions[:, 2])                            # patch side in px
        centre = positions[:, :2] + size.unsqueeze(1) / 2                 # (N, 2) as (x, y)
        g = (centre / self.image_size * 2 - 1).view(1, 1, -1, 2)          # grid_sample wants (x, y)
        pos = F.grid_sample(self.pos_grid, g, mode="bilinear", align_corners=False).view(self.pos_grid.shape[1], -1).T
        return tokens + pos.to(tokens.dtype)


@torch.no_grad()
def extract_grid_features(loader, cache_path):
    """
    Readout control: a UNIFORM 16px grid (timm's patch conv + pos-embed, interpolated to the
    grid size) through OUR ViT and OUR readout (mean of last-4 layers, mean-pooled, L2-norm).
    Compared with timm224 it isolates the readout; compared with 'timm' it isolates the
    quadtree tokenization at the same 504px scale.
    """
    if os.path.exists(cache_path):
        c = torch.load(cache_path, map_location="cpu")
        return c["features"], c["labels"]
    tm = timm.create_model(MODEL, pretrained=True, num_classes=0).to(device).eval()
    vit = ViT(dim=768, depth=12, heads=12, mlp_dim=3072, dim_head=64, qkv_bias=True)
    load_pretrained_vit_weights(vit, model_name=MODEL)
    vit = vit.to(device).eval()
    in_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    in_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n0 = int((tm.pos_embed.shape[1] - 1) ** 0.5)
    grid = tm.pos_embed[:, 1:].reshape(1, n0, n0, -1).permute(0, 3, 1, 2)
    feats, labels = [], []
    for imgs, lbls in loader:
        x = ((imgs.to(device) * in_std + in_mean) - 0.5) / 0.5                 # timm normalisation
        tok = tm.patch_embed.proj(x)                                           # (B, D, h, w)
        h, w = tok.shape[-2:]
        pos = grid if (h, w) == (n0, n0) else F.interpolate(grid, size=(h, w), mode="bicubic", align_corners=False)
        tok = (tok + pos).flatten(2).transpose(1, 2)                           # (B, h*w, D)
        outs = vit(tok, return_layer_outputs=True)
        f = torch.stack(outs[-4:]).mean(0).mean(1)
        feats.append(F.normalize(f, dim=-1).cpu()); labels += lbls.tolist()
    feats, labels = torch.cat(feats), torch.tensor(labels)
    torch.save({"features": feats, "labels": labels}, cache_path)
    print(f"grid features: {tuple(feats.shape)} with {h}x{w} tokens per image", flush=True)
    return feats, labels


def loaders_224():
    """Same 224px centre-crop pipeline extract_timm_features uses (ImageNet normalisation)."""
    import torchvision.transforms as T
    from train_and_evaluate_cub import _ProbeDataset224
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                    T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    kw = dict(batch_size=20, shuffle=False, num_workers=0, pin_memory=True)
    return (DataLoader(_ProbeDataset224(CUB200Dataset(DATA_DIR, is_train=True, force_eval_transform=True), tf), **kw),
            DataLoader(_ProbeDataset224(CUB200Dataset(DATA_DIR, is_train=False), tf), **kw))


def loaders():
    kw = dict(batch_size=20, shuffle=False, num_workers=0, pin_memory=True)
    tr = DataLoader(CUB200Dataset(DATA_DIR, is_train=True, force_eval_transform=True), **kw)
    te = DataLoader(CUB200Dataset(DATA_DIR, is_train=False), **kw)
    return tr, te


def quadtree_model(bridge_kind):
    vit = ViT(dim=768, depth=12, heads=12, mlp_dim=3072, dim_head=64, dropout=0.1, drop_path_rate=0.1, qkv_bias=True)
    load_pretrained_vit_weights(vit, model_name=MODEL)
    m = QuadtreeJEPA(vit, embed_dim=768, target_budget=256)
    if bridge_kind == "timm":
        m.z_bridge = TimmTransferBridge(timm.create_model(MODEL, pretrained=True, num_classes=0))
    return m.to(device).eval()


results = {}
tr_loader, te_loader = loaders()
for v in VARIANTS:
    print(f"\n######## variant: {v} ########", flush=True)
    if v == "timm224":
        trf, trl = extract_timm_features(MODEL, tr_loader, os.path.join(OUT, "timm224_train.pt"))
        tef, tel = extract_timm_features(MODEL, te_loader, os.path.join(OUT, "timm224_test.pt"))
    elif v in ("grid224", "grid504"):
        tr_l, te_l = loaders_224() if v == "grid224" else (tr_loader, te_loader)
        trf, trl = extract_grid_features(tr_l, os.path.join(OUT, f"{v}_train.pt"))
        tef, tel = extract_grid_features(te_l, os.path.join(OUT, f"{v}_test.pt"))
    else:
        m = quadtree_model(v)
        trf, trl = extract_cub_features(m, tr_loader, os.path.join(OUT, f"{v}_train.pt"))
        tef, tel = extract_cub_features(m, te_loader, os.path.join(OUT, f"{v}_test.pt"))
        del m; torch.cuda.empty_cache()
    torch.manual_seed(0)
    acc, _, _, f1 = evaluate_frozen_probe(trf, trl, tef, tel, num_classes=200, epochs=50)
    results[v] = (acc, f1)

print("\n======== SUMMARY (frozen probe, CUB-200, no SSL) ========")
for v, (acc, f1) in results.items():
    print(f"  {v:8s}  top-1 {acc * 100:6.2f}%   macro-F1 {f1 * 100:6.2f}%")
